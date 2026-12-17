"""任务执行模块。"""  # 定义本模块为任务执行模块，负责执行单个生成任务
import hashlib  # 导入哈希库，用于生成 prompt 的 MD5 哈希
import json  # 导入 JSON 库，用于解析 LLM 返回的 JSON 数据
import logging  # 导入日志库，用于记录日志
import re  # 导入正则表达式库，用于清理 LLM 返回的内容
import threading  # 导入线程库，用于实现线程安全
from datetime import datetime  # 导入日期时间类，用于生成时间戳
from dataclasses import asdict  # 导入数据类转换函数，用于将 Record 转为字典

from core.slot_builder import build_slot_values, replace_slots  # 导入槽位构建和替换函数
from models.record import Record  # 导入记录数据模型
from models.task import Task  # 导入任务数据模型
from util import strip_strings  # 导入字符串清理函数
import math


logger = logging.getLogger(__name__)  # 创建模块级日志记录器


def _get_thread_id() -> str:  # 定义获取线程 ID 的辅助函数
    """获取当前线程ID的简短标识。"""  # 函数文档字符串：说明函数用途
    return f"线程{threading.current_thread().ident}"  # 返回当前线程 ID 的格式化字符串


class TaskExecutor:  # 定义任务执行器类
    """执行单个生成任务。"""  # 类文档字符串：说明类用途

    def __init__(self, post_deepseek_v2_func, batch_size: int, windows: int, writer, load_prompt_template_func, state_manager=None, max_retries: int = 5):  # 初始化执行器
        """初始化执行器。

        Args:
            post_deepseek_v2_func: LLM 调用函数
            batch_size: 每轮生成数量
            windows: 历史窗口大小
            writer: JsonlWriter 实例
            load_prompt_template_func: 加载 prompt 模板的函数
            state_manager: StateManager 实例（可选，用于统计）
            max_retries: 最大重试次数
        """
        self._post_deepseek_v2 = post_deepseek_v2_func  # 保存 LLM 调用函数
        self._batch_size = batch_size  # 保存每轮生成数量
        self._windows = windows  # 保存历史窗口大小
        self._writer = writer  # 保存 JSONL 写入器实例
        self._load_prompt_template_func = load_prompt_template_func  # 保存加载 prompt 模板的函数
        self._state_manager = state_manager  # 保存状态管理器实例（可选）
        self._max_retries = max_retries  # 保存最大重试次数

        # 按 (tool_name, mode) 隔离的全局历史查询窗口
        # 结构: {(tool_name, mode): [query1, query2, ...]}
        self._global_history = {}  # 初始化全局历史查询字典
        self._history_lock = threading.Lock()  # 创建线程安全锁，保护历史查询的并发访问

    def execute(self, task: Task) -> int:  # 执行单个任务的方法，返回实际生成数量
        """执行单个任务并返回实际生成数量。

        执行流程：
        1. 初始化状态：加载工具信息、prompt 模板、历史 query 窗口等
        2. 进入主循环：持续调用 LLM 直到生成足够数量的 query
           - 每轮生成 batch_size 条 query
           - 使用 history_queries 作为上下文，使每轮的 prompt 不同
           - 如果达到 target_count 或超过 max_total_rounds 上限则退出
        3. 每轮内部有重试机制：对同一个 prompt 最多重试 max_retries 次
           - 成功：解析 JSON，提取 queries，写入 JSONL，更新历史窗口
           - 失败：记录失败统计，跳过本轮，进入下一轮（注意：会用同样的 prompt 再试）

        注意事项：
        - max_total_rounds 是一个保护上限，防止无限循环
        - 如果某一轮失败，history_queries 不会更新，下一轮会用同样的 prompt 再试
        - 这可能导致大量无效调用（特别是当 prompt 本身就容易返回空结果时）

        Args:
            task: 任务对象，包含 tool/mode/model_name/model_value/target_count 等信息

        Returns:
            实际生成的 query 数量
        """

        # ===================================================================
        # 初始化任务状态
        # ===================================================================
        tool = task.tool  # 从任务对象获取工具配置
        mode = task.mode  # 从任务对象获取模式
        model_name = task.model_name  # 从任务对象获取模型名称
        model_value = task.model_value  # 从任务对象获取模型配置
        target_count = task.target_count  # 从任务对象获取目标生成数量

        tool_name = tool["name"]  # 提取工具名称
        tool_description = tool["description"]  # 提取工具描述
        generated_count = 0   # 初始化已成功生成的 query 计数器
        total_rounds = 0      # 初始化已执行的轮次计数器

        # 加载 prompt 模板（根据 mode 不同，模板内容不同）
        prompt_template = self._load_prompt_template_func(mode)  # 调用加载函数获取对应模式的模板

        # 从全局历史中获取该 (tool, mode) 的历史查询
        history_key = (tool_name, mode)  # 构建历史查询的键（工具名+模式）

        # ===================================================================
        # 主循环：持续生成直到达标或超过轮次上限
        # ===================================================================
        # 循环条件：
        #   1. generated_count < target_count：还未达到目标数量
        #   2. total_rounds < max_total_rounds：未超过轮次上限
        # 优先使用任务中的 batch_size，否则用全局默认值
        task_batch_size = getattr(task, 'batch_size', self._batch_size)  # 获取任务的 batch_size，若不存在则用全局默认值
        task_batch_size = max(task_batch_size, 1)  # 防御非正数导致除零或死循环
        max_total_rounds = max(math.ceil(target_count / task_batch_size), 1) * 3

        logger.info(f"[{_get_thread_id()} | mode={mode} | tool={tool_name} | model={model_name}] 任务启动 | stage={task.stage} | 目标={target_count}条 | batch_size={task_batch_size}")  # 记录任务启动日志
        while generated_count < target_count and total_rounds < max_total_rounds:  # 主循环条件判断
            total_rounds += 1  # 轮次计数器加 1
            remaining = target_count - generated_count  # 计算还差多少条才能达到目标
            current_batch_size = min(task_batch_size, remaining)  # 计算本轮需要生成的数量（取较小值）

            # 每轮重新从全局历史中读取最新的历史 query（动态更新）
            with self._history_lock:  # 获取线程锁，确保并发安全
                history_queries = list(self._global_history.get(history_key, [])[:self._windows])  # 从全局历史中获取该 (tool, mode) 的历史查询，限制在窗口大小内

            # 构建 prompt：将工具信息、历史 query 等填入模板
            slot_values = build_slot_values(tool, current_batch_size, history_queries)  # 构建槽位值（工具、批量大小、历史查询）
            try:  # 尝试执行槽位替换
                prompt = replace_slots(prompt_template, slot_values)  # 将槽位值替换到模板中生成完整 prompt
            except ValueError as e:  # 捕获槽位替换失败的异常
                # 槽位替换失败（模板中有未定义的槽位），无法继续，直接退出
                logger.error(f"[{_get_thread_id()} | mode={mode} | tool={tool_name} | model={model_name}] 槽位替换失败 | error={e}")  # 记录错误日志
                break  # 跳出主循环

            # ===================================================================
            # 内层重试循环：对同一个 prompt 最多重试 max_retries 次
            # ===================================================================
            # 重试原因：
            #   1. LLM API 调用失败（网络错误、超时等）
            #   2. LLM 返回空结果（queries 为空列表）
            #   3. JSON 解析失败（LLM 返回格式错误）
            success = False  # 初始化成功标志为失败
            attempt = 0       # 初始化当前尝试次数（0 表示第一次，4 表示重试了4次）
            times = 0  # 初始化 times 变量（可能用于记录耗时）
            status = 0  # 初始化 status 变量（可能用于记录状态码）
            queries = []  # 初始化查询结果列表

            for attempt in range(self._max_retries):  # 内层重试循环，最多重试 max_retries 次
                rt_val = ""  # 预初始化，防御网络异常时 rt_val 未赋值
                try:  # 调用 AI 接口 + 解析 JSON（网络异常也纳入重试）
                    # 调用通用 AI 接口（根据 model_value 自动选择底层接口）
                    rt_val, _, times, status = self._post_deepseek_v2(prompt, task.model_name, task.model_value)
                    rt_val = re.sub(r"^```(?:json)?\s*|\s*```$", "", rt_val.strip())  # 使用正则表达式清理返回内容中的 markdown 代码块标记
                    # 解析 LLM 返回的 JSON
                    data = json.loads(rt_val)  # 将返回内容解析为 JSON 对象
                    data = strip_strings(data)  # 清理数据中的字符串
                    queries = data.get("queries", [])  # 从解析后的数据中获取 queries 列表

                    # queries 必须是列表
                    if not isinstance(queries, list):
                        raise ValueError(f"queries 不是列表，类型={type(queries).__name__}")
                    # 空结果也当作失败，触发重试
                    if len(queries) == 0:  # 检查 queries 是否为空
                        raise ValueError("空结果")  # 抛出空结果异常，触发重试
                except json.JSONDecodeError as e:  # 捕获 JSON 解析失败异常
                    # JSON 格式错误，记录详细日志（含原始返回内容前200字符）
                    logger.warning(f"[{_get_thread_id()} | mode={mode} | tool={tool_name} | model={model_name}] JSON解析失败 | 第{attempt + 1}次 | error={e} | rt_val={rt_val[:200]}...")  # 记录警告日志并显示前200字符
                    if self._state_manager:  # 检查是否有状态管理器
                        self._state_manager.add_attempt_failure(tool_name, mode, model_name)  # 记录尝试失败
                    if attempt < self._max_retries - 1:  # 检查是否还有重试机会
                        continue  # 继续下一次重试
                    else:  # 已达到最大重试次数
                        logger.warning(f"[{_get_thread_id()} | mode={mode} | tool={tool_name} | model={model_name}] 重试耗尽 | 已达最大重试次数({self._max_retries})，跳过本轮")  # 记录重试耗尽日志
                        break  # 跳出内层重试循环
                except Exception as e:  # 捕获所有异常
                    # 本次尝试失败，记录日志和失败次数
                    logger.warning(f"[{_get_thread_id()} | mode={mode} | tool={tool_name} | model={model_name}] 重试失败 | 第{attempt + 1}次 | error={e}")  # 记录警告日志

                    # 记录每次 LLM 调用失败（无论最终是否成功）
                    if self._state_manager:  # 检查是否有状态管理器
                        self._state_manager.add_attempt_failure(tool_name, mode, model_name)  # 记录尝试失败

                    # 如果还没达到最大重试次数，继续下一次尝试
                    if attempt < self._max_retries - 1:  # 检查是否还有重试机会
                        continue  # 继续下一次重试
                    else:  # 已达到最大重试次数
                        # 重试耗尽，跳出内层循环
                        logger.warning(f"[{_get_thread_id()} | mode={mode} | tool={tool_name} | model={model_name}] 重试耗尽 | 已达最大重试次数({self._max_retries})，跳过本轮")  # 记录重试耗尽日志
                        break  # 跳出内层重试循环
                else:  # 如果没有异常（即 JSON 解析成功且 queries 非空）
                    # 本次尝试成功，跳出内层循环
                    success = True  # 设置成功标志为 True
                    break  # 跳出内层重试循环

            # ===================================================================
            # 处理本轮结果
            # ===================================================================

            # 情况1：内层重试全部失败
            if not success:  # 检查是否所有重试都失败了
                logger.error(f"[{_get_thread_id()} | mode={mode} | tool={tool_name} | model={model_name}] 本轮全部重试失败 | 跳过本轮")  # 记录错误日志

                # 记录失败统计
                if self._state_manager:  # 检查是否有状态管理器
                    # 记录失败轮数
                    self._state_manager.add_failure(tool_name, mode, model_name)  # 记录失败轮数统计

                # 跳过本轮，进入下一轮
                # 注意：因为 history_queries 没有更新，下一轮会用同样的 prompt 再试
                continue  # 跳过本轮剩余代码，进入下一轮循环

            # 情况2：内层重试成功
            if self._state_manager:  # 检查是否有状态管理器
                # 记录成功生成的数量（按 tool+mode+model 维度）
                self._state_manager.add_model_mode_success(tool_name, mode, model_name, len(queries))  # 记录模型模式成功数量
                # 记录成功轮数
                self._state_manager.add_successful_round(tool_name, mode, model_name)  # 记录成功轮数
                # 记录成功生成的query数量（用于统计生成数量）
                self._state_manager.add_success_count(tool_name, mode, model_name, len(queries))  # 记录成功生成的 query 数量
                # 记录成功调用LLM的次数（1次调用，不论返回多少条）
                self._state_manager.add_successful_attempt(tool_name, mode, model_name)  # 记录成功调用 LLM 的次数

            # prompt 在本轮内不变，hash 只算一次
            prompt_hash = hashlib.md5(prompt.encode("utf-8")).hexdigest()

            # 收集本轮所有新生成的 query，循环结束后批量更新历史窗口
            new_queries = []

            # 将生成的 query 写入 JSONL 文件
            for query in queries:
                created_at = datetime.utcnow().isoformat()

                record = Record(
                    parent_query=None,
                    parent_jsonl_name=None,
                    tool_name=tool_name,
                    tool_description=tool_description,
                    query=query,
                    mode=mode,
                    stage=task.stage,
                    model_name=model_name,
                    round_index=total_rounds,
                    retry_count=attempt,
                    times=times,
                    status=status,
                    prompt_hash=prompt_hash,
                    created_at=created_at,
                )

                self._writer.append(asdict(record), prompt=prompt)
                new_queries.append(query)
                generated_count += 1

            # 批量更新全局历史 query 窗口（一次锁，避免逐条竞争）
            with self._history_lock:
                if history_key not in self._global_history:
                    self._global_history[history_key] = []
                self._global_history[history_key].extend(new_queries)
                if len(self._global_history[history_key]) > self._windows:
                    self._global_history[history_key] = self._global_history[history_key][-self._windows:]

            logger.debug(f"[{_get_thread_id()} | mode={mode} | tool={tool_name} | model={model_name}] 进度 | 已生成={generated_count}/{target_count}")  # 记录调试日志显示进度

        # ===================================================================
        # 任务完成，返回实际生成的数量
        # ===================================================================
        logger.info(f"[{_get_thread_id()} | mode={mode} | tool={tool_name} | model={model_name}] 任务完成 | stage={task.stage} | 实际生成={generated_count}/{target_count}条")  # 记录任务完成的日志
        return generated_count  # 返回实际生成的 query 数量
