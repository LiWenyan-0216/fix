"""改写执行模块 - 负责改写任务的并发执行。

任务内部循环补齐 batch_size：
  一条原始 query，目标改写出 batch_size 条
  while generated_count < batch_size 循环调用 LLM
  重试耗尽还没凑够 → 就算了，有多少写多少
"""
import hashlib  # 导入哈希库，用于生成 prompt 的 MD5 哈希
import json  # 导入 JSON 库，用于解析 LLM 返回的 JSON 数据
import logging  # 导入日志库，用于记录日志
import re  # 导入正则表达式库，用于清理 LLM 返回的内容
import threading  # 导入线程库，用于实现线程安全
from datetime import datetime  # 导入日期时间类，用于生成时间戳
from dataclasses import asdict  # 导入数据类转换函数

from core.slot_builder import build_slot_values, replace_slots  # 导入槽位构建和替换函数
from models.record import Record  # 导入记录数据模型
from models.task import RewriteTask  # 导入改写任务数据模型
from util import strip_strings  # 导入字符串清理函数

logger = logging.getLogger(__name__)


class RewriterExecutor:
    """改写任务执行器，负责执行单条改写任务。"""

    def __init__(self, post_deepseek_v2_func, batch_size: int, writer, load_prompt_template_func, state_manager=None, max_retries: int = 3, windows: int = 0, per_round_size: int = None):
        """初始化改写执行器。

        Args:
            post_deepseek_v2_func: LLM 调用函数
            batch_size: 默认每条改写出的总条数（task 未设置 batch_size 时使用），即循环终止目标
            writer: JsonlWriter 实例
            load_prompt_template_func: 加载 prompt 模板的函数
            state_manager: StateManager 实例（可选，用于统计）
            max_retries: 最大重试次数
            windows: 历史改写结果窗口大小（按 (tool_name, mode, original_query) 隔离），默认 0 表示不使用历史窗口
            per_round_size: 默认每轮 LLM 请求生成的条数（task 未设置 per_round_size 时使用），填入 $$BATCH_SIZE$$ 槽位。
                            None 时回退到 batch_size（旧行为：每轮请求量=总量目标）
        """
        self._post_deepseek_v2 = post_deepseek_v2_func
        self._batch_size = batch_size
        self._per_round_size = batch_size if per_round_size is None else per_round_size
        self._writer = writer
        self._load_prompt_template_func = load_prompt_template_func
        self._state_manager = state_manager
        self._max_retries = max_retries
        self._windows = windows

        # 按 (tool_name, mode, original_query) 隔离的历史改写窗口
        # 结构: {(tool_name, mode, original_query): [rewritten_query1, rewritten_query2, ...]}
        self._global_history = {}
        self._history_lock = threading.Lock()  # 线程安全锁

    def execute(self, task: RewriteTask) -> int:
        """执行单个改写任务并返回实际生成数量。

        任务内部循环补齐 batch_size（总量目标）：
        - while generated_count < batch_size 持续调用 LLM
        - 每轮请求 current_batch_size = min(per_round_size, remaining) 条
        - 每轮内部有 max_retries 次重试
        - 某轮全部重试失败 → 放弃（补不齐就算了），有多少写多少

        Args:
            task: 改写任务对象

        Returns:
            实际生成的改写记录数量
        """
        tool = task.tool
        mode = task.mode
        model_name = task.model_name
        model_value = task.model_value
        record = task.record
        # batch_size = 总量目标（循环终止）；per_round_size = 每轮 LLM 请求量
        batch_size = max(getattr(task, 'batch_size', self._batch_size), 1)  # 防御非正数
        per_round_size = max(getattr(task, 'per_round_size', self._per_round_size), 1)  # 防御非正数导致死循环
        tool_name = tool["name"]
        tool_description = tool["description"]
        original_query = record.get("query", "")

        logger.info(f"[mode={mode} | tool={tool_name} | model={model_name}] 改写任务启动 | stage={task.stage} | 目标={batch_size}条 | 每轮={per_round_size}条")

        # 加载 prompt 模板
        prompt_template = self._load_prompt_template_func(mode)

        generated_count = 0
        total_rounds = 0
        # 安全上限：按总量目标估算，至少 3 轮，每轮至少返回 1 条的容错
        # 例如 batch_size=50, per_round_size=5 → 理论 10 轮 → 上限 30 轮
        theoretical_rounds = max(batch_size, 1) if per_round_size <= 0 else (batch_size + per_round_size - 1) // per_round_size
        max_total_rounds = max(theoretical_rounds, 1) * 3

        # 从全局历史中获取该 (tool, mode, original_query) 的历史改写结果
        history_key = (tool_name, mode, original_query)

        # ===================================================================
        # 主循环：持续改写直到达标或超过轮次上限
        # ===================================================================
        while generated_count < batch_size and total_rounds < max_total_rounds:
            total_rounds += 1
            remaining = batch_size - generated_count
            # 每轮请求 per_round_size 条，但不超过剩余缺口
            current_batch_size = min(per_round_size, remaining)

            # 每轮重新从全局历史中读取最新的历史改写结果（动态更新）
            with self._history_lock:
                history_queries = list(self._global_history.get(history_key, [])[:self._windows]) if self._windows > 0 else []

            # 构建 prompt（每轮 current_batch_size 不同，prompt 也不同；history_queries 动态更新）
            slot_values = build_slot_values(tool, current_batch_size, history_queries, original_query=original_query)
            try:
                prompt = replace_slots(prompt_template, slot_values)
            except ValueError as e:
                logger.error(f"[mode={mode} | tool={tool_name} | model={model_name}] 槽位替换失败 | error={e}")
                break

            prompt_hash = hashlib.md5(prompt.encode("utf-8")).hexdigest()

            # ===================================================================
            # 内层重试循环：对同一个 prompt 最多重试 max_retries 次
            # ===================================================================
            success = False
            attempt = 0
            times = 0
            status = 0
            queries = []

            for attempt in range(self._max_retries):
                rt_val = ""  # 预初始化，防御网络异常时 rt_val 未赋值
                try:  # 调用 AI 接口 + 解析 JSON（网络异常也纳入重试）
                    rt_val, _, times, status = self._post_deepseek_v2(prompt, model_name, model_value)
                    rt_val = re.sub(r"^```(?:json)?\s*|\s*```$", "", rt_val.strip())

                    data = json.loads(rt_val)
                    data = strip_strings(data)
                    queries = data.get("queries", [])

                    if not isinstance(queries, list):
                        raise ValueError(f"queries 不是列表，类型={type(queries).__name__}")
                    if len(queries) == 0:
                        raise ValueError("空结果")
                except json.JSONDecodeError as e:
                    logger.warning(f"[mode={mode} | tool={tool_name} | model={model_name}] JSON解析失败 | 第{attempt + 1}次 | error={e} | rt_val={rt_val[:200]}...")
                    if self._state_manager:
                        self._state_manager.add_attempt_failure(tool_name, mode, model_name)
                    if attempt < self._max_retries - 1:
                        continue
                    else:
                        logger.warning(f"[mode={mode} | tool={tool_name} | model={model_name}] 重试耗尽 | 跳过本轮")
                        break
                except Exception as e:
                    logger.warning(f"[mode={mode} | tool={tool_name} | model={model_name}] 重试失败 | 第{attempt + 1}次 | error={e}")
                    if self._state_manager:
                        self._state_manager.add_attempt_failure(tool_name, mode, model_name)
                    if attempt < self._max_retries - 1:
                        continue
                    else:
                        logger.warning(f"[mode={mode} | tool={tool_name} | model={model_name}] 重试耗尽 | 跳过本轮")
                        break
                else:
                    success = True
                    break

            # ===================================================================
            # 处理本轮结果
            # ===================================================================
            if not success:
                logger.error(f"[mode={mode} | tool={tool_name} | model={model_name}] 本轮全部重试失败 | 放弃补齐 | 已生成={generated_count}/{batch_size} | original_query={original_query}")
                if self._state_manager:
                    self._state_manager.add_failure(tool_name, mode, model_name)
                    self._state_manager.add_rewrite_failure_record(tool_name, mode, model_name, original_query)
                break  # 补不齐就算了

            # 记录成功统计
            if self._state_manager:
                self._state_manager.add_model_mode_success(tool_name, mode, model_name, len(queries))
                self._state_manager.add_successful_round(tool_name, mode, model_name)
                self._state_manager.add_success_count(tool_name, mode, model_name, len(queries))
                self._state_manager.add_successful_attempt(tool_name, mode, model_name)

            # 收集本轮所有新生成的改写 query，循环结束后批量更新历史窗口
            new_queries = []

            # 写入每条改写结果
            for query in queries:
                created_at = datetime.utcnow().isoformat()

                new_record = Record(
                    parent_query=record.get("query"),
                    parent_jsonl_name=record.get("parent_jsonl_name"),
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

                self._writer.append(asdict(new_record), prompt=prompt)
                new_queries.append(query)
                generated_count += 1

            # 批量更新全局历史改写窗口（一次锁，避免逐条竞争）
            if self._windows > 0 and new_queries:
                with self._history_lock:
                    if history_key not in self._global_history:
                        self._global_history[history_key] = []
                    self._global_history[history_key].extend(new_queries)
                    if len(self._global_history[history_key]) > self._windows:
                        self._global_history[history_key] = self._global_history[history_key][-self._windows:]

            logger.debug(f"[mode={mode} | tool={tool_name} | model={model_name}] 改写进度 | 已生成={generated_count}/{batch_size}")

        logger.info(f"[mode={mode} | tool={tool_name} | model={model_name}] 改写任务完成 | stage={task.stage} | 实际生成={generated_count}/{batch_size}条")
        return generated_count
