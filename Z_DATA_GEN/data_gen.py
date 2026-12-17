"""
异步数据生成模块（并发版本）- 重构版

支持多种生成策略组合，每个模式可以配置：
  - count: 集合，决定模式参与的分配阶段
      正整数 = 固定条数阶段
      0 = 均分剩余阶段
      负整数 = 随机兜底阶段
      空集 set() = 默认均分
  - model: 字典，决定每个模型生成的条数
"""
import os
import sys
import json
import logging
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import prompts as prompts_module
from core.allocator import _allocate_mode_targets
import random
from third_AI import call_ai_api


# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(__file__))

# 配置日志 - 使用根logger确保所有子模块继承配置
root_logger = logging.getLogger()
root_logger.setLevel(logging.DEBUG)

# 日志目录
log_dir = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, f"data_gen_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

# 文件 handler - DEBUG 级别（记录所有详细信息）
file_handler = logging.FileHandler(log_file, encoding='utf-8')
file_handler.setLevel(logging.DEBUG)
file_formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(name)s - %(message)s')
file_handler.setFormatter(file_formatter)
root_logger.addHandler(file_handler)

# 控制台 handler - INFO 级别（只显示重要信息）
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
console_handler.setFormatter(console_formatter)
root_logger.addHandler(console_handler)

# 抑制第三方库的 DEBUG 日志（避免日志过于冗长）
logging.getLogger('urllib3').setLevel(logging.WARNING)

# 模块级logger引用（用于本模块内部使用）
logger = logging.getLogger(__name__)
logger.info(f"日志文件已创建: {log_file}")

from core.tools import load_tools, strip_strings, compute_active_tools
from core.config_loader import load_third_ai_config, load_prompt_template
from core.state_manager import StateManager
from core.writer import JsonlWriter
from core.task_executor import TaskExecutor
from core.allocator import build_phase1_tasks, build_fallback_positive_tasks, build_random_fallback_round, interleave_tasks_by_tool
from core.scheduler import Scheduler
from core.statistics import print_final_statistics, print_rewrite_statistics
from core.rewriter_executor import RewriterExecutor
from core.rewrite_allocator import (
    build_rewrite_phase1_tasks,
    build_rewrite_fallback_positive_tasks,
    build_rewrite_fallback_random_round,
)


# 默认配置路径
_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config", "generate_config.json")
_THIRD_AI_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config", "third_AI_config.json")


def _validate_and_normalize_gen_mode_config(
    gen_mode_config: dict,
    prompt_config: dict,
    third_ai_config: dict,
    all_tool_names: list,
) :
    # 默认生成阶段配置
    if gen_mode_config is None or gen_mode_config == {}:
        gen_mode_config = {}
        for key, val in prompt_config.items():
            if val.get("stage") == "generation":
                gen_mode_config[key] = {}
    else:
        # 校验 gen_mode_config 中的 key 是否在配置文件中存在且 stage 为 generation
        valid_keys = set(prompt_config.keys())
        for mode in gen_mode_config.keys():
            if mode not in valid_keys:
                raise ValueError(f"模式 '{mode}' 不在 generate_config.json 中，可用选项: {list(valid_keys)}")
            # 校验 stage 字段
            val = prompt_config[mode]
            if isinstance(val, dict) and val.get("stage") != "generation":
                raise ValueError(f"模式 '{mode}' 的 stage 为 '{val.get('stage')}'，不是 generation，不能用于 gen_mode_config")
    # 校验 gen_mode_config
    for mode, cfg in gen_mode_config.items():
        if cfg is not None and not isinstance(cfg, dict):
            raise ValueError(f"生成模式 '{mode}' 的配置类型错误: {type(cfg).__name__}，只允许 None 或 dict")
        if cfg is None:
            cfg = {}
            gen_mode_config[mode] = {}
        # 规范化配置项：将 None 转换为默认值
        if cfg.get("count") is None:
            gen_mode_config[mode]["count"] = set()
        if cfg.get("model") is None:
            gen_mode_config[mode]["model"] = {}
        if cfg.get("tools") is None:
            gen_mode_config[mode]["tools"] = []
        # 校验 count 类型
        count = cfg.get("count", set())
        if count is not None and not isinstance(count, set):
            raise ValueError(f"生成模式 '{mode}' 的 count 类型错误: {type(count).__name__}，只允许 set")
        # 校验 model 类型
        model = cfg.get("model", {})
        if model is not None and not isinstance(model, dict):
            raise ValueError(f"生成模式 '{mode}' 的 model 类型错误: {type(model).__name__}，只允许 dict")
        # 校验 model 中的模型名称是否在 third_ai_config 中
        if model:
            invalid_models = [m for m in model.keys() if m not in third_ai_config]
            if invalid_models:
                raise ValueError(f"生成模式 '{mode}' 中配置的模型 {invalid_models} 不在第三方 AI 配置中，可用模型: {list(third_ai_config.keys())}")
        # 校验 tools 类型并验证有效性
        tools_filter = cfg.get("tools", [])
        if tools_filter is not None and not isinstance(tools_filter, list):
            raise ValueError(f"生成模式 '{mode}' 的 tools 类型错误: {type(tools_filter).__name__}，只允许 list")
        # 检查重复工具名并去重
        if tools_filter and len(tools_filter) != len(set(tools_filter)):
            duplicates = [t for t in tools_filter if tools_filter.count(t) > 1]
            logger.warning(f"生成模式 '{mode}' 的 tools 存在重复工具: {list(set(duplicates))}，已自动去重")
            gen_mode_config[mode]["tools"] = list(dict.fromkeys(tools_filter))  # 去重但保持顺序
        # 验证工具名称有效性（使用去重后的列表）
        tools_filter = gen_mode_config[mode].get("tools", [])
        if tools_filter:
            invalid_tools = [t for t in tools_filter if t not in all_tool_names]
            if invalid_tools:
                raise ValueError(f"生成模式 '{mode}' 中存在无效工具: {invalid_tools}，可用工具: {all_tool_names}")
    return gen_mode_config


def _validate_and_normalize_rewrite_mode_config(
    rewrite_mode_config: dict,
    prompt_config: dict,
    third_ai_config: dict,
) -> dict:
    # 默认改写阶段配置：如果为空则从配置文件加载
    if not rewrite_mode_config:
        rewrite_mode_config = {}
        for key, val in prompt_config.items():
            if val.get("stage") == "rewrite":
                rewrite_mode_config[key] = {}

    # 校验 rewrite_mode_config：key 必须在配置文件中存在且 stage 为 rewrite
    valid_rewrite_keys = {k for k, v in prompt_config.items() if isinstance(v, dict) and v.get("stage") == "rewrite"}
    for mode in rewrite_mode_config.keys():
        if mode not in valid_rewrite_keys:
            all_keys = set(prompt_config.keys())
            if mode not in all_keys:
                raise ValueError(f"模式 '{mode}' 不在 generate_config.json 中，可用选项: {list(all_keys)}")
            val = prompt_config[mode]
            actual_stage = val.get("stage") if isinstance(val, dict) else None
            raise ValueError(f"模式 '{mode}' 的 stage 为 '{actual_stage}'，不是 rewrite，不能用于 rewrite_mode_config")

    # 校验 rewrite_mode_config
    for mode, cfg in rewrite_mode_config.items():
        if cfg is not None and not isinstance(cfg, dict):
            raise ValueError(f"改写模式 '{mode}' 的配置类型错误: {type(cfg).__name__}，只允许 None 或 dict")
        if cfg is None:
            rewrite_mode_config[mode] = {}
            cfg = {}

        # 规范化配置项：将 None 转换为默认值
        if cfg.get("count") is None:
            rewrite_mode_config[mode]["count"] = set()
        if cfg.get("model") is None:
            rewrite_mode_config[mode]["model"] = {}

        # 校验 count 类型
        count = cfg.get("count", set())
        if count is not None and not isinstance(count, set):
            raise ValueError(f"改写模式 '{mode}' 的 count 类型错误: {type(count).__name__}，只允许 set")

        # 校验 model 类型
        model = cfg.get("model", {})
        if model is not None and not isinstance(model, dict):
            raise ValueError(f"改写模式 '{mode}' 的 model 类型错误: {type(model).__name__}，只允许 dict")

        # 校验 model 中的模型名称是否在 third_ai_config 中
        if model:
            invalid_models = [m for m in model.keys() if m not in third_ai_config]
            if invalid_models:
                raise ValueError(f"改写模式 '{mode}' 中配置的模型 {invalid_models} 不在第三方 AI 配置中，可用模型: {list(third_ai_config.keys())}")

    return rewrite_mode_config


def _validate_and_normalize_example_rewrite_mode_config(
    example_rewrite_mode_config: dict,
    prompt_config: dict,
    third_ai_config: dict,
) -> dict:
    # 默认示例改写阶段配置：如果为空则从配置文件加载
    if not example_rewrite_mode_config:
        example_rewrite_mode_config = {}
        for key, val in prompt_config.items():
            if val.get("stage") == "example_rewrite":
                example_rewrite_mode_config[key] = {}

    # 校验 example_rewrite_mode_config：key 必须在配置文件中存在且 stage 为 example_rewrite
    valid_example_rewrite_keys = {k for k, v in prompt_config.items() if isinstance(v, dict) and v.get("stage") == "example_rewrite"}
    for mode in example_rewrite_mode_config.keys():
        if mode not in valid_example_rewrite_keys:
            all_keys = set(prompt_config.keys())
            if mode not in all_keys:
                raise ValueError(f"模式 '{mode}' 不在 generate_config.json 中，可用选项: {list(all_keys)}")
            val = prompt_config[mode]
            actual_stage = val.get("stage") if isinstance(val, dict) else None
            raise ValueError(f"模式 '{mode}' 的 stage 为 '{actual_stage}'，不是 example_rewrite，不能用于 example_rewrite_mode_config")

    # 校验 example_rewrite_mode_config
    for mode, cfg in example_rewrite_mode_config.items():
        if cfg is not None and not isinstance(cfg, dict):
            raise ValueError(f"示例改写模式 '{mode}' 的配置类型错误: {type(cfg).__name__}，只允许 None 或 dict")
        if cfg is None:
            example_rewrite_mode_config[mode] = {}
            cfg = {}

        # 规范化配置项：将 None 转换为默认值
        if cfg.get("count") is None:
            example_rewrite_mode_config[mode]["count"] = set()
        if cfg.get("model") is None:
            example_rewrite_mode_config[mode]["model"] = {}

        # 校验 count 类型
        count = cfg.get("count", set())
        if count is not None and not isinstance(count, set):
            raise ValueError(f"示例改写模式 '{mode}' 的 count 类型错误: {type(count).__name__}，只允许 set")

        # 校验 model 类型
        model = cfg.get("model", {})
        if model is not None and not isinstance(model, dict):
            raise ValueError(f"示例改写模式 '{mode}' 的 model 类型错误: {type(model).__name__}，只允许 dict")

        # 校验 model 中的模型名称是否在 third_ai_config 中
        if model:
            invalid_models = [m for m in model.keys() if m not in third_ai_config]
            if invalid_models:
                raise ValueError(f"示例改写模式 '{mode}' 中配置的模型 {invalid_models} 不在第三方 AI 配置中，可用模型: {list(third_ai_config.keys())}")

    return example_rewrite_mode_config


def _extract_examples_to_jsonl(all_tools: list, tools_path: str, output_jsonl_path: str) -> list:
    """将所有工具的 examples 展开成 record 列表并落盘成 jsonl 文件。

    每条 example 对应一条 record，格式和 rewrite 阶段的输入对齐：
        {"query": <example>, "tool_name": <工具名>, "parent_jsonl_name": <工具定义文件名>}

    Args:
        all_tools: 全部工具列表（list[dict]）
        tools_path: 工具定义文件路径，用其 basename 作为 parent_jsonl_name
        output_jsonl_path: 生成阶段的输出 jsonl 路径，用于派生 examples 文件名

    Returns:
        record 列表（list[dict]），同时已写入 <output>_examples.jsonl
    """
    tools_filename = os.path.basename(tools_path)
    examples_jsonl_path = output_jsonl_path.replace('.jsonl', '_examples.jsonl')

    records = []
    empty_example_tools = []
    for tool in all_tools:
        tool_name = tool["name"]
        examples = tool.get("examples", [])
        if not examples:
            empty_example_tools.append(tool_name)
            continue
        for example in examples:
            records.append({
                "query": example,
                "tool_name": tool_name,
                "parent_jsonl_name": tools_filename,
            })

    if empty_example_tools:
        logger.warning(f"[示例改写] 以下 {len(empty_example_tools)} 个工具的 examples 为空，已跳过: {empty_example_tools}")

    with open(examples_jsonl_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info(f"[示例改写] 已提取 {len(records)} 条 example 到 {examples_jsonl_path}")

    return records


def generate_queries_concurrent(
    tools_path: str,
    queries_per_tool: int,
    batch_size: int = 5,
    windows: int = 5,
    output_jsonl_path: str = "output/async_output.jsonl",
    sheet_name: str = "Sheet1",
    gen_mode_config: dict = None,
    example_rewrite_mode_config: dict = None,
    rewrite_mode_config: dict = None,
    third_ai_config_path: str = None,
    global_tools: list = None,
    max_workers: int = 4,
    need_rewrite_path: str = None,
    data_mode: str = "generate",
    first_stage_ratio: float = 0.65,
    rewrite_batch_size: int = 3,
    rewrite_queries_per_query: int = 3,
):
    """并发生成 query 数据。

    三阶段流程（各阶段统计/输出/StateManager 完全独立）：
      1. 生成阶段（data_mode="generate" 时执行）：每个工具生成 queries_per_tool 条
         - 模式间分配：固定阶段（count正整数）+ 均分剩余（count=0/空集的模式）
         - 模式内分配：按 model 权重分配给各模型
         - 统计缺口，进入随机兜底阶段（有 count=-1 的模式）
      2. 改写阶段（P5/P6等，始终执行）：
         - data_mode="generate": 从第一阶段结果按 first_stage_ratio 选取 + 可选外部数据源
         - data_mode="rewrite": 仅用外部数据源（need_rewrite_path 必填）
         - count 正数=百分比，0/空集=均分，-1=兜底
      3. 示例改写阶段（P4等，始终执行）：
         - 数据源为全部工具自带的 examples，自动提取落盘到 <output>_examples.jsonl
         - 每条 example 作为独立 original_query 走改写三步分配，复用改写执行逻辑

    工具过滤优先级：gen_mode_config 中的 tools（模式级别） > global_tools（全局级别） > 全部工具

    Args:
        tools_path: 工具定义文件路径
        queries_per_tool: 每个工具的生成目标条数
        batch_size: 每轮 LLM 调用生成的 query 数量
        windows: 历史 query 窗口大小
        output_jsonl_path: 输出 JSONL 文件路径
        sheet_name: Excel sheet 名称
        gen_mode_config: 生成阶段模式配置字典（P1-P3等，stage="generation"）
        example_rewrite_mode_config: 示例改写阶段模式配置字典（P4等，stage="example_rewrite"）
        rewrite_mode_config: 改写阶段模式配置字典（P5/P6等，stage="rewrite"）
        third_ai_config_path: 第三方 AI 配置文件路径
        global_tools: 全局工具列表，None 表示全部工具；必须在 tools_path 中存在
        max_workers: 最大线程数
        need_rewrite_path: 外部改写数据源路径（JSONL格式），默认 None
        data_mode: 数据模式，"generate"（生成模式）或 "rewrite"（改写模式），默认 "generate"
        first_stage_ratio: 生成模式下从第一阶段选取的比例（0.0~1.0），默认 0.65
        rewrite_batch_size: 改写阶段每轮 LLM 请求生成的 query 数量（填入 $$BATCH_SIZE$$ 槽位），默认 3
        rewrite_queries_per_query: 每条原始 query 改写出的总条数（循环终止目标），默认 3。
            设为大于 rewrite_batch_size 时启用多轮补齐，配合 windows 历史窗口可防重复。
    """
    # 获取全部工具
    all_tools = load_tools(tools_path, sheet_name=sheet_name)
    all_tool_names = list(dict.fromkeys(t["name"] for t in all_tools))  # 去重但保持顺序
    # 校验 global_tools 的有效性（但不预先过滤，交给各模块内部处理）
    if global_tools is not None:
        invalid_tools = [t for t in global_tools if t not in all_tool_names]
        if invalid_tools:
            raise ValueError(f"global_tools 中存在无效工具: {invalid_tools}，可用工具: {all_tool_names}")
    # 获取三方API
    third_ai_config = load_third_ai_config(third_ai_config_path, _THIRD_AI_CONFIG_PATH)
    # 生成数据位置
    os.makedirs(os.path.dirname(output_jsonl_path) or ".", exist_ok=True)
    # 加载配置文件获取 prompt 模板映射
    with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
        prompt_config = json.load(f)
        prompt_config = strip_strings(prompt_config)
    # 默认生成阶段配置
    gen_mode_config = _validate_and_normalize_gen_mode_config(
        gen_mode_config, prompt_config,
        third_ai_config, all_tool_names,
    )
    rewrite_mode_config = _validate_and_normalize_rewrite_mode_config(
        rewrite_mode_config, prompt_config, third_ai_config,
    )
    example_rewrite_mode_config = _validate_and_normalize_example_rewrite_mode_config(
        example_rewrite_mode_config, prompt_config, third_ai_config,
    )
    # 计算本次实际参与生成的工具列表（需在 gen_mode_config 校验规范化之后调用）
    active_tools = compute_active_tools(all_tools, gen_mode_config, global_tools)
    # 初始化核心组件（使用 active_tools 而非 all_tools）
    state_manager = StateManager(active_tools, queries_per_tool)
    writer = JsonlWriter(output_jsonl_path)
    def load_prompt_template_func(mode):
        return load_prompt_template(mode, _CONFIG_PATH, prompts_module)
    
    task_executor = TaskExecutor(
        post_deepseek_v2_func=call_ai_api,
        batch_size=batch_size,
        windows=windows,
        writer=writer,
        load_prompt_template_func=load_prompt_template_func,
        state_manager=state_manager,
        max_retries=5,
    )

    scheduler = Scheduler(ThreadPoolExecutor, max_workers)

    # ===================================================================
    # 第一阶段：生成数据（仅 data_mode="generate" 时执行）
    # ===================================================================
    if data_mode == "generate":
        # 模式间分配（固定 + 均分）- 使用 gen_mode_config
        mode_targets = _allocate_mode_targets(gen_mode_config, queries_per_tool)
        # 构建第一阶段任务并执行
        phase1_tasks = build_phase1_tasks(all_tools, gen_mode_config, third_ai_config, mode_targets, default_batch_size=batch_size, global_tools=global_tools)
        phase1_tasks = interleave_tasks_by_tool(phase1_tasks)
        scheduler.run_phase(phase1_tasks, task_executor, state_manager, "第一阶段（主生成）")
        # 随机兜底（分两步：正数模型先补 → -1 模型真正兜底）
        # 正数模型兜底
        fallback_positive_tasks = build_fallback_positive_tasks(
            all_tools, gen_mode_config, third_ai_config, queries_per_tool, mode_targets, state_manager, default_batch_size=batch_size, global_tools=global_tools
        )
        fallback_positive_tasks = interleave_tasks_by_tool(fallback_positive_tasks)
        scheduler.run_phase(fallback_positive_tasks, task_executor, state_manager, "随机兜底阶段（正数模型）")
        # -1 模型动态循环兜底
        iteration = 0
        max_iterations = 5
        while iteration < max_iterations:
            iteration += 1
            round_tasks = build_random_fallback_round(
                all_tools, gen_mode_config, third_ai_config, mode_targets, state_manager, default_batch_size=batch_size, global_tools=global_tools, iteration=iteration
            )
            if not round_tasks:
                break
            round_tasks = interleave_tasks_by_tool(round_tasks)
            scheduler.run_phase(round_tasks, task_executor, state_manager, f"随机兜底阶段（-1模型，第{iteration}轮）")

        # 打印生成阶段统计报告
        print_final_statistics(
            state_manager=state_manager,
            tools=active_tools,
            queries_per_tool=queries_per_tool,
            output_path=output_jsonl_path,
        )
    else:
        # data_mode="rewrite" 时不执行生成阶段
        logger.info("data_mode='rewrite'，跳过第一阶段生成")
        mode_targets = {}  # 空字典，避免后续引用错误

    # ===================================================================
    # 第二阶段：多样化改写（三步分配 + 独立统计）
    # ===================================================================
    # 校验 data_mode
    if data_mode == "rewrite" and not need_rewrite_path:
        raise ValueError("改写模式（data_mode='rewrite'）下 need_rewrite_path 必须不为空")
    # 改写阶段通过 tool_name 查找工具定义，不支持重名工具
    if len(all_tool_names) != len(all_tools):
        duplicates = [name for name in all_tool_names if [t["name"] for t in all_tools].count(name) > 1]
        raise ValueError(f"工具定义中存在重名工具: {list(set(duplicates))}，改写阶段不支持重名工具")
    # 构建 tools_map（使用 all_tools，因为 active_tools 是字符串列表）
    tools_map = {t["name"]: t for t in all_tools}

    # 准备改写数据源
    rewrite_queries = []

    # 1. 从第一阶段获取数据（仅生成模式）
    first_stage_queries = []
    if data_mode == "generate":
        first_stage_filename = os.path.basename(output_jsonl_path)
        try:
            with open(output_jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        record = json.loads(line)
                        record = strip_strings(record)
                        record["parent_jsonl_name"] = first_stage_filename
                        first_stage_queries.append(record)
        except FileNotFoundError:
            logger.warning(f"JSONL 文件不存在: {output_jsonl_path}")

    # 2. 从外部路径获取数据
    external_queries = []
    if need_rewrite_path:
        external_filename = os.path.basename(need_rewrite_path)
        try:
            with open(need_rewrite_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        record = json.loads(line)
                        record = strip_strings(record)
                        record["parent_jsonl_name"] = external_filename
                        external_queries.append(record)
            logger.info(f"[改写] 从外部文件加载 {len(external_queries)} 条数据: {need_rewrite_path}")
        except FileNotFoundError:
            logger.warning(f"外部改写文件不存在: {need_rewrite_path}")

    # 3. 合并数据
    if data_mode == "generate":
        # 生成模式：从第一阶段按比例选取
        n = len(first_stage_queries)
        select_count = int(n * first_stage_ratio)
        selected_indices = random.sample(range(n), select_count)
        first_stage_selected = [first_stage_queries[i] for i in selected_indices]

        if need_rewrite_path:
            # + 外部数据
            rewrite_queries = first_stage_selected + external_queries
            logger.info(f"[改写] 生成模式 | 第一阶段选取{len(first_stage_selected)}条 (ratio={first_stage_ratio}) + 外部{len(external_queries)}条 = 共{len(rewrite_queries)}条")
        else:
            # 只用第一阶段选取的数据
            rewrite_queries = first_stage_selected
            logger.info(f"[改写] 生成模式 | 从第一阶段选取{len(first_stage_selected)}条 (ratio={first_stage_ratio})")
    elif data_mode == "rewrite":
        # 改写模式：只用外部数据
        rewrite_queries = external_queries
        logger.info(f"[改写] 改写模式 | 从外部文件加载 {len(rewrite_queries)} 条数据")

    # 4. 构建改写任务并执行（三步分配，和生成阶段架构一致）
    # 封装成内部函数：P5/P6 改写 和 P4 示例改写 各调一次，统计/输出/StateManager 完全独立
    def _run_rewrite_phase(queries: list, mode_config: dict, output_path: str, stage_label: str):
        """执行一个改写阶段：独立 writer / state_manager / executor + 三步分配 + 统计。"""
        if not queries:
            logger.warning(f"[{stage_label}] 数据源为空，跳过该阶段 | 输出文件: {output_path}")
            return
        if not mode_config:
            logger.warning(f"[{stage_label}] mode_config 为空，跳过该阶段 | 输出文件: {output_path}")
            return

        writer = JsonlWriter(output_path)
        # 用全部工具名：改写数据源不限于生成阶段产物（可能来自外部文件或全部工具的 examples）
        state_manager = StateManager(all_tool_names, 0)
        executor = RewriterExecutor(
            post_deepseek_v2_func=call_ai_api,
            batch_size=rewrite_queries_per_query,  # 总量目标（循环终止）
            per_round_size=rewrite_batch_size,     # 每轮 LLM 请求量（填入 $$BATCH_SIZE$$）
            writer=writer,
            load_prompt_template_func=load_prompt_template_func,
            state_manager=state_manager,
            max_retries=5,
            windows=windows,  # 传入历史窗口大小，和生成阶段一致
        )

        # === 第一步：正数百分比 + 空集均分 → 正数权重模型 ===
        phase1_tasks, remaining_indices = build_rewrite_phase1_tasks(
            queries=queries,
            mode_config=mode_config,
            third_ai_config=third_ai_config,
            tools_map=tools_map,
            default_batch_size=rewrite_queries_per_query,
            default_per_round_size=rewrite_batch_size,
        )
        scheduler.run_phase(phase1_tasks, executor, state_manager, f"{stage_label}第一步（正比例+均分）")

        # === 第二步：剩余原始 query → -1 模式 + 正数权重模型 ===
        fallback_positive_tasks, remaining_indices = build_rewrite_fallback_positive_tasks(
            queries=queries,
            remaining_indices=remaining_indices,
            mode_config=mode_config,
            third_ai_config=third_ai_config,
            tools_map=tools_map,
            default_batch_size=rewrite_queries_per_query,
            default_per_round_size=rewrite_batch_size,
        )
        scheduler.run_phase(fallback_positive_tasks, executor, state_manager, f"{stage_label}第二步（-1模式+正数模型）")

        # === 第三步：仍剩余 → -1 模式 + -1 权重模型 ===
        fallback_random_tasks, remaining_indices = build_rewrite_fallback_random_round(
            queries=queries,
            remaining_indices=remaining_indices,
            mode_config=mode_config,
            third_ai_config=third_ai_config,
            tools_map=tools_map,
            default_batch_size=rewrite_queries_per_query,
            default_per_round_size=rewrite_batch_size,
        )
        scheduler.run_phase(fallback_random_tasks, executor, state_manager, f"{stage_label}第三步（-1模式+-1模型）")

        logger.info(f"[{stage_label}] 全部完成 | 剩余未分配query={len(remaining_indices)}条 | 输出文件: {output_path}")

        # 打印该阶段统计报告（独立统计）
        print_rewrite_statistics(
            state_manager=state_manager,
            output_path=output_path,
            total_target=len(queries),
            per_query_target=rewrite_queries_per_query,
        )

    # === 改写阶段（P5/P6） ===
    p5p6_output_path = output_jsonl_path.replace('.jsonl', '_rewrite.jsonl')
    _run_rewrite_phase(
        queries=rewrite_queries,
        mode_config=rewrite_mode_config,
        output_path=p5p6_output_path,
        stage_label="改写",
    )

    # === 示例改写阶段（P4） ===
    example_records = _extract_examples_to_jsonl(all_tools, tools_path, output_jsonl_path)
    example_rewrite_output_path = output_jsonl_path.replace('.jsonl', '_example_rewrite.jsonl')
    _run_rewrite_phase(
        queries=example_records,
        mode_config=example_rewrite_mode_config,
        output_path=example_rewrite_output_path,
        stage_label="示例改写",
    )


if __name__ == "__main__":
    # need_rewrite_path=r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/data/260727_badcase/7月badcase_v2.jsonl"
    # tools_path = r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/data/260727_badcase/7月badcase.xlsx"
    # output_path = r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260727/P5_改写/V2/7月badcase_260727_P5_重点优化_output.jsonl"
    # generate_queries_concurrent(
    #     tools_path,
    #     queries_per_tool=50,
    #     batch_size=5,
    #     windows=20,
    #     output_jsonl_path=output_path,
    #     sheet_name="API",
    #     gen_mode_config=None,
    #     example_rewrite_mode_config={'P4':{"count":{0}}},
    #     rewrite_mode_config={'P5':{"count":{100}}},
    #     max_workers=50,
    #     need_rewrite_path=need_rewrite_path,
    #     data_mode="rewrite",
    #     first_stage_ratio=0,
    #     rewrite_batch_size=3,
    #     rewrite_queries_per_query=3,
    # )
    # output_path = r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260727/P6_改写/V2/7月badcase_260727_P6_重点优化_output.jsonl"
    # generate_queries_concurrent(
    #     tools_path,
    #     queries_per_tool=50,
    #     batch_size=5,
    #     windows=20,
    #     output_jsonl_path=output_path,
    #     sheet_name="API",
    #     gen_mode_config=None,
    #     example_rewrite_mode_config={'P4':{"count":{0}}},
    #     rewrite_mode_config={'P6':{"count":{100}}},
    #     max_workers=50,
    #     need_rewrite_path=need_rewrite_path,
    #     data_mode="rewrite",
    #     first_stage_ratio=0,
    #     rewrite_batch_size=3,
    #     rewrite_queries_per_query=3,
    # )
    # {
    #     "P1": {
    #         "count": {2},                              # 集合，分配策略
    #         "model": {"Qwen-3.5plus": 2, "doubao": 1}, # 字典，模型权重
    #         "tools": ["weather_query", "calculator"],  # 列表，工具过滤
    #         "batch_size": 10                           # 可选，覆盖全局 batch_size
    #     },
    #     "P2": None,  # None 等同于 {}（默认配置）
    # }


    # # vlm&llm
    # need_rewrite_path=r""
    # tools_path = r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/data/260803/vlm&llm变动工具_完整定义.xlsx"
    # output_path = r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260803/P5_改写/8月新需求数据vlm&llm_output.jsonl"
    # generate_queries_concurrent(
    #     tools_path,
    #     queries_per_tool=76,
    #     batch_size=5,
    #     windows=20,
    #     output_jsonl_path=output_path,
    #     sheet_name="Sheet1",
    #     gen_mode_config={"P1":{"count": {35},"model":{"gpt-5.4": 1}},"P3":{"count": {35},"model":{"gpt-5.4": 1}},"P7":{"count": {6},"model":{"gpt-5.4": 1}}},
    #     example_rewrite_mode_config={},
    #     rewrite_mode_config={"P5": {"count": {50}}, "P6": {"count": {50}}},
    #     max_workers=200,
    #     first_stage_ratio=0.65,
    #     rewrite_batch_size=1,
    #     rewrite_queries_per_query=1,
    # )

    # # skill
    # need_rewrite_path=r""
    # tools_path = r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/data/260803/20260721_214912_M9_Skill专用.xlsx"
    # output_path = r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/output/260803/P5_改写/8月新需求数据skill_output.jsonl"
    # generate_queries_concurrent(
    #     tools_path,
    #     queries_per_tool=73,
    #     batch_size=5,
    #     windows=20,
    #     output_jsonl_path=output_path,
    #     sheet_name="工具定义",
    #     gen_mode_config={"P1":{"count": {35},"model":{"gpt-5.4": 1}},"P2":{"count": {35},"model":{"gpt-5.4": 1}},"P7":{"count": {3},"model":{"gpt-5.4": 1}}},
    #     example_rewrite_mode_config={},
    #     rewrite_mode_config={"P5": {"count": {50}}, "P6": {"count": {50}}},
    #     max_workers=200,
    #     first_stage_ratio=0.65,
    #     rewrite_batch_size=1,
    #     rewrite_queries_per_query=1,
    # )



    # vlm&llm
    need_rewrite_path=r""
    tools_path = r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/data/260803/vlm&llm变动工具_完整定义.xlsx"
    output_path = r"/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/data/260811/P5_改写/8月新需求数据vlm&llm_output.jsonl"
    generate_queries_concurrent(
        tools_path,
        queries_per_tool=76,
        batch_size=5,
        windows=20,
        output_jsonl_path=output_path,
        sheet_name="Sheet1",
        gen_mode_config={"P1":{"count": {35},"model":{"Qwen3.7-Plus": 1}},"P3":{"count": {35},"model":{"Qwen3.7-Plus": 1}},"P7":{"count": {6},"model":{"Qwen3.7-Plus": 1}}},
        example_rewrite_mode_config={},
        rewrite_mode_config={"P5": {"count": {50}}, "P6": {"count": {50}}},
        max_workers=200,
        first_stage_ratio=0.65,
        rewrite_batch_size=1,
        rewrite_queries_per_query=1,
    )