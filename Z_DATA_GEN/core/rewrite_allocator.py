"""改写任务分配模块（三步分配逻辑，和生成阶段架构一致）。

三步分配（补的是剩余原始 query，不是 task 内部缺口）：
  1. 正数百分比 + 空集均分 → 正数权重模型
  2. 剩余原始 query → -1 模式 + 正数权重模型
  3. 仍剩余 → -1 模式 + -1 权重模型

task 内部（补的是 batch_size）：
  一条原始 query，目标改写出 batch_size 条
  while generated_count < batch_size 循环调用 LLM
  重试耗尽还没凑够 → 就算了，有多少写多少
"""
import logging
import random
from typing import List, Tuple, Set

from core.allocator import _largest_remainder_allocation
from models.task import RewriteTask

logger = logging.getLogger(__name__)


def _allocate_rewrite_mode_targets(mode_config: dict, total_queries: int) -> dict:
    """计算每个改写模式应该选取的原始 query 数量（正数百分比 + 空集均分）。

    分配规则：
    1. 正数百分比（如 {30}）→ 先从总量中按百分比选走（不看 0/-1，有正数就走）
    2. 空集 set() → 均分剩余（{0} 不均分，{0} 表示比例为0不参与）
    3. -1 → 不参与此步骤（留给兜底阶段）

    Returns:
        {mode: select_count} 字典
    """
    # ===================================================================
    # 第一步：收集正数百分比，校验单模式 + 跨模式总和
    # ===================================================================
    mode_pcts = {}
    pct_total = 0

    for mode, cfg in mode_config.items():
        count = cfg.get("count", set())
        if count is None:
            count = set()

        # 有正数就走百分比阶段（0/-1 不影响），多个正数累加
        positive_values = [v for v in count if isinstance(v, int) and v > 0]
        if positive_values:
            pct = sum(positive_values)
            if pct > 100:
                raise ValueError(f"改写模式 '{mode}' 的 count 百分比总和 ({pct}) 超过了 100。请调整 count 配置，确保正数之和 <= 100")
            mode_pcts[mode] = pct
            pct_total += pct

    if pct_total > 100:
        raise ValueError(f"改写模式间百分比总和 ({pct_total}) 超过了 100。请调整 mode_config 中的 count 配置，确保各模式正数百分比之和 <= 100")

    # ===================================================================
    # 第二步：百分比转条数
    # ===================================================================
    percentage_total = 0
    percentage_modes = {}
    for mode, pct in mode_pcts.items():
        count_val = int(total_queries * pct / 100.0)
        percentage_modes[mode] = count_val
        percentage_total += count_val

    # ===================================================================
    # 第三步：计算剩余
    # ===================================================================
    remaining = total_queries - percentage_total

    # ===================================================================
    # 第四步：找出均分模式（只有空集 set() 才均分）
    # ===================================================================
    equal_modes = []
    for mode, cfg in mode_config.items():
        count = cfg.get("count", set())
        if count is None:
            count = set()
        if len(count) == 0:
            equal_modes.append(mode)

    # ===================================================================
    # 第五步：均分剩余
    # ===================================================================
    num_equal = len(equal_modes)
    equal_allocation = {}

    if num_equal > 0 and remaining > 0:
        per_mode = remaining // num_equal
        remainder = remaining % num_equal
        extra_indices = set(random.sample(range(num_equal), remainder)) if remainder > 0 else set()

        for i, mode in enumerate(equal_modes):
            equal_allocation[mode] = per_mode + (1 if i in extra_indices else 0)
    else:
        for mode in equal_modes:
            equal_allocation[mode] = 0

    # ===================================================================
    # 第六步：合并结果（不包含 -1 模式）
    # ===================================================================
    mode_targets = {}
    mode_targets.update(percentage_modes)
    mode_targets.update(equal_allocation)

    logger.info(f"[改写分配] 第一阶段模式目标 | 总量={total_queries} | 百分比部分={percentage_total} | 剩余={remaining} | 结果={mode_targets}")
    return mode_targets


def _build_single_rewrite_task(
    record: dict,
    mode: str,
    model_name: str,
    model_value: dict,
    tools_map: dict,
    stage: str,
    batch_size: int,
    per_round_size: int,
) -> RewriteTask:
    """构建单条改写任务（含 tool_name 校验）。"""
    tool_name = record.get("tool_name", "")
    if not tool_name:
        raise ValueError(f"改写记录缺少 tool_name 字段，record={record}")
    tool = tools_map.get(tool_name)
    if tool is None:
        raise ValueError(f"tool_name='{tool_name}' 不在工具定义中，可用工具: {list(tools_map.keys())}")
    return RewriteTask(
        tool=tool,
        mode=mode,
        model_name=model_name,
        model_value=model_value,
        record=record,
        stage=stage,
        batch_size=batch_size,
        per_round_size=per_round_size,
    )


def _build_tasks_with_positive_models(
    mode: str,
    selected_queries: List[dict],
    mode_config: dict,
    third_ai_config: dict,
    tools_map: dict,
    default_batch_size: int,
    stage: str,
    default_per_round_size: int,
) -> List[RewriteTask]:
    """为单个模式创建改写任务，使用正数权重模型（_largest_remainder_allocation 精确分配）。

    没有正数权重模型时（{} 或 None），每条 query 独立随机选一个可用模型。
    """
    tasks = []
    total = len(selected_queries)
    if total == 0:
        return tasks

    cfg = mode_config[mode]
    batch_size = max(cfg.get("batch_size", default_batch_size), 1)  # 防御非正数
    per_round_size = max(cfg.get("per_round_size", default_per_round_size), 1)  # 防御非正数
    model_cfg = cfg.get("model", {})
    if model_cfg is None:
        model_cfg = {}

    # 筛选正数权重
    weights = {m: v for m, v in model_cfg.items() if isinstance(v, int) and v > 0}
    if weights:
        # 有正数权重，按权重精确分配
        model_targets = _largest_remainder_allocation(weights, total)

        # 随机打乱后按模型分配数量切片，保证每个模型拿到的 query 是随机的
        shuffled = random.sample(selected_queries, total)
        offset = 0
        for model_name, model_count in model_targets.items():
            if model_count <= 0:
                continue
            if model_name not in third_ai_config:
                raise ValueError(f"模型 '{model_name}' 不在 third_ai_config 中，可用: {list(third_ai_config.keys())}")
            model_value = third_ai_config[model_name]

            model_queries = shuffled[offset:offset + model_count]
            offset += model_count

            for record in model_queries:
                tasks.append(_build_single_rewrite_task(
                    record, mode, model_name, model_value, tools_map, f"{stage}_weighted", batch_size, per_round_size
                ))
    else:
        # 没有正数权重，优先 -1 模型，既没有正数也没有 -1 就用全局所有模型
        random_models = [m for m, v in model_cfg.items() if isinstance(v, int) and v < 0]
        if not random_models:
            random_models = list(third_ai_config.keys())
            if not random_models:
                raise ValueError("third_ai_config 为空，没有可用模型")
        for record in selected_queries:
            chosen = random.choice(random_models)
            if chosen not in third_ai_config:
                raise ValueError(f"模型 '{chosen}' 不在 third_ai_config 中，可用: {list(third_ai_config.keys())}")
            model_value = third_ai_config[chosen]
            tasks.append(_build_single_rewrite_task(
                record, mode, chosen, model_value, tools_map, f"{stage}_random", batch_size, per_round_size
            ))

    return tasks


def _build_tasks_with_random_models(
    mode: str,
    selected_queries: List[dict],
    mode_config: dict,
    third_ai_config: dict,
    tools_map: dict,
    default_batch_size: int,
    stage: str,
    default_per_round_size: int,
) -> List[RewriteTask]:
    """为单个模式创建改写任务，使用 -1 权重模型（每条 query 随机选一个 -1 模型）。

    和生成阶段 fallback_random 一致：随机选择一个 -1 模型。
    """
    tasks = []
    if not selected_queries:
        return tasks

    cfg = mode_config[mode]
    batch_size = max(cfg.get("batch_size", default_batch_size), 1)  # 防御非正数
    per_round_size = max(cfg.get("per_round_size", default_per_round_size), 1)  # 防御非正数
    model_cfg = cfg.get("model", {})
    if model_cfg is None:
        model_cfg = {}

    # 模型选择：优先 -1 模型，既没有正数也没有 -1 就用全局所有模型
    random_models = [m for m, v in model_cfg.items() if isinstance(v, int) and v < 0]
    if not random_models:
        random_models = list(third_ai_config.keys())
        if not random_models:
            return tasks

    for record in selected_queries:
        chosen = random.choice(random_models)
        if chosen not in third_ai_config:
            raise ValueError(f"模型 '{chosen}' 不在 third_ai_config 中，可用: {list(third_ai_config.keys())}")
        model_value = third_ai_config[chosen]
        tasks.append(_build_single_rewrite_task(
            record, mode, chosen, model_value, tools_map, stage, batch_size, per_round_size
        ))

    return tasks


def build_rewrite_phase1_tasks(
    queries: List[dict],
    mode_config: dict,
    third_ai_config: dict,
    tools_map: dict,
    default_batch_size: int = 1,
    default_per_round_size: int = 1,
) -> Tuple[List[RewriteTask], Set[int]]:
    """构建改写第一阶段任务（正数百分比 + 空集均分 → 正数权重模型）。

    Returns:
        (tasks, remaining_indices) — 任务列表和未分配的 query 索引集合
    """
    total_queries = len(queries)
    if total_queries == 0:
        return [], set()

    # 第一步：计算每个模式的选取数量（正数百分比 + 均分）
    mode_targets = _allocate_rewrite_mode_targets(mode_config, total_queries)

    # 第二步：按分配结果选取 query（去重）
    remaining_indices = set(range(total_queries))
    all_tasks = []

    for mode, count in mode_targets.items():
        actual_count = min(count, len(remaining_indices))
        if actual_count <= 0:
            continue

        selected = random.sample(list(remaining_indices), actual_count)
        remaining_indices -= set(selected)
        selected_queries = [queries[i] for i in selected]

        tasks = _build_tasks_with_positive_models(
            mode=mode,
            selected_queries=selected_queries,
            mode_config=mode_config,
            third_ai_config=third_ai_config,
            tools_map=tools_map,
            default_batch_size=default_batch_size,
            stage="rewrite_phase1",
            default_per_round_size=default_per_round_size,
        )
        all_tasks.extend(tasks)

    logger.info(f"[改写分配] 第一阶段完成 | 任务数={len(all_tasks)} | 剩余query={len(remaining_indices)}")
    return all_tasks, remaining_indices


def build_rewrite_fallback_positive_tasks(
    queries: List[dict],
    remaining_indices: Set[int],
    mode_config: dict,
    third_ai_config: dict,
    tools_map: dict,
    default_batch_size: int = 1,
    default_per_round_size: int = 1,
) -> Tuple[List[RewriteTask], Set[int]]:
    """构建改写兜底任务（-1 模式 + 正数权重模型，从剩余 query 分配）。

    每条剩余 query 独立随机选一个 -1 模式（有正数权重模型的），按模式分组后
    每组用正数权重模型精确分配。

    Returns:
        (tasks, remaining_indices) — 任务列表和更新后的未分配索引集合
    """
    if not remaining_indices:
        return [], remaining_indices

    # 找出 -1 模式且有正数权重模型的
    minus_one_modes = []
    for mode, cfg in mode_config.items():
        count = cfg.get("count", set())
        if count is None:
            count = set()
        if -1 in count:
            model_cfg = cfg.get("model", {})
            if model_cfg is None:
                model_cfg = {}
            weights = {m: v for m, v in model_cfg.items() if isinstance(v, int) and v > 0}
            if weights:
                minus_one_modes.append(mode)

    if not minus_one_modes:
        return [], remaining_indices

    # 每条剩余 query 独立随机选一个 -1 模式，按模式分组
    mode_to_queries = {mode: [] for mode in minus_one_modes}
    for idx in remaining_indices:
        chosen_mode = random.choice(minus_one_modes)
        mode_to_queries[chosen_mode].append(queries[idx])

    # 每个模式用正数权重模型精确分配
    all_tasks = []
    for mode in minus_one_modes:
        selected_queries = mode_to_queries[mode]
        if not selected_queries:
            continue

        tasks = _build_tasks_with_positive_models(
            mode=mode,
            selected_queries=selected_queries,
            mode_config=mode_config,
            third_ai_config=third_ai_config,
            tools_map=tools_map,
            default_batch_size=default_batch_size,
            stage="rewrite_fallback_positive",
            default_per_round_size=default_per_round_size,
        )
        all_tasks.extend(tasks)

    remaining_indices = set()
    logger.info(f"[改写分配] 兜底（正数模型）完成 | 任务数={len(all_tasks)} | 剩余query={len(remaining_indices)}")
    return all_tasks, remaining_indices


def build_rewrite_fallback_random_round(
    queries: List[dict],
    remaining_indices: Set[int],
    mode_config: dict,
    third_ai_config: dict,
    tools_map: dict,
    default_batch_size: int = 1,
    default_per_round_size: int = 1,
) -> Tuple[List[RewriteTask], Set[int]]:
    """构建改写随机兜底任务（-1 模式 + 随机模型，从仍剩余 query 分配）。

    每条剩余 query 独立随机选一个 -1 模式（没有正数权重模型的，有正数的在第二步处理了），
    按模式分组后每组每条 query 独立随机选一个模型：
    优先 -1 模型，既没有正数也没有 -1 就用全局所有模型。一次性分完。

    Returns:
        (tasks, remaining_indices) — 任务列表和更新后的未分配索引集合
    """
    if not remaining_indices:
        return [], remaining_indices

    # 找出 -1 模式且没有正数权重模型的（有正数的在第二步处理了）
    minus_one_modes = []
    for mode, cfg in mode_config.items():
        count = cfg.get("count", set())
        if count is None:
            count = set()
        if -1 in count:
            model_cfg = cfg.get("model", {})
            if model_cfg is None:
                model_cfg = {}
            weights = {m: v for m, v in model_cfg.items() if isinstance(v, int) and v > 0}
            if not weights:
                minus_one_modes.append(mode)

    if not minus_one_modes:
        return [], remaining_indices

    # 每条剩余 query 独立随机选一个 -1 模式，按模式分组
    mode_to_queries = {mode: [] for mode in minus_one_modes}
    for idx in remaining_indices:
        chosen_mode = random.choice(minus_one_modes)
        mode_to_queries[chosen_mode].append(queries[idx])

    # 每个模式每条 query 独立随机选模型（优先 -1，没有则全局）
    all_tasks = []
    for mode in minus_one_modes:
        selected_queries = mode_to_queries[mode]
        if not selected_queries:
            continue

        tasks = _build_tasks_with_random_models(
            mode=mode,
            selected_queries=selected_queries,
            mode_config=mode_config,
            third_ai_config=third_ai_config,
            tools_map=tools_map,
            default_batch_size=default_batch_size,
            stage="rewrite_fallback_random",
            default_per_round_size=default_per_round_size,
        )
        all_tasks.extend(tasks)

    remaining_indices = set()
    logger.info(f"[改写分配] 兜底（-1模型）完成 | 任务数={len(all_tasks)} | 剩余query={len(remaining_indices)}")
    return all_tasks, remaining_indices
