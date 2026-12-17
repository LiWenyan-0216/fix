"""过滤任务分配模块。

路由逻辑：
  - 1 个工具的 record → 走所有 stage="single_tool" 的模式（P7等）
  - 多个工具的 record → 走所有 stage="multi_tools" 的模式（P8等）
  - 全量数据都测试
  - 如果有多个同 stage 的模式（如 P7/P9/P10 都是 single_tool），每个 Query 都走一遍

模型选择规则（和生成系统 core/allocator.py 一致）：
  1. 有正数权重 → 最大余数法按权重比例精确分配任务数到各模型
  2. 没正数但有 -1 → 每个任务 random.choice(-1 模型)
  3. 都没有 → 每个任务 random.choice(全局模型)
"""
import json
import logging
import random
from typing import List

from models.task import FilterTask

logger = logging.getLogger(__name__)


def build_filter_tasks(
    records: list,
    filter_mode_config: dict,
    third_ai_config: dict,
    tools_map: dict,
) -> List[FilterTask]:
    """构建过滤任务列表。
    Args:
        records: 待过滤的 record 列表（每条含 query, tool_names, row_index）
        filter_mode_config: 过滤模式配置 {mode: {model: {...}, _stage: "single_tool"/"multi_tools"}}
        third_ai_config: 第三方 AI 配置
        tools_map: {tool_name: tool_dict} 映射
    Returns:
        FilterTask 列表
    """
    modes = list(filter_mode_config.keys())
    if not modes:
        logger.warning("无过滤模式配置，返回空任务列表")
        return []
    # 按 stage 分组模式（_stage 已在主入口校验过，只可能是 single_tool 或 multi_tools）
    single_tool_modes = [m for m in modes if filter_mode_config[m].get("_stage") == "single_tool"]
    multi_tools_modes = [m for m in modes if filter_mode_config[m].get("_stage") == "multi_tools"]
    logger.info(f"[过滤分配] 模式分组 | single_tool={single_tool_modes} | multi_tools={multi_tools_modes}")
    # ===================================================================
    # Step 1: 收集每个 mode 的任务候选（不分配模型）
    # ===================================================================
    # mode_candidates[mode] = list of (record, tools_list, stage_label, tool_apis)
    mode_candidates = {mode: [] for mode in modes}
    single_count = 0
    multi_count = 0

    for record in records:
        query = record.get("query", "")
        tool_names = record.get("tool_names", [])
        if not query:
            raise ValueError(f"query 为空")
        if not tool_names:
            raise ValueError(f"tool_names 列为空")

        # 解析该 record 的工具定义列表（校验无效工具名）
        row_tools = []
        for tn in tool_names:
            tool = tools_map.get(tn)
            if tool is None:
                raise ValueError(f"record 的 tool_name='{tn}' 不在工具定义中 | row={record.get('row_index', '?')} | query={query}")
            row_tools.append(tool)

        # 生成 tool_apis（工具定义的 JSON 列表字符串，输出用）
        tool_apis = _build_tool_apis(row_tools)
        tools_list_simple = [_tool_to_simple(t) for t in row_tools]

        num_tools = len(row_tools)

        if num_tools == 1:
            # 1 个工具 → 走所有 single_tool 模式
            single_count += 1
            for mode in single_tool_modes:
                stage_label = f"filter_{filter_mode_config[mode]['_stage']}"
                mode_candidates[mode].append((
                    dict(record), tools_list_simple, stage_label, tool_apis,
                ))
        else:
            # 多个工具 → 走所有 multi_tools 模式
            multi_count += 1
            for mode in multi_tools_modes:
                stage_label = f"filter_{filter_mode_config[mode]['_stage']}"
                mode_candidates[mode].append((
                    dict(record), tools_list_simple, stage_label, tool_apis,
                ))

    logger.info(f"[过滤分配] 数据分组 | 单工具record={single_count} | 多工具record={multi_count}")

    # ===================================================================
    # Step 2: 对每个 mode 按模型选择规则分配模型
    # ===================================================================
    tasks: List[FilterTask] = []

    for mode in modes:
        candidates = mode_candidates[mode]
        if not candidates:
            logger.info(f"模式 '{mode}' 无任务候选，跳过")
            continue

        cfg = filter_mode_config[mode]
        model_cfg = cfg.get("model", {})
        if model_cfg is None:
            model_cfg = {}
        # 正数权重模型
        weights = {m: v for m, v in model_cfg.items() if isinstance(v, int) and v > 0}
        if weights:
            # 规则1: 有正数权重 → 最大余数法按权重比例分配
            model_targets = _largest_remainder_allocation(weights, len(candidates))
            idx = 0
            for model_name, model_target in model_targets.items():
                if model_target <= 0:
                    continue
                if model_name not in third_ai_config:
                    raise ValueError(f"模式 '{mode}' 中配置的模型 '{model_name}' 不在第三方 AI 配置中，可用: {list(third_ai_config.keys())}")
                model_value = third_ai_config[model_name]
                for i in range(model_target):
                    record, tools_list, stage_label, tool_apis = candidates[idx + i]
                    tasks.append(FilterTask(
                        record=record,
                        mode=mode,
                        model_name=model_name,
                        model_value=model_value,
                        tools_list=tools_list,
                        stage=stage_label,
                        tool_apis=tool_apis,
                    ))
                idx += model_target
            logger.info(f"模式 '{mode}' 正数权重分配 | 任务数={len(candidates)} | 分配={model_targets}")
        else:
            # 规则2/3: 没正数权重
            random_models = [m for m, v in model_cfg.items() if isinstance(v, int) and v < 0]
            if not random_models:
                # 规则3: 全局兜底
                random_models = list(third_ai_config.keys())
                if not random_models:
                    logger.warning(f"模式 '{mode}' 无可用模型，跳过 {len(candidates)} 个任务")
                    continue
                logger.info(f"模式 '{mode}' 全局随机选模型 | 任务数={len(candidates)} | 候选模型={random_models}")
            else:
                logger.info(f"模式 '{mode}' -1模型随机选 | 任务数={len(candidates)} | 候选模型={random_models}")

            # 规则2: 每个任务 random.choice
            for record, tools_list, stage_label, tool_apis in candidates:
                model_name = random.choice(random_models)
                if model_name not in third_ai_config:
                    raise ValueError(f"模式 '{mode}' 中配置的模型 '{model_name}' 不在第三方 AI 配置中，可用: {list(third_ai_config.keys())}")
                model_value = third_ai_config[model_name]
                tasks.append(FilterTask(
                    record=record,
                    mode=mode,
                    model_name=model_name,
                    model_value=model_value,
                    tools_list=tools_list,
                    stage=stage_label,
                    tool_apis=tool_apis,
                ))

    logger.info(f"[过滤分配] 完成 | 总任务数={len(tasks)} | 模式={modes}")
    return tasks


def _build_tool_apis(tools: list) -> str:
    """从工具定义列表生成 tool_apis JSON 字符串（输出列用）。

    输出格式和 load_tools_from_json 的输入格式一致：
    [{"name":"","description":"","inputSchema":{"type":"object","properties":{...},"required":[]},"examples":[{"query":"..."},...]}]
    """
    apis = []
    for tool in tools:
        # examples 从 string 列表转回 [{"query": "..."}] 格式
        examples_raw = tool.get("examples", [])
        examples = [{"query": q} for q in examples_raw] if isinstance(examples_raw, list) else []
        apis.append({
            "name": tool.get("name", ""),
            "description": tool.get("description", ""),
            "inputSchema": {
                "type": "object",
                "properties": tool.get("parameters", {}),
                "required": tool.get("required", []),
            },
            "examples": examples,
        })
    return json.dumps(apis, ensure_ascii=False)


def _largest_remainder_allocation(weights: dict, target: int) -> dict:
    """使用最大余数法进行权重分配（和 core/allocator.py 完全一致）。"""
    total_weight = sum(weights.values())
    raw_allocations = {m: (target * w) / total_weight for m, w in weights.items()}
    model_targets = {m: int(raw) for m, raw in raw_allocations.items()}
    remainders = {m: raw - int(raw) for m, raw in raw_allocations.items()}
    allocated_sum = sum(model_targets.values())
    remaining_slots = target - allocated_sum
    if remaining_slots > 0:
        sorted_by_remainder = sorted(remainders.keys(), key=lambda x: remainders[x], reverse=True)
        for i in range(min(remaining_slots, len(sorted_by_remainder))):
            model_targets[sorted_by_remainder[i]] += 1
    return model_targets


def _tool_to_simple(tool: dict) -> dict:
    """把工具定义转为 prompt 用的精简格式。"""
    return {
        "name": tool.get("name", ""),
        "description": tool.get("description", ""),
        "parameters": tool.get("parameters", {}),
        "required": tool.get("required", []),
        "examples": tool.get("examples", []),
    }