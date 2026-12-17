"""任务分配模块（核心分配逻辑）。"""  # 定义本模块为任务分配模块，负责核心分配逻辑
import logging  # 导入日志库，用于记录日志
import random  # 导入随机数库，用于随机选择和采样
from typing import List  # 导入类型提示模块

from models.task import Task  # 导入任务数据模型
from core.tools import check_tools_filter  # 导入工具过滤函数

logger = logging.getLogger(__name__)  # 创建模块级日志记录器


def interleave_tasks_by_tool(tasks: list) -> list:
    """按工具交错排列任务（AAA BBB CCC → ABC ABC ABC），使同一工具的任务尽量分散。

    将 tool-major 顺序重排为交错顺序，使同一工具的任务在列表中相隔尽可能远。
    在并发执行时，确保同一工具的后续任务能读取到先前任务写入的历史窗口。

    Args:
        tasks: 原始任务列表（tool-major 顺序）
    Returns:
        交错排列后的任务列表
    """
    if not tasks:
        return tasks
    # 按工具名分组，保持组内顺序
    groups = {}
    for task in tasks:
        key = task.tool["name"]
        groups.setdefault(key, []).append(task)
    # 轮流从每组取一个任务
    result = []
    max_len = max(len(g) for g in groups.values())
    for i in range(max_len):
        for group in groups.values():
            if i < len(group):
                result.append(group[i])
    return result


def build_phase1_tasks(  # 定义构建第一阶段任务的函数
    tools: list,  # 全部工具列表参数
    mode_config: dict,  # 模式配置参数
    third_ai_config: dict,  # 第三方 AI 配置参数
    mode_targets: dict,  # 模式目标字典参数
    default_batch_size: int = 5,  # 默认 batch_size 参数
    global_tools: list = None,  # 全局工具列表参数
) -> List[Task]:  # 返回任务列表类型
    """构建第一阶段（主生成）任务列表。
    包含固定阶段和均分阶段的分配。
    Args:
        tools: 全部工具列表
        mode_config: 模式配置
        third_ai_config: 第三方 AI 配置
        mode_targets: 模式目标字典（由主流程计算）
        default_batch_size: 默认 batch_size，当 mode_config 未设置时使用
        global_tools: 全局工具列表（可选）
    Returns:
        任务列表
    """
    tasks = []  # 初始化任务列表
    for tool in tools:  # 遍历每个工具
        tool_name = tool["name"]  # 提取工具名称
        for mode, target in mode_targets.items():  # 遍历每个模式及其目标
            cfg = mode_config[mode]  # 获取该模式的配置
            if not check_tools_filter(cfg, tool_name, global_tools):  # 检查工具是否应该参与此模式，不匹配则跳过
                continue  # 跳过该模式
            if target <= 0:  # 如果目标数量小于等于 0
                continue  # 跳过该模式
            batch_size = cfg.get("batch_size", default_batch_size)  # 获取 batch_size 配置（优先使用模式配置，否则用默认值）
            batch_size = max(batch_size, 1)  # 防御非正数导致 while 死循环
            model_cfg = cfg.get("model", {})  # 获取模型配置
            if model_cfg is None:
                model_cfg = {}
            weights = {m: v for m, v in model_cfg.items() if isinstance(v, int) and v > 0}  # 筛选出正数权重的模型
            if weights:  # 有正数权重，按权重精确分配
                model_targets = _largest_remainder_allocation(weights, target)  # 使用最大余数法分配模型目标
                for model_name, model_target in model_targets.items():  # 遍历每个模型及其目标
                    if model_target <= 0:  # 如果模型目标小于等于 0
                        continue  # 跳过该模型
                    if model_name not in third_ai_config:
                        raise ValueError(f"模式 '{mode}' 中配置的模型 '{model_name}' 不在第三方 AI 配置中，可用: {list(third_ai_config.keys())}")
                    model_value = third_ai_config[model_name]  # 获取模型的完整配置
                    tasks.append(Task(  # 创建任务对象并添加到列表
                        tool=tool,  # 工具配置
                        mode=mode,  # 模式
                        model_name=model_name,  # 模型名称
                        model_value=model_value,  # 模型的完整配置 {"mode": "xxx", "key": "xxx"}
                        target_count=model_target,  # 目标数量
                        stage="phase1_weighted",  # 阶段标识（加权分配）
                        batch_size=batch_size,  # 批量大小
                    ))
            else:  # 没有正数权重，按 batch_size 分组随机选择模型
                # 优先使用当前模式配置的 -1 模型
                random_models = [m for m, v in model_cfg.items() if isinstance(v, int) and v < 0]

                # 如果当前模式没有 -1 模型，才用全局可用模型作为兜底
                if not random_models:
                    random_models = list(third_ai_config.keys())
                    if not random_models:  # 没有任何可用模型
                        continue  # 跳过该模式

                remaining = target
                while remaining > 0:
                    group_size = min(batch_size, remaining)  # 本组数量
                    chosen_model = random.choice(random_models)  # 从正确的模型列表中随机选
                    if chosen_model not in third_ai_config:  # 如果该模型不在配置中
                        raise ValueError(f"模式 '{mode}' 中配置的模型 '{chosen_model}' 不在第三方 AI 配置中，请检查配置")
                    model_value = third_ai_config[chosen_model]  # 获取模型的完整配置
                    tasks.append(Task(  # 创建任务对象并添加到列表
                        tool=tool,  # 工具配置
                        mode=mode,  # 模式
                        model_name=chosen_model,  # 模型名称
                        model_value=model_value,  # 模型的完整配置 {"mode": "xxx", "key": "xxx"}
                        target_count=group_size,  # 本组目标数量
                        stage="phase1_random",  # 阶段标识（随机分配）
                        batch_size=batch_size,  # 批量大小
                    ))
                    remaining -= group_size
    return tasks  # 返回任务列表


def build_fallback_positive_tasks(  # 定义构建正数模型兜底任务的函数
    tools: list,  # 全部工具列表参数
    mode_config: dict,  # 模式配置参数
    third_ai_config: dict,  # 第三方 AI 配置参数
    queries_per_tool: int,  # 每个工具的生成目标参数
    mode_targets: dict,  # 模式目标字典参数（本函数未使用，保留参数兼容性）
    state_manager,  # StateManager 实例参数
    default_batch_size: int = 5,  # 默认 batch_size 参数
    global_tools: list = None,  # 全局工具列表参数
) -> List[Task]:  # 返回任务列表类型
    """构建正数模型兜底任务（-1 模式 + 正数权重模型）。

    分配逻辑：
    1. 每个工具算剩余数 = 目标 - 已生成
    2. 按 batch_size 分组，每组随机选一个 -1 模式（有正数权重模型的）
    3. 合并相同 (工具, 模式) 的数量
    4. 每个合并后的 (工具, 模式, 总数量) 用正数模型按权重精确分配

    Args:
        tools: 工具列表
        mode_config: 模式配置
        third_ai_config: 第三方 AI 配置
        queries_per_tool: 每个工具的生成目标
        mode_targets: 模式目标字典（本函数未使用，保留参数兼容性）
        state_manager: StateManager 实例
        default_batch_size: 默认 batch_size，当 mode_config 未设置时使用
        global_tools: 全局工具列表

    Returns:
        任务列表
    """
    tasks = []  # 初始化任务列表

    for tool in tools:  # 遍历每个工具
        tool_name = tool["name"]  # 提取工具名称
        remaining = state_manager.get_remaining(tool_name)  # 从 state_manager 获取剩余数量

        if remaining <= 0:  # 如果没有剩余
            continue  # 跳过该工具（已完成）

        # 找出 -1 模式且有正数权重模型的
        positive_weight_modes = []  # 初始化正数权重模式列表
        for mode, cfg in mode_config.items():  # 遍历每个模式配置
            count = cfg.get("count", set())  # 获取 count 配置（集合类型）
            if count is None:  # 如果 count 为 None，默认使用空集
                count = set()
            if count and -1 in count:  # 如果 count 包含 -1（随机兜底模式）
                if not check_tools_filter(cfg, tool_name, global_tools):  # 检查工具是否匹配
                    continue  # 如果不匹配，跳过
                model_cfg = cfg.get("model", {})  # 获取模型配置
                if model_cfg is None:
                    model_cfg = {}
                weights = {m: v for m, v in model_cfg.items() if isinstance(v, int) and v > 0}  # 筛选正数权重
                if weights:  # 有正数权重的模式才参与第二步
                    positive_weight_modes.append(mode)  # 添加到正数权重模式列表

        if not positive_weight_modes:  # 如果没有符合条件的模式
            continue  # 跳过该工具

        # 按 batch_size 分组，每组随机选一个模式，用该模式自己的 batch_size
        mode_accumulated = {}  # {mode: 累计数量}，合并相同模式的组
        while remaining > 0:
            chosen_mode = random.choice(positive_weight_modes)  # 本组随机选一个模式
            chosen_batch_size = mode_config[chosen_mode].get("batch_size", default_batch_size)  # 该模式的 batch_size
            chosen_batch_size = max(chosen_batch_size, 1)  # 防御非正数导致 while 死循环
            group_size = min(chosen_batch_size, remaining)  # 本组数量
            mode_accumulated[chosen_mode] = mode_accumulated.get(chosen_mode, 0) + group_size  # 累加
            remaining -= group_size

        # 每个合并后的 (工具, 模式, 总数量) 用正数模型按权重分配
        for mode, total_count in mode_accumulated.items():  # 遍历每个模式及其累计数量
            if total_count <= 0:  # 如果数量小于等于 0
                continue  # 跳过该模式

            cfg = mode_config[mode]  # 获取该模式的配置
            model_cfg = cfg.get("model", {})  # 获取模型配置
            if model_cfg is None:
                model_cfg = {}
            weights = {m: v for m, v in model_cfg.items() if isinstance(v, int) and v > 0}  # 筛选正数权重
            if not weights:  # 如果没有正数权重（理论上不会，前面已筛选）
                continue  # 跳过该模式

            model_targets_fallback = _largest_remainder_allocation(weights, total_count)  # 使用最大余数法分配
            mode_batch_size = cfg.get("batch_size", default_batch_size)  # 获取该模式的 batch_size
            mode_batch_size = max(mode_batch_size, 1)  # 防御非正数

            for model_name, model_target in model_targets_fallback.items():  # 遍历每个模型及其目标
                if model_target <= 0:  # 如果模型目标小于等于 0
                    continue  # 跳过该模型
                if model_name not in third_ai_config:
                    raise ValueError(f"模式 '{mode}' 中配置的模型 '{model_name}' 不在第三方 AI 配置中，可用: {list(third_ai_config.keys())}")
                model_value = third_ai_config[model_name]  # 获取模型的完整配置
                tasks.append(Task(  # 创建兜底任务对象
                    tool=tool,  # 工具配置
                    mode=mode,  # 模式
                    model_name=model_name,  # 模型名称
                    model_value=model_value,  # 模型的完整配置 {"mode": "xxx", "key": "xxx"}
                    target_count=model_target,  # 目标数量
                    stage="fallback_positive",  # 阶段标识（正数模型兜底）
                    batch_size=mode_batch_size,  # 批量大小
                ))

    return tasks  # 返回任务列表


def build_random_fallback_round(  # 定义构建随机兜底轮次任务的函数
    tools: list,  # 全部工具列表参数
    mode_config: dict,  # 模式配置参数
    third_ai_config: dict,  # 第三方 AI 配置参数
    mode_targets: dict,  # 模式目标字典参数（本函数未使用，保留参数兼容性）
    state_manager,  # StateManager 实例参数
    default_batch_size: int = 5,  # 默认 batch_size 参数
    global_tools: list = None,  # 全局工具列表参数
    iteration: int = 0,  # 当前迭代轮次参数
) -> List[Task]:  # 返回任务列表类型
    """构建一轮随机兜底任务（-1 模式 + 随机模型）。

    分配逻辑：
    1. 每个工具算剩余数 = 目标 - 已生成
    2. 按 batch_size 分组，每组随机选一个 -1 模式（没有正数权重模型的，有正数的在第二步处理了）
    3. 合并相同 (工具, 模式) 的数量
    4. 每个合并后的 (工具, 模式, 总数量) 按条数分组，每组随机选一个模型：
       优先 -1 模型，既没有正数也没有 -1 就用全局所有模型

    外面 while 循环：跑完重新算剩余，还有剩余就继续，最多 5 轮。

    Args:
        tools: 工具列表
        mode_config: 模式配置
        third_ai_config: 第三方 AI 配置
        mode_targets: 模式目标字典（本函数未使用，保留参数兼容性）
        state_manager: StateManager 实例
        default_batch_size: 默认 batch_size，当 mode_config 未设置时使用
        global_tools: 全局工具列表
        iteration: 当前迭代轮次

    Returns:
        任务列表
    """
    tasks = []  # 初始化任务列表

    for tool in tools:  # 遍历每个工具
        tool_name = tool["name"]  # 提取工具名称
        remaining = state_manager.get_remaining(tool_name)  # 从 state_manager 获取剩余数量

        if remaining <= 0:  # 如果没有剩余
            continue  # 跳过该工具

        # 找出 -1 模式且没有正数权重模型的（有正数的在第二步处理了）
        random_weight_modes = []  # 初始化随机模式列表
        for mode, cfg in mode_config.items():  # 遍历每个模式配置
            count = cfg.get("count", set())  # 获取 count 配置（集合类型）
            if count is None:  # 如果 count 为 None，默认使用空集
                count = set()
            if count and -1 in count:  # 如果 count 包含 -1（随机兜底模式）
                if not check_tools_filter(cfg, tool_name, global_tools):  # 检查工具是否匹配
                    continue  # 如果不匹配，跳过
                model_cfg = cfg.get("model", {})  # 获取模型配置
                if model_cfg is None:
                    model_cfg = {}
                weights = {m: v for m, v in model_cfg.items() if isinstance(v, int) and v > 0}  # 筛选正数权重
                if not weights:  # 没有正数权重的模式才参与第三步
                    random_weight_modes.append(mode)  # 添加到随机模式列表

        if not random_weight_modes:  # 如果没有符合条件的模式
            continue  # 跳过该工具

        # 按 batch_size 分组，每组随机选一个模式，用该模式自己的 batch_size
        mode_accumulated = {}  # {mode: 累计数量}，合并相同模式的组
        while remaining > 0:
            chosen_mode = random.choice(random_weight_modes)  # 本组随机选一个模式
            chosen_batch_size = mode_config[chosen_mode].get("batch_size", default_batch_size)  # 该模式的 batch_size
            chosen_batch_size = max(chosen_batch_size, 1)  # 防御非正数导致 while 死循环
            group_size = min(chosen_batch_size, remaining)  # 本组数量
            mode_accumulated[chosen_mode] = mode_accumulated.get(chosen_mode, 0) + group_size  # 累加
            remaining -= group_size

        # 每个合并后的 (工具, 模式, 总数量) 按条数分组，每组随机选一个模型
        for mode, total_count in mode_accumulated.items():  # 遍历每个模式及其累计数量
            if total_count <= 0:  # 如果数量小于等于 0
                continue  # 跳过该模式

            cfg = mode_config[mode]  # 获取该模式的配置
            model_cfg = cfg.get("model", {})  # 获取模型配置
            if model_cfg is None:
                model_cfg = {}
            # 模型选择：优先 -1 模型，既没有正数也没有 -1 就用全局所有模型
            random_models = [m for m, v in model_cfg.items() if isinstance(v, int) and v < 0]  # 筛选 -1 权重模型
            if not random_models:  # 没有 -1 模型（此时也没有正数，因为筛选条件已排除）
                random_models = list(third_ai_config.keys())  # 全局兜底
                if not random_models:  # 没有任何可用模型
                    continue  # 跳过该模式

            mode_batch_size = cfg.get("batch_size", default_batch_size)  # 获取该模式的 batch_size
            mode_batch_size = max(mode_batch_size, 1)  # 防御非正数

            # 按条数分组，每组随机选一个模型
            count_remaining = total_count
            while count_remaining > 0:
                group_size = min(mode_batch_size, count_remaining)  # 本组数量
                chosen_model = random.choice(random_models)  # 本组随机选一个模型
                if chosen_model not in third_ai_config:
                    raise ValueError(f"模型 '{chosen_model}' 不在 third_ai_config 中，可用: {list(third_ai_config.keys())}")
                model_value = third_ai_config[chosen_model]  # 获取模型的完整配置

                tasks.append(Task(  # 创建兜底任务对象
                    tool=tool,  # 工具配置
                    mode=mode,  # 模式
                    model_name=chosen_model,  # 随机选择的 -1 模型名称
                    model_value=model_value,  # 模型的完整配置 {"mode": "xxx", "key": "xxx"}
                    target_count=group_size,  # 本组目标数量
                    stage=f"fallback_random_iter{iteration}",  # 阶段标识（包含迭代轮次）
                    batch_size=mode_batch_size,  # 批量大小
                ))
                count_remaining -= group_size

    return tasks  # 返回任务列表


def _allocate_mode_targets(mode_config: dict, queries_per_tool: int) -> dict:  # 定义分配模式目标的内部函数
    """
    计算每个模式的总目标（固定 + 均分）。
    {P1:{},P2:{count:{3,0,-1}},P3:{count:{3,0,-1}}}
    返回示例:  {"P1": 10, "P2": 15,"P3": 5}
    """
    total_fixed = 0  # 初始化固定总量
    for mode, cfg in mode_config.items():  # 遍历每个模式配置
        count = cfg.get("count", set())  # 获取 count 配置（集合类型）
        if count is None:  # 如果 count 为 None，默认使用空集（参与均分）
            count = set()
        if count:  # 如果 count 非空
            for v in count:  # 遍历集合中的每个值
                if isinstance(v, int) and v > 0:  # 如果是正整数（固定数量）
                    total_fixed += v  # 累加到固定总量

    if total_fixed > queries_per_tool:  # 如果固定总量超过每工具目标
        raise ValueError(f"模式配置的固定数量总和 ({total_fixed}) 超过了每工具目标 ({queries_per_tool})。请调整 mode_config 中的 count 配置，确保固定数量之和 <= {queries_per_tool}")  # 抛出异常

    remaining_after_fixed = queries_per_tool - total_fixed  # 计算固定阶段后的剩余数量

    equal_modes = []  # 初始化均分模式列表
    for mode, cfg in mode_config.items():  # 遍历每个模式配置
        count = cfg.get("count", set())  # 获取 count 配置
        if count is None:  # 如果 count 为 None，默认使用空集（参与均分）
            count = set()
        if len(count) == 0 or 0 in count:  # 如果 count 为空集或包含 0
            equal_modes.append(mode)  # 添加到均分模式列表

    num_equal_modes = len(equal_modes)  # 计算均分模式数量
    if num_equal_modes > 0 and remaining_after_fixed > 0:  # 如果有均分模式且剩余数量大于 0
        per_mode = remaining_after_fixed // num_equal_modes  # 计算每个模式的平均数量
        remainder = remaining_after_fixed % num_equal_modes  # 计算余数
        extra_indices = set(random.sample(range(num_equal_modes), remainder)) if remainder > 0 else set()  # 随机选择额外的索引（处理余数）
    else:  # 如果没有均分模式或剩余数量为 0
        per_mode = 0  # 每个模式数量为 0
        remainder = 0  # 余数为 0
        extra_indices = set()  # 额外索引为空集

    mode_targets = {}  # 初始化模式目标字典
    for i, mode in enumerate(equal_modes):  # 遍历每个均分模式
        mode_targets[mode] = per_mode + (1 if i in extra_indices else 0)  # 分配平均数量 + 额外数量

    for mode, cfg in mode_config.items():  # 遍历每个模式配置
        count = cfg.get("count", set())  # 获取 count 配置
        if count is None:  # 如果 count 为 None，默认使用空集
            count = set()
        if count:  # 如果 count 非空
            fixed_part = sum(v for v in count if isinstance(v, int) and v > 0)  # 计算固定部分总和
            if fixed_part > 0:  # 如果固定部分大于 0
                mode_targets[mode] = mode_targets.get(mode, 0) + fixed_part  # 添加固定部分到模式目标

    logger.info(f"[分配] 模式间目标分配 | 结果={mode_targets}")  # 记录分配结果日志
    return mode_targets  # 返回模式目标字典


def _largest_remainder_allocation(weights: dict, target: int) -> dict:  # 定义最大余数法分配的函数
    """使用最大余数法进行权重分配。

    Args:
        weights: {模型名: 权重值}
        target: 总目标数量

    Returns:
        {模型名: 分配数量}
    """
    total_weight = sum(weights.values())  # 计算总权重
    raw_allocations = {m: (target * w) / total_weight for m, w in weights.items()}  # 计算原始分配值（按权重比例）

    model_targets = {m: int(raw) for m, raw in raw_allocations.items()}  # 取整得到基础分配量

    remainders = {m: raw - int(raw) for m, raw in raw_allocations.items()}  # 计算每个模型的小数部分（余数）

    allocated_sum = sum(model_targets.values())  # 计算已分配的总和
    remaining_slots = target - allocated_sum  # 计算剩余需要分配的槽位

    if remaining_slots > 0:  # 如果还有剩余槽位
        sorted_by_remainder = sorted(remainders.keys(), key=lambda x: remainders[x], reverse=True)  # 按余数从大到小排序
        for i in range(min(remaining_slots, len(sorted_by_remainder))):  # 遍历剩余槽位数量
            model_targets[sorted_by_remainder[i]] += 1  # 给余数最大的模型加 1

    return model_targets  # 返回模型目标字典

