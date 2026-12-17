from dataclasses import dataclass


@dataclass(slots=True)
class Task:
    """单个生成任务的数据结构。"""
    tool: dict  # 工具定义
    mode: str  # 生成模式（P1~P6）
    model_name: str  # 模型名称
    model_value: dict  # 模型的完整配置 {"mode": "xxx", "key": "xxx"}
    target_count: int  # 目标任务数
    stage: str  # 阶段名称（phase1_weighted/phase1_random/fallback_positive/fallback_random_iter{N}）
    batch_size: int = 5  # 每批生成数量


@dataclass(slots=True)
class RewriteTask:
    """单个改写任务的数据结构。"""
    tool: dict  # 工具定义
    mode: str  # 改写模式（P5/P6等）
    model_name: str  # 模型名称
    model_value: dict  # 模型的完整配置 {"mode": "xxx", "key": "xxx"}
    record: dict  # 原始 query 记录
    stage: str = "rewrite"  # 阶段标识
    batch_size: int = 3  # 每条原始 query 改写出的总条数（循环终止目标）
    per_round_size: int = 3  # 每轮 LLM 请求生成的条数（填入 $$BATCH_SIZE$$ 槽位）


@dataclass(slots=True)
class FilterTask:
    """单个过滤任务的数据结构。"""
    record: dict              # 原始记录（含 query, tool_names 等）
    mode: str                 # 过滤模式（P7=单工具质检, P8=多工具路由质检）
    model_name: str           # 使用的模型名
    model_value: dict         # 模型配置 {"mode": "xxx", "key": "xxx"}
    tools_list: list          # 工具列表精简格式（prompt 用，有几个就是几个）
    stage: str                # 阶段标识（如 "filter_single_tool"）
    tool_apis: str = ""       # 工具 API 的 JSON 字符串（输出用）