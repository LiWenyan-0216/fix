"""工具管理模块 - 加载工具列表和计算实际参与生成的工具。"""
import json
import os
from typing import List

# 从 util 导入辅助函数
from util import *


def load_tools_from_json(path: str) -> list[dict]:
    """从 JSON 文件加载工具列表（顶层为数组）。

    输入格式：
    [{"name":"","description":"","inputSchema":{"type":"object","properties":{...},"required":[]},"examples":[{"query":""},...]}]

    输出格式：
    [{"name":"","description":"","parameters":{...},"required":[...],"examples":["",""...]}]
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
        data = strip_strings(data)
    if not isinstance(data, list):
        raise ValueError(f"JSON 文件 {path} 的顶层必须是数组")
    tools = []
    for i, item in enumerate(data, 1):
        name = safe_str(item.get("name", ""))
        description = safe_str(item.get("description", ""))
        if not name:
            raise ValueError(f"JSON 文件 {path} 第 {i} 个工具 name 为空")
        if not description:
            raise ValueError(f"JSON 文件 {path} 第 {i} 个工具 description 为空")
        schema = item.get("inputSchema", {})
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        examples_raw = item.get("examples", [])
        if not isinstance(properties, dict):
            raise ValueError(f"JSON 文件 {path} 第 {i} 个工具 parameters 不是 dict")
        if not isinstance(required, list):
            raise ValueError(f"JSON 文件 {path} 第 {i} 个工具 required 不是 list")
        if not isinstance(examples_raw, list):
            raise ValueError(f"JSON 文件 {path} 第 {i} 个工具 examples 不是 list")
        examples = []
        for j, e in enumerate(examples_raw):
            if not isinstance(e, dict) or "query" not in e:
                raise ValueError(f"JSON 文件 {path} 第 {i} 个工具 examples[{j}] 缺少 query")
            examples.append(str(e["query"]).strip())
        other_ctrl = safe_str(item.get("other_ctrl", ""))
        tools.append({
            "name": name,
            "description": description,
            "parameters": properties,
            "required": required,
            "examples": examples,
            "other_ctrl": other_ctrl,
        })
    return tools


def load_tools_from_jsonl(path: str) -> list[dict]:
    """从 JSONL 文件加载工具（每行一个工具对象）。

    每行格式同 JSON 中的单个对象。
    """
    tools = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                item = strip_strings(item)
            except json.JSONDecodeError as e:
                raise ValueError(f"JSONL 第 {lineno} 行解析失败: {e}")
            schema = item.get("inputSchema", {})
            properties = schema.get("properties", {})
            required = schema.get("required", [])
            examples_raw = item.get("examples", [])
            name = safe_str(item.get("name", ""))
            description = safe_str(item.get("description", ""))
            if not name:
                raise ValueError(f"JSONL 第 {lineno} 行 name 为空")
            if not description:
                raise ValueError(f"JSONL 第 {lineno} 行 description 为空")
            if not isinstance(properties, dict):
                raise ValueError(f"JSONL 第 {lineno} 行 parameters 不是 dict")
            if not isinstance(required, list):
                raise ValueError(f"JSONL 第 {lineno} 行 required 不是 list")
            if not isinstance(examples_raw, list):
                raise ValueError(f"JSONL 第 {lineno} 行 examples 不是 list")
            examples = []
            for j, e in enumerate(examples_raw):
                if not isinstance(e, dict) or "query" not in e:
                    raise ValueError(f"JSONL 第 {lineno} 行 examples[{j}] 缺少 query")
                examples.append(str(e["query"]).strip())
            other_ctrl = safe_str(item.get("other_ctrl", ""))
            tools.append({
                "name": name,
                "description": description,
                "parameters": properties,
                "required": required,
                "examples": examples,
                "other_ctrl": other_ctrl,
            })
    return tools


def load_tools_from_excel(path: str, sheet_name: str = "Sheet1") -> list[dict]:
    """从 Excel 文件加载工具。

    期望列名：name, description, parameters, required, examples, other_ctrl
    - parameters: properties 对象的 JSON 字符串 → 解析为 dict
    - required:   必填字段列表的 JSON 字符串 → 解析为 list
    - examples:   示例列表的 JSON 字符串 → 解析为 list
    - other_ctrl: 其他控制信息（可选）
    """
    import pandas as pd
    df = pd.read_excel(path, sheet_name=sheet_name)
    df = strip_df_strings(df)
    expected_cols = {"name", "description"}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Excel 缺少必要列: {missing}")
    tools = []
    for idx, row in enumerate(df.itertuples(index=False), start=2):
        name = safe_str(getattr(row, "name", ""))
        description = safe_str(getattr(row, "description", ""))
        if not name:
            raise ValueError(f"Excel 第 {idx} 行 name 为空")
        if not description:
            raise ValueError(f"Excel 第 {idx} 行 description 为空")
        # parameters: JSON 字符串 → dict
        parameters_raw = getattr(row, "parameters", None)
        if isinstance(parameters_raw, str):
            try:
                parameters = parse_json_or_ast(parameters_raw)
            except ValueError as e:
                raise ValueError(f"Excel 第 {idx} 行 parameters: {e}")
            if parameters is None:
                parameters = {}
        elif isinstance(parameters_raw, dict):
            parameters = parameters_raw
        else:
            parameters = {}
        if not isinstance(parameters, dict):
            raise ValueError(f"Excel 第 {idx} 行 parameters 必须是 dict")
        parameters = strip_strings(parameters)
        # required: JSON 字符串 → list
        required_raw = getattr(row, "required", None)
        if isinstance(required_raw, str):
            try:
                required = parse_json_or_ast(required_raw)
            except ValueError as e:
                raise ValueError(f"Excel 第 {idx} 行 required: {e}")
            if required is None:
                required = []
        elif isinstance(required_raw, list):
            required = required_raw
        else:
            required = []
        if not isinstance(required, list):
            raise ValueError(f"Excel 第 {idx} 行 required 必须是 list")
        # examples: JSON 字符串 → list
        examples_raw = getattr(row, "examples", None)
        if isinstance(examples_raw, str):
            try:
                examples_raw = parse_json_or_ast(examples_raw)
            except ValueError as e:
                raise ValueError(f"Excel 第 {idx} 行 examples: {e}")
            if examples_raw is None:
                examples_raw = []
        elif isinstance(examples_raw, list):
            pass
        else:
            examples_raw = []
        if not isinstance(examples_raw, list):
            raise ValueError(f"Excel 第 {idx} 行 examples 必须是 list")
        examples = []
        for j, e in enumerate(examples_raw):
            if not isinstance(e, dict) or "query" not in e:
                raise ValueError(f"Excel 第 {idx} 行 examples[{j}] 缺少 query")
            examples.append(str(e["query"]).strip())
        # other_ctrl: 可选字段
        other_ctrl = safe_str(getattr(row, "other_ctrl", ""))
        tools.append({
            "name": name,
            "description": description,
            "parameters": parameters,
            "required": required,
            "examples": examples,
            "other_ctrl": other_ctrl,
        })
    return tools


def load_tools(path: str, sheet_name: str = "Sheet1") -> list[dict]:
    """自动识别文件格式并加载工具定义。

    识别规则（按扩展名）：
      - .json  → JSON
      - .jsonl → JSONL
      - .xlsx / .xls → Excel

    强校验：每个工具必须有非空的 name 和 description。
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        tools = load_tools_from_json(path)
    elif ext == ".jsonl":
        tools = load_tools_from_jsonl(path)
    elif ext in (".xlsx", ".xls"):
        tools = load_tools_from_excel(path, sheet_name=sheet_name)
    else:
        raise ValueError(f"不支持的文件扩展名 '{ext}'，路径: {path}")

    for i, tool in enumerate(tools):
        if not tool.get("name"):
            raise ValueError(f"第 {i + 1} 个工具 name 为空，文件: {path}")
        if not tool.get("description"):
            raise ValueError(f"第 {i + 1} 个工具 description 为空，文件: {path}")
    return tools


def check_tools_filter(cfg: dict, tool_name: str, global_tools: list = None) -> bool:
    """检查工具是否应该参与某个模式。
    工具过滤优先级：
    1. 模式级别的 tools 配置（最高优先级）
    2. global_tools（全局白名单）
    3. 全部工具（默认）
    Args:
        cfg: 模式配置字典
        tool_name: 工具名称
        global_tools: 全局工具列表（可选）
    Returns:
        True 表示该工具应该参与此模式，False 表示跳过
    """
    tools_filter = cfg.get("tools", None)
    if tools_filter is not None and len(tools_filter) > 0:
        # 模式级别有自定义列表，优先使用
        return tool_name in tools_filter
    # 模式级别没设置或为空，检查 global_tools
    if global_tools is not None and len(global_tools) > 0:
        return tool_name in global_tools
    # 都没有设置，所有工具都参与
    return True


def compute_active_tools(
    all_tools: list,
    gen_mode_config: dict,
    global_tools: list = None,
) -> list[str]:
    all_tool_names = list(dict.fromkeys(t["name"] for t in all_tools))
    # 收集每个模式的工具配置
    mode_tools_map = {}  # {mode_name: [tool_names]}
    has_empty_mode = False  # 是否有模式没有自定义工具列表
    for mode, cfg in gen_mode_config.items():
        if cfg is None:
            cfg = {}
        tools_filter = cfg.get("tools", None)
        # 检查是否为空配置（None、空列表、空集合都视为无自定义工具）
        if tools_filter is None or (isinstance(tools_filter, (list, set)) and len(tools_filter) == 0):
            has_empty_mode = True
        else:
            # 验证工具名称有效性
            invalid_tools = [t for t in tools_filter if t not in all_tool_names]
            if invalid_tools:
                raise ValueError(f"模式 '{mode}' 中存在无效工具: {invalid_tools}，可用工具: {all_tool_names}")
            mode_tools_map[mode] = tools_filter

    # 合并所有模式的工具
    active_set = set()
    for tool_list in mode_tools_map.values():
        active_set.update(tool_list)

    # 根据是否有空模式决定工具范围
    if has_empty_mode:
        # 有模式没有自定义工具，使用 global_tools 或 all_tools
        if global_tools is not None and len(global_tools) > 0:
            # 验证 global_tools 的有效性
            invalid_tools = [t for t in global_tools if t not in all_tool_names]
            if invalid_tools:
                raise ValueError(f"global_tools 中存在无效工具: {invalid_tools}，可用工具: {all_tool_names}")
            active_set.update(global_tools)
            active_tools = sorted(active_set)
        else:
            active_tools = sorted(set(all_tool_names))
    else:
        active_tools = sorted(active_set)
    return active_tools
