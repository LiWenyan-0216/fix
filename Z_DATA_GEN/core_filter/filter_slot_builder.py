"""过滤系统槽位处理模块。

职责：
  - extract_slots: 从 prompt 模板提取 $${XXX}$$ 槽位
  - replace_slots: 替换槽位
  - build_filter_slot_values: 构建过滤 prompt 的槽位值字典
      QUERY = 用户 query
      TOOLS_LIST = 工具列表拼成的大字符串（每个工具一行）
"""
import json
import re


def extract_slots(template: str) -> list:
    """从 prompt 模板中提取所有 $${XXX}$$ 格式的槽位名（去重、保序）。"""
    return list(dict.fromkeys(re.findall(r'\$\$\{(\w+)\}\$\$', template)))


def replace_slots(prompt_template: str, slot_values: dict) -> str:
    """替换 prompt 模板中的槽位，找不到则抛错。"""
    slots = extract_slots(prompt_template)
    missing_slots = [s for s in slots if s.lower() not in slot_values]
    if missing_slots:
        raise ValueError(
            f"槽位 {missing_slots} 在 slot_values 中找不到，"
            f"可用槽位: {list(slot_values.keys())}"
        )
    prompt = prompt_template
    for slot in slots:
        value = slot_values[slot.lower()]
        prompt = prompt.replace(f"$${{{slot}}}$$", str(value))
    return prompt


def build_filter_slot_values(query: str, tools_list: list) -> dict:
    """构建过滤 prompt 的槽位值字典。

    Args:
        query: 待检查的用户 query
        tools_list: 工具精简格式列表 [{"name","description","parameters","required","examples"}, ...]

    Returns:
        {"query": query, "tools_list": 拼接后的大字符串}
    """
    return {
        "query": query,
        "tools_list": _format_tools_list(tools_list),
    }


def _format_tools_list(tools_list: list) -> str:
    """把工具列表拼成大字符串，每个工具一行。

    格式：
    工具名称：xxx 工具描述：xxx 工具参数：xxx 必填参数：xxx 示例Query：xxx
    工具名称：yyy 工具描述：yyy 工具参数：yyy 必填参数：yyy 示例Query：yyy
    """
    lines = []
    for tool in tools_list:
        name = tool.get("name", "")
        description = tool.get("description", "")
        parameters = json.dumps(tool.get("parameters", {}), ensure_ascii=False)
        required = json.dumps(tool.get("required", []), ensure_ascii=False)
        examples = json.dumps(tool.get("examples", []), ensure_ascii=False)
        lines.append(
            f"工具名称：{name} 工具描述：{description} 工具参数：{parameters} 必填参数：{required} 示例Query：{examples}"
        )
    return "\n".join(lines)
