"""槽位处理模块。"""
import json
import re


def extract_slots(template: str) -> list:
    """从 prompt 模板中提取所有 $${XXX}$$ 格式的槽位名（去重、保序）。"""
    return list(dict.fromkeys(re.findall(r'\$\$\{(\w+)\}\$\$', template)))


def build_slot_values(tool: dict, batch_size: int, history_queries: list, original_query: str = None) -> dict:
    """构建槽位值字典。

    Args:
        tool: 工具定义字典
        batch_size: 每轮生成/改写的数量
        history_queries: 历史 query 列表（改写阶段可为 None）
        original_query: 原始 query（仅改写阶段使用）
    """
    slot_values = {
        "batch_size": batch_size,
        "tool_name": tool["name"],
        "tool_description": tool["description"],
        "parameters": json.dumps(tool["parameters"], ensure_ascii=False),
        "required": json.dumps(tool["required"], ensure_ascii=False),
        "examples": json.dumps(tool["examples"], ensure_ascii=False),
        "other_ctrl": tool.get("other_ctrl", ""),
        "history_queries": history_queries if history_queries is not None else [],
    }
    if original_query is not None:
        slot_values["original_query"] = original_query
    return slot_values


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
