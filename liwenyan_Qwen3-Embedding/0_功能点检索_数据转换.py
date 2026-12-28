"""
将「4功能点描述.jsonl」+「出游噪声合并事件.jsonl」转换为 z_eval_auto 流水线所需的 Excel。

输出:
A) Query Excel (batch) —— 4 个功能点（两个 KB 共用）
   列: user | tools
   - user  = 功能点名 + 描述（查询文本）
   - tools = [] （无标注，空列表占位）

B) KB Excel × 2（100 条用户事件，两种 tool_description 形态）
   1. 100条用户事件_KB_json.xlsx   : tool_description = 整条事件原始 JSON 字符串
   2. 100条用户事件_KB_拼接.xlsx   : tool_description = 非空/非 unknown 字段拼成的中文一句话
   两者 tool_en_name = contextId，parameters 留空
"""

import json
import os
import pandas as pd

DATA_DIR = "/opt/nas/s/cloud-llm/lwy/0_AgenticOS/data/261120"
FEATURE_JSONL = os.path.join(DATA_DIR, "4功能点描述.jsonl")
EVENT_JSONL = os.path.join(DATA_DIR, "出游噪声合并事件.jsonl")

QUERY_EXCEL = os.path.join(DATA_DIR, "4功能点_query.xlsx")
KB_JSON_EXCEL = os.path.join(DATA_DIR, "100条用户事件_KB_json.xlsx")
KB_SENT_EXCEL = os.path.join(DATA_DIR, "100条用户事件_KB_拼接.xlsx")

_UNKNOWN = {"", "unknown", "none", "nan", "None", "null"}


def _meaningful(v) -> bool:
    """是否为有效信息（非空、非 unknown、非空容器）。"""
    if v is None:
        return False
    if isinstance(v, str):
        return v.strip() not in _UNKNOWN
    if isinstance(v, (list, dict)):
        return len(v) > 0
    return True


def _add(parts: list, label: str, val):
    """val 有效才追加 `label：val`。"""
    if isinstance(val, list):
        items = []
        for x in val:
            if isinstance(x, dict):
                items.append(x.get("name") or x.get("role") or x.get("type") or "")
            else:
                items.append(str(x))
        val = "/".join(str(i).strip() for i in items if str(i).strip() and str(i).strip() not in _UNKNOWN)
    elif isinstance(val, dict):
        val = json.dumps(val, ensure_ascii=False)
    if not _meaningful(val):
        return
    parts.append(f"{label}：{val}")


def build_event_text(rec: dict) -> str:
    """把一条事件所有非空、非 unknown 字段拼成一句中文。"""
    what = rec.get("what") or {}
    where = rec.get("where") or {}
    when = rec.get("when") or {}
    why = rec.get("why") or {}
    how = rec.get("how") or {}
    howmuch = rec.get("howMuch") or {}
    state = rec.get("state") or {}
    who = rec.get("who") or {}

    parts = []
    _add(parts, "事件", rec.get("contextdescription"))

    roles = who.get("roles") or []
    role_names = [r.get("role") for r in roles if isinstance(r, dict) and r.get("role")]
    _add(parts, "参与者", role_names)

    _add(parts, "内容", what.get("content"))
    _add(parts, "目标", what.get("goal"))
    _add(parts, "类别", what.get("category"))

    _add(parts, "地点", where.get("place"))
    _add(parts, "地点类型", where.get("placeType"))

    _add(parts, "开始时间", when.get("start"))
    _add(parts, "结束时间", when.get("end"))

    _add(parts, "原因", why.get("reason"))

    _add(parts, "方法", how.get("method"))
    _add(parts, "渠道", how.get("channel"))

    amount = howmuch.get("amount")
    currency = howmuch.get("currency")
    if _meaningful(amount):
        if _meaningful(currency):
            _add(parts, "金额", f"{amount} {currency}")
        else:
            _add(parts, "金额", amount)

    _add(parts, "阶段", state.get("phase"))
    milestones = state.get("milestones") or []
    mile_names = [m.get("name") for m in milestones if isinstance(m, dict) and m.get("name")]
    _add(parts, "里程碑", mile_names)

    _add(parts, "数据来源", rec.get("数据来源"))

    return "；".join(parts)


def main():
    # ===== 读取 100 条事件 =====
    events = []
    with open(EVENT_JSONL, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            events.append(json.loads(line))

    # ===== B1) KB: tool_description = 原始 JSON =====
    rows_json = [{
        "tool_en_name": rec.get("contextId", ""),
        "tool_description": json.dumps(rec, ensure_ascii=False),
        "parameters": "",
    } for rec in events]
    pd.DataFrame(rows_json).to_excel(KB_JSON_EXCEL, sheet_name="Sheet1", index=False)
    print(f"[KB-json]  写入 {len(rows_json)} 条 -> {KB_JSON_EXCEL}")

    # ===== B2) KB: tool_description = 中文一句话 =====
    rows_sent = [{
        "tool_en_name": rec.get("contextId", ""),
        "tool_description": build_event_text(rec),
        "parameters": "",
    } for rec in events]
    pd.DataFrame(rows_sent).to_excel(KB_SENT_EXCEL, sheet_name="Sheet1", index=False)
    print(f"[KB-拼接]  写入 {len(rows_sent)} 条 -> {KB_SENT_EXCEL}")

    # ===== A) Query Excel: 4 个功能点 =====
    queries = []
    with open(FEATURE_JSONL, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            for name, desc in json.loads(line).items():
                queries.append({"user": f"{name}：{desc}", "tools": "[]"})
    pd.DataFrame(queries).to_excel(QUERY_EXCEL, sheet_name="Sheet1", index=False)
    print(f"[Query]    写入 {len(queries)} 条 -> {QUERY_EXCEL}")


if __name__ == "__main__":
    main()
