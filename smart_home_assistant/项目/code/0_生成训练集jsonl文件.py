"""
生成训练 jsonl 文件脚本：把 Excel 的 tools / entity_str / need_retrieval_tools 拼接成训练数据 JSONL，
支持多实体、not_support（部分/全部不支持）以及 Ambiguous（模糊语义）三种情况。
"""
import json
import ast
import os
import pandas as pd
from prompt import *
from util import *

SYSTEM_PROMPT = SYSTEM_PROMPT_V4


def load_tools(tools_file):
    """作用：加载工具定义 JSON，返回 {entityId: tool_def} 字典，并校验无重复。"""
    with open(tools_file, "r", encoding="utf-8") as f:
        tools = json.load(f)
        tools = strip_strings(tools)
    names = [t["function"]["name"] for t in tools]
    if len(names) != len(set(names)):
        raise ValueError("工具定义中存在重复工具")
    return {t["function"]["name"]: t for t in tools}


def _parse_list_str(raw, row_idx, col_name):
    """作用：把列表格式字符串解析为 list（先 JSON，再 Python 字面量）。"""
    if raw is None:
        return None
    if isinstance(raw, float) and pd.isna(raw):
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        try:
            return json.loads(s)
        except Exception:
            try:
                return ast.literal_eval(s)
            except Exception as e:
                raise ValueError(f"第 {row_idx} 行 {col_name} 解析失败: {raw!r}, 错误: {e}")
    return raw


def _build_normal(tools, entity_id_to_entity):
    """作用：拼接普通 <tool_call>（含 not_support 占位和多实体 service 编排）。"""
    parts = ["<tool_call>"]
    for tool in tools:
        if tool == "not_support":
            parts.append(r"<function=not_support><parameter>{}</parameter></function>")
        else:
            if tool not in entity_id_to_entity:
                raise ValueError(f"tool {tool!r} 不在 entity_str 中")
            entity = entity_id_to_entity[tool]
            service = entity.get("service", "")
            service_data = entity.get("service_data", {})
            service_name = f"{service}_service"
            param_content = json.dumps({"service": service, "service_data": service_data}, ensure_ascii=False)
            parts.append(f"<function={tool}><parameter={service_name}>{param_content}</parameter></function>")
    parts.append("</tool_call>")
    return "\n".join(parts)


def _build_ambiguous(tools):
    """作用：拼接模糊语义 <tool_call>Ambiguous（候选实体用空参数占位）。"""
    parts = ["<tool_call>Ambiguous"]
    for tool in tools:
        if tool == "not_support":
            raise ValueError(f"模糊Query不应该有 不支持 not_support 工具")
        parts.append(f"<function={tool}><parameter>{{}}</parameter></function>")
    parts.append("</tool_call>")
    return "\n".join(parts)


def _build_record(row, idx, sn, tools_map):
    """作用：校验并构建单行训练数据。"""
    query = row["user"]
    tools = _parse_list_str(row["tools"], idx, "tools")
    entity_str = _parse_list_str(row["entity_str"], idx, "entity_str")
    nrt = _parse_list_str(row["need_retrieval_tools"], idx, "need_retrieval_tools")

    if tools is None or not isinstance(tools, list):
        raise ValueError(f"[{sn}] 第 {idx} 行 tools 不是列表: {row['tools']!r}")
    if nrt is None or not isinstance(nrt, list):
        raise ValueError(f"[{sn}] 第 {idx} 行 need_retrieval_tools 不是列表: {row['need_retrieval_tools']!r}")
    if entity_str is None:
        entity_str = []
    if not isinstance(entity_str, list):
        raise ValueError(f"[{sn}] 第 {idx} 行 entity_str 不是列表: {row['entity_str']!r}")

    non_ns_tools = [t for t in tools if t != "not_support"]

    # 校验 1：tools 除 not_support 外的工具都在 need_retrieval_tools 中
    nrt_set = set(nrt)
    for t in non_ns_tools:
        if t not in nrt_set:
            raise ValueError(f"[{sn}] 第 {idx} 行 tool {t!r} 不在 need_retrieval_tools 中")

    # 校验 2：tools 除 not_support 外的工具都在工具定义中
    for t in non_ns_tools:
        if t not in tools_map:
            raise ValueError(f"[{sn}] 第 {idx} 行 tool {t!r} 不在工具定义中")

    # 校验 3：need_retrieval_tools 不能有 not_support，且都在工具定义中
    for t in nrt:
        if t == "not_support":
            raise ValueError(f"[{sn}] 第 {idx} 行 need_retrieval_tools 含 not_support")
        if t not in tools_map:
            raise ValueError(f"[{sn}] 第 {idx} 行 need_retrieval_tools 含未定义工具 {t!r}")

    # 校验 4：entity_str 不能有 not_support，且 entityId 都在工具定义中
    entity_id_to_entity = {}
    for e in entity_str:
        eid = e.get("entityId")
        if eid == "not_support":
            raise ValueError(f"[{sn}] 第 {idx} 行 entity_str 含 not_support")
        if eid not in tools_map:
            raise ValueError(f"[{sn}] 第 {idx} 行 entity_str 含未定义实体 {eid!r}")
        entity_id_to_entity[eid] = e

    # 校验 5：只有 not_support 时，entity_str 应为空列表
    if not non_ns_tools and entity_str:
        raise ValueError(f"[{sn}] 第 {idx} 行 tools 只有 not_support 但 entity_str 非空")

    # 拼接 assistant 内容
    if not entity_str and non_ns_tools:
        assistant = _build_ambiguous(tools)
    else:
        assistant = _build_normal(tools, entity_id_to_entity)

    # 构建 need_retrieval_tools 的工具定义列表
    row_tools_list = [tools_map[name] for name in nrt]
    row_tools_json_str = json.dumps(row_tools_list, ensure_ascii=False)

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query},
            {"role": "assistant", "content": assistant},
        ],
        "tools": row_tools_json_str,
    }


def convert_to_train_jsonl(
    excel_path,
    tools_file,
    output_jsonl,
    sheet_names=None,
):
    """
    作用：把 Excel 的 tools/entity_str/need_retrieval_tools 拼接成训练数据 JSONL。

    参数：
        excel_path: 输入 Excel 文件路径（需含 user/tools/entity_str/need_retrieval_tools 列）
        tools_file: 工具定义 JSON 文件路径
        output_jsonl: 输出 JSONL 文件路径
        sheet_names: 要处理的 sheet 名列表，默认 None 表示处理所有 sheet
    """
    tools_map = load_tools(tools_file)
    xl = pd.ExcelFile(excel_path)
    all_sheets = xl.sheet_names
    if sheet_names is None:
        sheet_names = all_sheets
    records = []
    for sn in sheet_names:
        if sn not in all_sheets:
            raise ValueError(f"sheet 不存在: {sn}，可用 sheet: {all_sheets}")
        df = pd.read_excel(excel_path, sheet_name=sn)
        df = strip_df_strings(df)
        for idx, row in df.iterrows():
            records.append(_build_record(row, idx, sn, tools_map))
        print(f"[{sn}] 已处理 {len(df)} 行")

    os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)
    with open(output_jsonl, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"完成：共 {len(records)} 条 -> {output_jsonl}")
    return output_jsonl


if __name__ == "__main__":
    convert_to_train_jsonl(
        excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/训练集合并/训练集V8_merged_260827.xlsx",
        tools_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json",
        output_jsonl=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/训练集合并/smart_home_train_dataset_260827_V8_P4.jsonl",
        sheet_names=None,
    )

    # convert_to_train_jsonl(
    #     excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/训练集转jsonl/训练集V7_merged_260825.xlsx",
    #     tools_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json",
    #     output_jsonl=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/训练集转jsonl/smart_home_train_dataset_260825_V7_P5.jsonl",
    #     sheet_names=None,
    # )


    # convert_to_train_jsonl(
    #     excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/训练集转jsonl/训练集V7_merged_260825.xlsx",
    #     tools_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json",
    #     output_jsonl=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/训练集转jsonl/smart_home_train_dataset_260825_V7_P4.jsonl",
    #     sheet_names=None,
    # )
