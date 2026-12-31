"""
获得候选工具脚本：为 Excel 的指定 sheet 生成 need_retrieval_tools 列。
"""
import json
import ast
import random
import pandas as pd
from util import *


def load_tool_names(tools_file):
    """作用：加载工具定义 JSON，返回全部 entityId（function.name）列表，并校验无重复。"""
    with open(tools_file, "r", encoding="utf-8") as f:
        tools = json.load(f)
    names = [t["function"]["name"] for t in tools]
    if len(names) != len(set(names)):
        dupes = [n for n in names if names.count(n) > 1]
        raise ValueError(f"工具定义中存在重复工具: {set(dupes)}")
    return names


def _parse_label(raw, sheet_name, idx):
    """作用：把 label 列的值解析为 list，非法则报错。"""
    if raw is None:
        raise ValueError(f"[{sheet_name}] 第 {idx} 行 label 为空")
    if isinstance(raw, float) and pd.isna(raw):
        raise ValueError(f"[{sheet_name}] 第 {idx} 行 label 为空")
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            raise ValueError(f"[{sheet_name}] 第 {idx} 行 label 为空")
        try:
            parsed = ast.literal_eval(s)
        except Exception as e:
            raise ValueError(f"[{sheet_name}] 第 {idx} 行 label 无法解析为列表: {raw!r}, 错误: {e}")
    else:
        parsed = raw
    if not isinstance(parsed, list):
        raise ValueError(f"[{sheet_name}] 第 {idx} 行 label 不是列表: {raw!r}")
    return parsed


def add_need_retrieval_tools(
    excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/获得候选工具/实体不存在-模糊Query.xlsx",
    tools_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json",
    output_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/获得候选工具/实体不存在-模糊Query_with_retrieval.xlsx",
    sheet_names=None,
    label_col="labels",
    retrieval_tools_size=20,
    seed=42,
):
    """
    作用：为指定 sheet 生成 need_retrieval_tools 列并输出新 Excel。

    规则：
    - 若 sheet 存在 label_col 列，则 need_retrieval_tools = label（去重）+ 从全量工具中随机抽取的负例，
      补齐到 retrieval_tools_size 个后随机打乱；
    - 若 sheet 不存在 label_col 列，则直接从全量工具中随机抽取 retrieval_tools_size 个；
    - label 必须是列表格式字符串，否则报错；
    - 目标 sheet 若已存在 need_retrieval_tools 列则报错，避免覆盖。

    参数：
        excel_path: 输入 Excel 文件路径
        tools_file: 工具定义 JSON 文件路径
        output_path: 输出 Excel 文件路径（保留所有 sheet，仅目标 sheet 新增列）
        sheet_names: 要处理的 sheet 名列表，默认 ["功能不存在", "设备不存在"]
        label_col: label 列名（可设置），默认 "labels"
        retrieval_tools_size: 候选工具总数，默认 20
        seed: 随机种子，默认 42
    """
    random.seed(seed)

    # 全量工具 entityId
    all_tool_names = load_tool_names(tools_file)

    # 校验全量工具数不少于候选池大小，避免静默生成不足数量的候选
    if len(all_tool_names) < retrieval_tools_size:
        raise ValueError(
            f"全量工具数 {len(all_tool_names)} 小于 "
            f"retrieval_tools_size={retrieval_tools_size}"
        )

    # 目标 sheet 列表
    xl = pd.ExcelFile(excel_path)
    all_sheets = xl.sheet_names
    if sheet_names is None:
        sheet_names = ["功能不存在", "设备不存在"]

    # 逐 sheet 处理
    sheet_dfs = {}
    for sn in all_sheets:
        df = pd.read_excel(excel_path, sheet_name=sn)
        df = strip_df_strings(df)

        if sn not in sheet_names:
            sheet_dfs[sn] = df
            continue

        # 目标 sheet：检查是否已有 need_retrieval_tools 列
        if "need_retrieval_tools" in df.columns:
            raise ValueError(f"[{sn}] 已存在 need_retrieval_tools 列，避免覆盖")

        has_label = label_col in df.columns
        nrt_list = []
        for idx, row in df.iterrows():
            if has_label:
                labels = _parse_label(row[label_col], sn, idx)
                labels = list(dict.fromkeys(labels))

                # 校验 labels 均为工具定义内的工具
                invalid_labels = [label for label in labels if label not in all_tool_names]
                if invalid_labels:
                    raise ValueError(
                        f"[{sn}] 第 {idx} 行 labels 存在未定义工具: {invalid_labels}"
                    )

                # 校验去重后不超过候选池大小
                if len(labels) > retrieval_tools_size:
                    raise ValueError(
                        f"[{sn}] 第 {idx} 行 labels 去重后有 {len(labels)} 个工具，"
                        f"超过 retrieval_tools_size={retrieval_tools_size}"
                    )

                labels_set = set(labels)
                remain = [n for n in all_tool_names if n not in labels_set]
                need_count = max(0, retrieval_tools_size - len(labels))
                selected = labels.copy()
                if need_count > 0 and remain:
                    selected.extend(random.sample(remain, min(need_count, len(remain))))
            else:
                selected = random.sample(all_tool_names, min(retrieval_tools_size, len(all_tool_names)))
            random.shuffle(selected)
            nrt_list.append(json.dumps(selected, ensure_ascii=False))

        df["need_retrieval_tools"] = nrt_list
        sheet_dfs[sn] = df

    # 写回所有 sheet
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sn, df in sheet_dfs.items():
            df.to_excel(writer, sheet_name=sn, index=False)

    print(f"完成：已为 {sheet_names} 生成 need_retrieval_tools 列")
    print(f"  全量工具数: {len(all_tool_names)}")
    print(f"  retrieval_tools_size: {retrieval_tools_size}")
    print(f"  输出文件: {output_path}")


if __name__ == "__main__":
    add_need_retrieval_tools(
        excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/获得候选工具/实体不存在-模糊Query.xlsx",
        tools_file=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json",
        output_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/获得候选工具/实体不存在-模糊Query_with_retrieval.xlsx",
        sheet_names= ["功能不存在", "设备不存在"],
        label_col=None,
        retrieval_tools_size=20,
        seed=42,
    )
