"""
检查工具和候选工具脚本：检查训练集 Excel 各 sheet 中 tools 与 need_retrieval_tools 的一致性。

检查项：
1. tools（刨去 not_support）中是否有不在 need_retrieval_tools 中的工具；
2. tools（刨去 not_support）中是否有重复；
3. need_retrieval_tools 中是否有重复。
"""
import json
import ast
from collections import Counter

import pandas as pd


def _parse_list(raw):
    """作用：解析列表格式字符串（先 JSON，再 Python 字面量），失败返回 None。"""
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
            except Exception:
                return None
    return raw


def check_tools_and_candidates(
    excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/分割训练测试集/训练集V7-260825.xlsx",
    sheet_names=None,
):
    """
    作用：检查各 sheet 的 tools 与 need_retrieval_tools 一致性，打印三类问题。

    参数：
        excel_path: 输入 Excel 文件路径（需含 user/tools/need_retrieval_tools 列）
        sheet_names: 要检查的 sheet 名列表，默认 None 表示所有 sheet
    """
    xl = pd.ExcelFile(excel_path)
    all_sheets = xl.sheet_names
    if sheet_names is None:
        sheet_names = all_sheets

    total_issue_rows = 0

    for sn in sheet_names:
        if sn not in all_sheets:
            raise ValueError(f"sheet 不存在: {sn}，可用 sheet: {all_sheets}")

        df = pd.read_excel(excel_path, sheet_name=sn)

        missing_rows = []   # tools 不在 need_retrieval_tools 中
        tool_dup_rows = []  # tools 重复
        nrt_dup_rows = []   # need_retrieval_tools 重复

        for idx, row in df.iterrows():
            user = row["user"]
            tools = _parse_list(row["tools"])
            nrt = _parse_list(row["need_retrieval_tools"])

            if tools is None or not isinstance(tools, list):
                print(f"[{sn}] 第 {idx} 行 tools 解析失败: {row['tools']!r}")
                total_issue_rows += 1
                continue
            if nrt is None or not isinstance(nrt, list):
                print(f"[{sn}] 第 {idx} 行 need_retrieval_tools 解析失败: {row['need_retrieval_tools']!r}")
                total_issue_rows += 1
                continue

            # 刨去 not_support
            non_ns_tools = [t for t in tools if t != "not_support"]

            # 检查 1：tools 不在 need_retrieval_tools 中
            nrt_set = set(nrt)
            missing = [t for t in non_ns_tools if t not in nrt_set]
            if missing:
                missing_rows.append((idx, user, missing))

            # 检查 2：tools 重复
            tool_counter = Counter(non_ns_tools)
            tool_dupes = [t for t, c in tool_counter.items() if c > 1]
            if tool_dupes:
                tool_dup_rows.append((idx, user, tool_dupes))

            # 检查 3：need_retrieval_tools 重复
            nrt_counter = Counter(nrt)
            nrt_dupes = [t for t, c in nrt_counter.items() if c > 1]
            if nrt_dupes:
                nrt_dup_rows.append((idx, user, nrt_dupes))

        print(f"\n{'='*70}")
        print(f"[{sn}] 共 {len(df)} 行")
        print(f"  tools 不在 need_retrieval_tools 中: {len(missing_rows)} 行")
        for idx, user, missing in missing_rows[:30]:
            print(f"    第 {idx} 行 user={user!r} 缺失={missing}")
        print(f"  tools 重复: {len(tool_dup_rows)} 行")
        for idx, user, dups in tool_dup_rows[:30]:
            print(f"    第 {idx} 行 user={user!r} 重复={dups}")
        print(f"  need_retrieval_tools 重复: {len(nrt_dup_rows)} 行")
        for idx, user, dups in nrt_dup_rows[:30]:
            print(f"    第 {idx} 行 user={user!r} 重复={dups}")

        total_issue_rows += len(missing_rows) + len(tool_dup_rows) + len(nrt_dup_rows)

    print(f"\n{'='*70}")
    print(f"总计问题行数: {total_issue_rows}")


if __name__ == "__main__":
    check_tools_and_candidates(
        excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/mgr数据/多实体语料_converted_多操作-2类-v3.xlsx",
        sheet_names=None,
    )
    check_tools_and_candidates(
        excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/mgr数据/多实体语料_converted_多设备-4类-v2.xlsx",
        sheet_names=None,
    )

    # check_tools_and_candidates(
    #     excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/冰箱冷冻室冷藏室/冰箱冷藏冷冻_格式转换_260827_转换后.xlsx",
    #     sheet_names=None,
    # )

    # check_tools_and_candidates(
    #     excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260826/测试集V5.xlsx",
    #     sheet_names=None,
    # )

    # check_tools_and_candidates(
    #     excel_path=r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260825/训练集转jsonl/训练集V7.xlsx",
    #     sheet_names=None,
    # )
