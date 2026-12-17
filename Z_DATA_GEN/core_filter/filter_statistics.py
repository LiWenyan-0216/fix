"""过滤统计模块 - 生成过滤报告并保存到单个 Excel 文件。

输出单个 Excel，包含：
  - 每个模式一个结果 sheet（如 "P7过滤结果"、"P8过滤结果"）
    single_tool 模式列：user, tools, tool_apis, tool_name_match,
        tool_description_match, parameter_match, example_query_match, result, reason
    multi_tools 模式列：user, tools, tool_apis, result, reason
  - 总览 sheet
  - 模式模型明细 sheet
  - 不通过详情 sheet
  - 异常详情 sheet
"""
import json
import logging
import os

logger = logging.getLogger(__name__)

# single_tool 模式的结果列（含 match 维度）
_RESULT_COLUMNS_SINGLE = [
    "mode", "model",
    "user", "tools", "tool_apis",
    "tool_name_match", "tool_description_match",
    "parameter_match", "example_query_match",
    "result", "reason",
]

# multi_tools 模式的结果列（不含 match 维度）
_RESULT_COLUMNS_MULTI = [
    "mode", "model",
    "user", "tools", "tool_apis",
    "result", "reason",
]


def print_filter_statistics(state_manager, filter_writer, output_path: str):
    """打印过滤统计报告并保存单个 Excel。

    Args:
        state_manager: FilterStateManager 实例
        filter_writer: FilterWriter 实例（提供已收集的记录）
        output_path: 输出 Excel 路径
    """
    stats = state_manager.get_statistics()
    records = filter_writer.get_records()

    total = stats["total"]
    passed = sum(stats["pass"].values())
    failed = sum(stats["fail"].values())
    errors = sum(stats["error"].values())
    successful_attempts = sum(stats["successful_attempts"].values())
    failed_attempts = sum(stats["failed_attempts"].values())

    # 控制台输出
    print(f"\n{'=' * 70}")
    print("过滤统计报告")
    print(f"{'=' * 70}")
    print(f"  总数: {total}")
    print(f"  通过: {passed}")
    print(f"  不通过: {failed}")
    print(f"  异常: {errors}")
    if total > 0:
        print(f"  通过率: {passed / total * 100:.1f}%")
    print(f"  成功调用LLM: {successful_attempts}")
    print(f"  失败调用LLM: {failed_attempts}")
    print(f"{'=' * 70}")

    # 按 (mode, model) 维度明细
    print(f"\n按模式+模型明细:")
    all_keys = set()
    all_keys.update(stats["pass"].keys())
    all_keys.update(stats["fail"].keys())
    all_keys.update(stats["error"].keys())
    for mode, model in sorted(all_keys):
        p = stats["pass"].get((mode, model), 0)
        f = stats["fail"].get((mode, model), 0)
        e = stats["error"].get((mode, model), 0)
        sub_total = p + f + e
        rate = f"{p / sub_total * 100:.1f}%" if sub_total > 0 else "N/A"
        print(f"  {mode} | {model} | 通过={p} | 不通过={f} | 异常={e} | 通过率={rate}")
    print(f"{'=' * 70}")

    # 保存单个 Excel 文件
    _save_filter_excel(stats, records, output_path)


def _save_filter_excel(stats: dict, records: list, output_path: str):
    """保存过滤结果和统计到单个 Excel（多 sheet）。"""
    try:
        import openpyxl
    except ImportError:
        logger.warning("openpyxl 未安装，跳过 Excel 统计文件生成")
        return

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    wb = openpyxl.Workbook()

    # 收集所有出现过的 mode（按字母序）
    all_modes = sorted(set(r.get("filter_mode", "") for r in records if r.get("filter_mode")))

    # ===================================================================
    # 每个模式一个结果 sheet，列根据 stage 不同
    # ===================================================================
    first_sheet = True
    for mode in all_modes:
        mode_records = [r for r in records if r.get("filter_mode") == mode]
        # 判断该模式的 stage：single_tool 含 match 列，multi_tools 不含
        is_single = any("single_tool" in (r.get("filter_stage", "")) for r in mode_records)
        columns = _RESULT_COLUMNS_SINGLE if is_single else _RESULT_COLUMNS_MULTI

        if first_sheet:
            ws = wb.active
            ws.title = f"{mode}过滤结果"
            first_sheet = False
        else:
            ws = wb.create_sheet(f"{mode}过滤结果")

        ws.append(columns)
        for r in mode_records:
            ws.append(_build_result_row(r, columns))

        logger.info(f"Sheet '{mode}过滤结果' 写入 {len(mode_records)} 条 | stage={'single_tool' if is_single else 'multi_tools'}")

    # 如果没有任何记录，至少留一个空 sheet
    if first_sheet:
        ws = wb.active
        ws.title = "过滤结果"
        ws.append(_RESULT_COLUMNS_SINGLE)

    # ===================================================================
    # 总览 sheet
    # ===================================================================
    ws_overview = wb.create_sheet("总览")
    ws_overview.append(["指标", "值"])
    ws_overview.append(["总数", stats["total"]])
    ws_overview.append(["通过", sum(stats["pass"].values())])
    ws_overview.append(["不通过", sum(stats["fail"].values())])
    ws_overview.append(["异常", sum(stats["error"].values())])
    ws_overview.append(["成功调用LLM", sum(stats["successful_attempts"].values())])
    ws_overview.append(["失败调用LLM", sum(stats["failed_attempts"].values())])

    # ===================================================================
    # 模式+模型明细 sheet
    # ===================================================================
    ws_detail = wb.create_sheet("模式模型明细")
    ws_detail.append(["模式", "模型", "通过", "不通过", "异常", "通过率"])
    all_keys = set()
    all_keys.update(stats["pass"].keys())
    all_keys.update(stats["fail"].keys())
    all_keys.update(stats["error"].keys())
    for mode, model in sorted(all_keys):
        p = stats["pass"].get((mode, model), 0)
        f = stats["fail"].get((mode, model), 0)
        e = stats["error"].get((mode, model), 0)
        sub_total = p + f + e
        rate = f"{p / sub_total * 100:.1f}%" if sub_total > 0 else "N/A"
        ws_detail.append([mode, model, p, f, e, rate])

    # ===================================================================
    # 不通过详情 sheet
    # ===================================================================
    ws_fail = wb.create_sheet("不通过详情")
    ws_fail.append(["模式", "模型", "query", "tool_names", "reason"])
    for item in stats["fail_records"]:
        r = item["record"]
        tool_names = r.get("tool_names", [])
        ws_fail.append([item["mode"], item["model_name"], r.get("query", ""),
                        json.dumps(tool_names, ensure_ascii=False) if tool_names else "", item["reason"]])

    # ===================================================================
    # 异常详情 sheet
    # ===================================================================
    ws_error = wb.create_sheet("异常详情")
    ws_error.append(["模式", "模型", "query", "tool_names", "error"])
    for item in stats["error_records"]:
        r = item["record"]
        tool_names = r.get("tool_names", [])
        ws_error.append([item["mode"], item["model_name"], r.get("query", ""),
                         json.dumps(tool_names, ensure_ascii=False) if tool_names else "", item["error"]])

    wb.save(output_path)
    logger.info(f"过滤结果已保存到: {output_path}")
    print(f"\n过滤结果已保存到: {output_path}")


def _build_result_row(record: dict, columns: list) -> list:
    """从记录构建结果行（按指定列顺序）。"""
    row = []
    for col in columns:
        if col == "mode":
            val = record.get("filter_mode", "")
        elif col == "model":
            val = record.get("filter_model", "")
        elif col == "user":
            val = record.get("query", "")
        elif col == "tools":
            tool_names = record.get("tool_names", [])
            val = json.dumps(tool_names, ensure_ascii=False) if tool_names else ""
        elif col == "tool_apis":
            val = record.get("tool_apis", "")
        elif col == "result":
            val = record.get("filter_result", "")
        elif col == "reason":
            val = record.get("filter_reason", "")
        else:
            # tool_name_match, tool_description_match, parameter_match, example_query_match
            val = record.get(col, 0)
        if isinstance(val, (list, dict)):
            val = json.dumps(val, ensure_ascii=False)
        row.append(val)
    return row
