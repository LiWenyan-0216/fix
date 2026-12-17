"""统计模块 - 生成最终统计报告（Excel 版本）。

核心原则：
- 所有生成数据从 JSONL 文件统计（失败/重试次数除外）
- 失败/重试次数从 StateManager 统计
- 输出到 Excel 文件，方便查看和分析
"""
import json
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)


def load_jsonl_stats(output_path: str) -> dict:
    """从 JSONL 文件加载实际生成统计。

    Returns:
        {
            "tool_counts": {tool_name: count},
            "mode_counts": {mode: count},
            "model_counts": {model_name: count},
            "mode_model_counts": {(mode, model): count},
            "tool_mode_model_counts": {(tool_name, mode, model): count},
            "stage_counts": {stage: count},
            "total_records": total,
        }
    """
    tool_counts = defaultdict(int)
    mode_counts = defaultdict(int)
    model_counts = defaultdict(int)
    mode_model_counts = defaultdict(int)
    tool_mode_model_counts = defaultdict(int)
    stage_counts = defaultdict(int)
    total_records = 0

    try:
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                tool_name = record.get("tool_name", "")
                mode = record.get("mode", "")
                model_name = record.get("model_name", "")
                stage = record.get("stage", "")

                tool_counts[tool_name] += 1
                mode_counts[mode] += 1
                model_counts[model_name] += 1
                mode_model_counts[(mode, model_name)] += 1
                tool_mode_model_counts[(tool_name, mode, model_name)] += 1
                stage_counts[stage] += 1
                total_records += 1
    except FileNotFoundError:
        logger.warning(f"JSONL 文件不存在: {output_path}")

    return {
        "tool_counts": dict(tool_counts),
        "mode_counts": dict(mode_counts),
        "model_counts": dict(model_counts),
        "mode_model_counts": dict(mode_model_counts),
        "tool_mode_model_counts": dict(tool_mode_model_counts),
        "stage_counts": dict(stage_counts),
        "total_records": total_records,
    }


def print_final_statistics(
    state_manager,
    tools: list,
    queries_per_tool: int,
    output_path: str,
):
    """打印最终统计报告并保存到 Excel。

    Args:
        state_manager: StateManager 实例
        tools: 工具名称列表（list[str]）
        queries_per_tool: 每个工具的生成目标
        output_path: JSONL 输出文件路径
    """
    stats = state_manager.get_statistics()
    jsonl_stats = load_jsonl_stats(output_path)

    tool_names = tools
    failures = stats["failures"]  # 失败轮数
    attempt_failures = stats["attempt_failures"]  # 失败次数（每次 LLM 调用失败）
    successful_rounds = stats["successful_rounds"]
    success_counts = stats["success_count"]  # 成功生成的query数量
    successful_attempts = stats["successful_attempts"]  # 成功调用LLM的次数

    # ===================================================================
    # 控制台输出简化版统计
    # ===================================================================
    logger.info("")
    logger.info("=" * 80)
    logger.info("总体概览")
    logger.info("=" * 80)
    logger.info(f"  工具数量: {len(tool_names)}")
    logger.info(f"  每工具目标: {queries_per_tool} 条")
    logger.info(f"  总目标: {len(tool_names) * queries_per_tool} 条")
    logger.info(f"  实际生成(JSONL): {jsonl_stats['total_records']} 条")
    logger.info(f"  完成率: {jsonl_stats['total_records'] / (len(tool_names) * queries_per_tool) * 100:.1f}%")

    # 计算总体统计
    total_failure_rounds = sum(failures.values())
    total_attempt_failures = sum(attempt_failures.values())
    total_successful_rounds = sum(successful_rounds.values())
    total_success_count = sum(success_counts.values())
    total_successful_attempts = sum(successful_attempts.values())

    # 总轮数 = 成功轮数 + 失败轮数
    total_rounds = total_successful_rounds + total_failure_rounds
    # 总调用次数 = 成功调用次数 + 失败调用次数
    total_attempts = total_successful_attempts + total_attempt_failures

    logger.info(f"  总轮数: {total_rounds}")
    logger.info(f"  总调用次数(LLM): {total_attempts}")
    logger.info(f"  成功调用次数: {total_successful_attempts}")
    logger.info(f"  失败调用次数: {total_attempt_failures}")
    logger.info(f"  成功轮数: {total_successful_rounds}")
    logger.info(f"  失败轮数: {total_failure_rounds}")
    logger.info("=" * 80)

    # ===================================================================
    # 生成 Excel 报告
    # ===================================================================
    try:
        import openpyxl
        from openpyxl.styles import Font

        excel_path = output_path.replace('.jsonl', '_statistics.xlsx')
        wb = openpyxl.Workbook()

        # --------------------------------------------------------------
        # Sheet 1: 总体概览
        # --------------------------------------------------------------
        ws_overview = wb.active
        ws_overview.title = "总体概览"

        # 标题
        ws_overview['A1'] = "总体概览"
        ws_overview['A1'].font = Font(bold=True, size=14)

        # 数据
        stage_summary_parts = []
        for stage, count in sorted(jsonl_stats["stage_counts"].items()):
            stage_summary_parts.append(f"{stage}={count}")

        overview_data = [
            ["指标", "数值"],
            ["工具数量", len(tool_names)],
            ["每工具目标", queries_per_tool],
            ["总目标", len(tool_names) * queries_per_tool],
            ["实际生成(JSONL)", jsonl_stats['total_records']],
            ["完成率", f"{jsonl_stats['total_records'] / max(len(tool_names) * queries_per_tool, 1) * 100:.1f}%"],
            ["总轮数", total_rounds],
            ["总调用次数(LLM)", total_attempts],
            ["成功调用次数", total_successful_attempts],
            ["失败调用次数", total_attempt_failures],
            ["成功轮数", total_successful_rounds],
            ["失败轮数", total_failure_rounds],
            ["阶段统计", ", ".join(stage_summary_parts)],
        ]

        for row_idx, row_data in enumerate(overview_data, start=3):
            for col_idx, cell_value in enumerate(row_data, start=1):
                ws_overview.cell(row=row_idx, column=col_idx, value=cell_value)

        # --------------------------------------------------------------
        # Sheet 2: 工具 × (模式-模型) 交叉统计
        # --------------------------------------------------------------
        ws_cross = wb.create_sheet("工具×模式-模型")

        # 收集所有出现过的 (mode, model) 组合
        all_mode_models = set()
        for key in jsonl_stats["tool_mode_model_counts"].keys():
            all_mode_models.add((key[1], key[2]))
        for key in failures.keys():
            all_mode_models.add((key[1], key[2]))
        sorted_mode_models = sorted(all_mode_models, key=lambda x: (x[0], x[1]))

        # 表头
        header = ["工具名", "目标", "实际", "完成率", "总轮数", "总次数", "失败轮数", "失败次数"]
        for mode, model in sorted_mode_models:
            header.append(f"{mode}-{model}")
        ws_cross.append(header)

        # 按完成率排序
        def get_completion_rate(tool_name):
            actual = jsonl_stats["tool_counts"].get(tool_name, 0)
            return actual / queries_per_tool if queries_per_tool > 0 else 0

        sorted_tools = sorted(tool_names, key=get_completion_rate)

        for tool_name in sorted_tools:
            actual = jsonl_stats["tool_counts"].get(tool_name, 0)
            target = queries_per_tool
            rate = actual / target * 100 if target > 0 else 0

            # 计算该工具的总轮数、总调用次数、失败轮数、失败次数
            tool_total_rounds = 0
            tool_total_attempts = 0
            tool_failure_rounds = 0
            tool_failure_attempts = 0

            for mode, model in sorted_mode_models:
                key = (tool_name, mode, model)
                succ_rounds = successful_rounds.get(key, 0)
                succ_attempts = successful_attempts.get(key, 0)
                fail_rounds = failures.get(key, 0)
                fail_attempts = attempt_failures.get(key, 0)

                tool_total_rounds += succ_rounds + fail_rounds
                tool_total_attempts += succ_attempts + fail_attempts
                tool_failure_rounds += fail_rounds
                tool_failure_attempts += fail_attempts

            row = [tool_name, target, actual, f"{rate:.0f}%",
                   tool_total_rounds, tool_total_attempts,
                   tool_failure_rounds, tool_failure_attempts]

            # 各模式-模型的生成数量
            for mode, model in sorted_mode_models:
                count = jsonl_stats["tool_mode_model_counts"].get((tool_name, mode, model), 0)
                row.append(count)

            ws_cross.append(row)

        # --------------------------------------------------------------
        # Sheet 3: 模式维度汇总
        # --------------------------------------------------------------
        ws_mode = wb.create_sheet("模式维度")

        ws_mode.append(["模式", "生成数量", "占比", "总轮数", "总调用次数", "失败轮数", "失败次数"])

        for mode in sorted(jsonl_stats["mode_counts"].keys()):
            # 计算该模式的统计
            mode_count = jsonl_stats["mode_counts"].get(mode, 0)
            mode_percentage = mode_count / max(jsonl_stats["total_records"], 1) * 100
            mode_total_rounds = 0
            mode_total_attempts = 0
            mode_failure_rounds = 0
            mode_failure_attempts = 0

            for (tool_name, m, model_name), succ_rounds in successful_rounds.items():
                if m == mode:
                    succ_attempts = successful_attempts.get((tool_name, m, model_name), 0)
                    fail_rounds = failures.get((tool_name, m, model_name), 0)
                    fail_attempts = attempt_failures.get((tool_name, m, model_name), 0)

                    mode_total_rounds += succ_rounds + fail_rounds
                    mode_total_attempts += succ_attempts + fail_attempts
                    mode_failure_rounds += fail_rounds
                    mode_failure_attempts += fail_attempts

            # 也要包括只有失败的记录
            for (tool_name, m, model_name), fail_rounds in failures.items():
                if m == mode and (tool_name, m, model_name) not in successful_rounds:
                    fail_attempts = attempt_failures.get((tool_name, m, model_name), 0)
                    mode_total_rounds += fail_rounds
                    mode_total_attempts += fail_attempts
                    mode_failure_rounds += fail_rounds
                    mode_failure_attempts += fail_attempts

            ws_mode.append([mode, mode_count, f"{mode_percentage:.1f}%",
                           mode_total_rounds, mode_total_attempts,
                           mode_failure_rounds, mode_failure_attempts])

        # --------------------------------------------------------------
        # Sheet 4: 模式 × 模型维度汇总
        # --------------------------------------------------------------
        ws_mode_model = wb.create_sheet("模式×模型")

        ws_mode_model.append(["模式", "模型", "生成数量", "占比", "总轮数", "总调用次数", "失败轮数", "失败次数"])

        # 收集所有 (mode, model) 组合
        all_mode_model_keys = set()
        for key in successful_rounds.keys():
            all_mode_model_keys.add((key[1], key[2]))
        for key in failures.keys():
            all_mode_model_keys.add((key[1], key[2]))

        for mode, model in sorted(all_mode_model_keys):
            # 计算该模式-模型的统计
            mm_count = jsonl_stats["mode_model_counts"].get((mode, model), 0)
            mm_percentage = mm_count / max(jsonl_stats["total_records"], 1) * 100
            mm_total_rounds = 0
            mm_total_attempts = 0
            mm_failure_rounds = 0
            mm_failure_attempts = 0

            for (tool_name, m, model_name), succ_rounds in successful_rounds.items():
                if m == mode and model_name == model:
                    succ_attempts = successful_attempts.get((tool_name, m, model_name), 0)
                    fail_rounds = failures.get((tool_name, m, model_name), 0)
                    fail_attempts = attempt_failures.get((tool_name, m, model_name), 0)

                    mm_total_rounds += succ_rounds + fail_rounds
                    mm_total_attempts += succ_attempts + fail_attempts
                    mm_failure_rounds += fail_rounds
                    mm_failure_attempts += fail_attempts

            # 也要包括只有失败的记录
            for (tool_name, m, model_name), fail_rounds in failures.items():
                if m == mode and model_name == model and (tool_name, m, model_name) not in successful_rounds:
                    fail_attempts = attempt_failures.get((tool_name, m, model_name), 0)
                    mm_total_rounds += fail_rounds
                    mm_total_attempts += fail_attempts
                    mm_failure_rounds += fail_rounds
                    mm_failure_attempts += fail_attempts

            ws_mode_model.append([mode, model, mm_count, f"{mm_percentage:.1f}%",
                                 mm_total_rounds, mm_total_attempts,
                                 mm_failure_rounds, mm_failure_attempts])

        # --------------------------------------------------------------
        # Sheet 5: 模型维度汇总
        # --------------------------------------------------------------
        ws_model = wb.create_sheet("模型维度")

        ws_model.append(["模型", "生成数量", "占比", "总轮数", "总调用次数", "失败轮数", "失败次数"])

        # 收集所有模型
        all_models = set()
        for key in successful_rounds.keys():
            all_models.add(key[2])
        for key in failures.keys():
            all_models.add(key[2])

        for model in sorted(all_models):
            # 计算该模型的统计
            model_count = jsonl_stats["model_counts"].get(model, 0)
            model_percentage = model_count / max(jsonl_stats["total_records"], 1) * 100
            model_total_rounds = 0
            model_total_attempts = 0
            model_failure_rounds = 0
            model_failure_attempts = 0

            for (tool_name, m, model_name), succ_rounds in successful_rounds.items():
                if model_name == model:
                    succ_attempts = successful_attempts.get((tool_name, m, model_name), 0)
                    fail_rounds = failures.get((tool_name, m, model_name), 0)
                    fail_attempts = attempt_failures.get((tool_name, m, model_name), 0)

                    model_total_rounds += succ_rounds + fail_rounds
                    model_total_attempts += succ_attempts + fail_attempts
                    model_failure_rounds += fail_rounds
                    model_failure_attempts += fail_attempts

            # 也要包括只有失败的记录
            for (tool_name, m, model_name), fail_rounds in failures.items():
                if model_name == model and (tool_name, m, model_name) not in successful_rounds:
                    fail_attempts = attempt_failures.get((tool_name, m, model_name), 0)
                    model_total_rounds += fail_rounds
                    model_total_attempts += fail_attempts
                    model_failure_rounds += fail_rounds
                    model_failure_attempts += fail_attempts

            ws_model.append([model, model_count, f"{model_percentage:.1f}%",
                            model_total_rounds, model_total_attempts,
                            model_failure_rounds, model_failure_attempts])

        # --------------------------------------------------------------
        # Sheet 6: 失败详情（来自 StateManager）
        # --------------------------------------------------------------
        ws_failure = wb.create_sheet("失败详情")

        ws_failure.append(["工具名", "模式", "模型", "总轮数", "总调用次数", "成功调用次数", "失败调用次数", "失败轮数"])

        # 收集所有 (tool, mode, model) 组合
        all_keys = set()
        for key in successful_rounds.keys():
            all_keys.add(key)
        for key in failures.keys():
            all_keys.add(key)

        for tool_name, mode, model_name in sorted(all_keys):
            key = (tool_name, mode, model_name)
            succ_rounds = successful_rounds.get(key, 0)
            succ_attempts = successful_attempts.get(key, 0)
            fail_rounds = failures.get(key, 0)
            fail_attempts = attempt_failures.get(key, 0)

            total_rounds = succ_rounds + fail_rounds
            total_attempts = succ_attempts + fail_attempts

            ws_failure.append([tool_name, mode, model_name,
                              total_rounds, total_attempts,
                              succ_attempts, fail_attempts,
                              fail_rounds])

        # 保存 Excel
        wb.save(excel_path)
        logger.info(f"统计报告已保存到: {excel_path}")

    except ImportError:
        raise ImportError("openpyxl 未安装，无法生成统计 Excel 报告。请运行: pip install openpyxl")


def print_rewrite_statistics(
    state_manager,
    output_path: str,
    total_target: int = None,
    per_query_target: int = None,
):
    """打印改写阶段统计报告并保存到 Excel。

    和生成阶段统计完全独立，关心 (mode, model) 产出、失败率、调用次数。
    可选展示目标量与完成率（传入 total_target / per_query_target 时）。

    Args:
        state_manager: 改写阶段的 StateManager 实例（独立于生成阶段）
        output_path: 改写 JSONL 输出文件路径
        total_target: 参与改写的原始 query 总数（可选，用于展示目标与完成率）
        per_query_target: 每条原始 query 的目标改写条数（可选）
    """
    stats = state_manager.get_statistics()
    jsonl_stats = load_jsonl_stats(output_path)

    # 工具列表从 JSONL 统计中推导
    tool_names = sorted(jsonl_stats["tool_counts"].keys())

    failures = stats["failures"]
    attempt_failures = stats["attempt_failures"]
    successful_rounds = stats["successful_rounds"]
    success_counts = stats["success_count"]
    successful_attempts = stats["successful_attempts"]

    # 计算总目标条数（原始query数 × 每条目标改写数）
    has_target = total_target is not None and per_query_target is not None
    grand_target = total_target * per_query_target if has_target else None
    completion_rate = (jsonl_stats['total_records'] / grand_target * 100) if (has_target and grand_target > 0) else None

    # ===================================================================
    # 控制台输出简化版统计
    # ===================================================================
    logger.info("")
    logger.info("=" * 80)
    logger.info("改写阶段总体概览")
    logger.info("=" * 80)
    if has_target:
        logger.info(f"  需要改写条数(原始query): {total_target} 条")
        logger.info(f"  每条目标改写数: {per_query_target} 条")
        logger.info(f"  总目标条数: {grand_target} 条")
    logger.info(f"  实际生成(JSONL): {jsonl_stats['total_records']} 条")
    if completion_rate is not None:
        logger.info(f"  完成率: {completion_rate:.1f}%")

    total_failure_rounds = sum(failures.values())
    total_attempt_failures = sum(attempt_failures.values())
    total_successful_rounds = sum(successful_rounds.values())
    total_success_count = sum(success_counts.values())
    total_successful_attempts = sum(successful_attempts.values())

    total_rounds = total_successful_rounds + total_failure_rounds
    total_attempts = total_successful_attempts + total_attempt_failures

    logger.info(f"  总轮数: {total_rounds}")
    logger.info(f"  总调用次数(LLM): {total_attempts}")
    logger.info(f"  成功调用次数: {total_successful_attempts}")
    logger.info(f"  失败调用次数: {total_attempt_failures}")
    logger.info(f"  成功轮数: {total_successful_rounds}")
    logger.info(f"  失败轮数: {total_failure_rounds}")
    logger.info("=" * 80)

    # ===================================================================
    # 生成 Excel 报告
    # ===================================================================
    try:
        import openpyxl
        from openpyxl.styles import Font

        excel_path = output_path.replace('.jsonl', '_statistics.xlsx')
        wb = openpyxl.Workbook()

        # --------------------------------------------------------------
        # Sheet 1: 总体概览
        # --------------------------------------------------------------
        ws_overview = wb.active
        ws_overview.title = "改写总体概览"

        ws_overview['A1'] = "改写阶段总体概览"
        ws_overview['A1'].font = Font(bold=True, size=14)

        stage_summary_parts = []
        for stage, count in sorted(jsonl_stats["stage_counts"].items()):
            stage_summary_parts.append(f"{stage}={count}")

        overview_data = [
            ["指标", "数值"],
        ]
        if has_target:
            overview_data.extend([
                ["需要改写条数(原始query)", total_target],
                ["每条目标改写数", per_query_target],
                ["总目标条数", grand_target],
            ])
        overview_data.extend([
            ["实际生成(JSONL)", jsonl_stats['total_records']],
        ])
        if completion_rate is not None:
            overview_data.append(["完成率", f"{completion_rate:.1f}%"])
        overview_data.extend([
            ["总轮数", total_rounds],
            ["总调用次数(LLM)", total_attempts],
            ["成功调用次数", total_successful_attempts],
            ["失败调用次数", total_attempt_failures],
            ["成功轮数", total_successful_rounds],
            ["失败轮数", total_failure_rounds],
            ["阶段统计", ", ".join(stage_summary_parts)],
        ])

        for row_idx, row_data in enumerate(overview_data, start=3):
            for col_idx, cell_value in enumerate(row_data, start=1):
                ws_overview.cell(row=row_idx, column=col_idx, value=cell_value)

        # --------------------------------------------------------------
        # Sheet 2: 工具 × (模式-模型) 交叉统计
        # --------------------------------------------------------------
        ws_cross = wb.create_sheet("工具×模式-模型")

        all_mode_models = set()
        for key in jsonl_stats["tool_mode_model_counts"].keys():
            all_mode_models.add((key[1], key[2]))
        for key in failures.keys():
            all_mode_models.add((key[1], key[2]))
        sorted_mode_models = sorted(all_mode_models, key=lambda x: (x[0], x[1]))

        header = ["工具名", "实际", "总轮数", "总次数", "失败轮数", "失败次数"]
        for mode, model in sorted_mode_models:
            header.append(f"{mode}-{model}")
        ws_cross.append(header)

        # 按实际生成数量排序
        sorted_tools = sorted(tool_names, key=lambda t: jsonl_stats["tool_counts"].get(t, 0))

        for tool_name in sorted_tools:
            actual = jsonl_stats["tool_counts"].get(tool_name, 0)

            tool_total_rounds = 0
            tool_total_attempts = 0
            tool_failure_rounds = 0
            tool_failure_attempts = 0

            for mode, model in sorted_mode_models:
                key = (tool_name, mode, model)
                succ_rounds = successful_rounds.get(key, 0)
                succ_attempts = successful_attempts.get(key, 0)
                fail_rounds = failures.get(key, 0)
                fail_attempts = attempt_failures.get(key, 0)

                tool_total_rounds += succ_rounds + fail_rounds
                tool_total_attempts += succ_attempts + fail_attempts
                tool_failure_rounds += fail_rounds
                tool_failure_attempts += fail_attempts

            row = [tool_name, actual,
                   tool_total_rounds, tool_total_attempts,
                   tool_failure_rounds, tool_failure_attempts]

            for mode, model in sorted_mode_models:
                count = jsonl_stats["tool_mode_model_counts"].get((tool_name, mode, model), 0)
                row.append(count)

            ws_cross.append(row)

        # --------------------------------------------------------------
        # Sheet 3: 模式维度汇总
        # --------------------------------------------------------------
        ws_mode = wb.create_sheet("模式维度")

        ws_mode.append(["模式", "生成数量", "占比", "总轮数", "总调用次数", "失败轮数", "失败次数"])

        for mode in sorted(jsonl_stats["mode_counts"].keys()):
            mode_count = jsonl_stats["mode_counts"].get(mode, 0)
            mode_percentage = mode_count / max(jsonl_stats["total_records"], 1) * 100
            mode_total_rounds = 0
            mode_total_attempts = 0
            mode_failure_rounds = 0
            mode_failure_attempts = 0

            for (tool_name, m, model_name), succ_rounds in successful_rounds.items():
                if m == mode:
                    succ_attempts = successful_attempts.get((tool_name, m, model_name), 0)
                    fail_rounds = failures.get((tool_name, m, model_name), 0)
                    fail_attempts = attempt_failures.get((tool_name, m, model_name), 0)

                    mode_total_rounds += succ_rounds + fail_rounds
                    mode_total_attempts += succ_attempts + fail_attempts
                    mode_failure_rounds += fail_rounds
                    mode_failure_attempts += fail_attempts

            for (tool_name, m, model_name), fail_rounds in failures.items():
                if m == mode and (tool_name, m, model_name) not in successful_rounds:
                    fail_attempts = attempt_failures.get((tool_name, m, model_name), 0)
                    mode_total_rounds += fail_rounds
                    mode_total_attempts += fail_attempts
                    mode_failure_rounds += fail_rounds
                    mode_failure_attempts += fail_attempts

            ws_mode.append([mode, mode_count, f"{mode_percentage:.1f}%",
                           mode_total_rounds, mode_total_attempts,
                           mode_failure_rounds, mode_failure_attempts])

        # --------------------------------------------------------------
        # Sheet 4: 模式 × 模型维度汇总
        # --------------------------------------------------------------
        ws_mode_model = wb.create_sheet("模式×模型")

        ws_mode_model.append(["模式", "模型", "生成数量", "占比", "总轮数", "总调用次数", "失败轮数", "失败次数"])

        all_mode_model_keys = set()
        for key in successful_rounds.keys():
            all_mode_model_keys.add((key[1], key[2]))
        for key in failures.keys():
            all_mode_model_keys.add((key[1], key[2]))

        for mode, model in sorted(all_mode_model_keys):
            mm_count = jsonl_stats["mode_model_counts"].get((mode, model), 0)
            mm_percentage = mm_count / max(jsonl_stats["total_records"], 1) * 100
            mm_total_rounds = 0
            mm_total_attempts = 0
            mm_failure_rounds = 0
            mm_failure_attempts = 0

            for (tool_name, m, model_name), succ_rounds in successful_rounds.items():
                if m == mode and model_name == model:
                    succ_attempts = successful_attempts.get((tool_name, m, model_name), 0)
                    fail_rounds = failures.get((tool_name, m, model_name), 0)
                    fail_attempts = attempt_failures.get((tool_name, m, model_name), 0)

                    mm_total_rounds += succ_rounds + fail_rounds
                    mm_total_attempts += succ_attempts + fail_attempts
                    mm_failure_rounds += fail_rounds
                    mm_failure_attempts += fail_attempts

            for (tool_name, m, model_name), fail_rounds in failures.items():
                if m == mode and model_name == model and (tool_name, m, model_name) not in successful_rounds:
                    fail_attempts = attempt_failures.get((tool_name, m, model_name), 0)
                    mm_total_rounds += fail_rounds
                    mm_total_attempts += fail_attempts
                    mm_failure_rounds += fail_rounds
                    mm_failure_attempts += fail_attempts

            ws_mode_model.append([mode, model, mm_count, f"{mm_percentage:.1f}%",
                                 mm_total_rounds, mm_total_attempts,
                                 mm_failure_rounds, mm_failure_attempts])

        # --------------------------------------------------------------
        # Sheet 5: 模型维度汇总
        # --------------------------------------------------------------
        ws_model = wb.create_sheet("模型维度")

        ws_model.append(["模型", "生成数量", "占比", "总轮数", "总调用次数", "失败轮数", "失败次数"])

        all_models = set()
        for key in successful_rounds.keys():
            all_models.add(key[2])
        for key in failures.keys():
            all_models.add(key[2])

        for model in sorted(all_models):
            model_count = jsonl_stats["model_counts"].get(model, 0)
            model_percentage = model_count / max(jsonl_stats["total_records"], 1) * 100
            model_total_rounds = 0
            model_total_attempts = 0
            model_failure_rounds = 0
            model_failure_attempts = 0

            for (tool_name, m, model_name), succ_rounds in successful_rounds.items():
                if model_name == model:
                    succ_attempts = successful_attempts.get((tool_name, m, model_name), 0)
                    fail_rounds = failures.get((tool_name, m, model_name), 0)
                    fail_attempts = attempt_failures.get((tool_name, m, model_name), 0)

                    model_total_rounds += succ_rounds + fail_rounds
                    model_total_attempts += succ_attempts + fail_attempts
                    model_failure_rounds += fail_rounds
                    model_failure_attempts += fail_attempts

            for (tool_name, m, model_name), fail_rounds in failures.items():
                if model_name == model and (tool_name, m, model_name) not in successful_rounds:
                    fail_attempts = attempt_failures.get((tool_name, m, model_name), 0)
                    model_total_rounds += fail_rounds
                    model_total_attempts += fail_attempts
                    model_failure_rounds += fail_rounds
                    model_failure_attempts += fail_attempts

            ws_model.append([model, model_count, f"{model_percentage:.1f}%",
                            model_total_rounds, model_total_attempts,
                            model_failure_rounds, model_failure_attempts])

        # --------------------------------------------------------------
        # Sheet 6: 失败详情（来自 StateManager）
        # --------------------------------------------------------------
        ws_failure = wb.create_sheet("失败详情")

        ws_failure.append(["工具名", "模式", "模型", "总轮数", "总调用次数", "成功调用次数", "失败调用次数", "失败轮数"])

        all_keys = set()
        for key in successful_rounds.keys():
            all_keys.add(key)
        for key in failures.keys():
            all_keys.add(key)

        for tool_name, mode, model_name in sorted(all_keys):
            key = (tool_name, mode, model_name)
            succ_rounds = successful_rounds.get(key, 0)
            succ_attempts = successful_attempts.get(key, 0)
            fail_rounds = failures.get(key, 0)
            fail_attempts = attempt_failures.get(key, 0)

            total_rounds = succ_rounds + fail_rounds
            total_attempts = succ_attempts + fail_attempts

            ws_failure.append([tool_name, mode, model_name,
                              total_rounds, total_attempts,
                              succ_attempts, fail_attempts,
                              fail_rounds])

        # --------------------------------------------------------------
        # Sheet 7: 改写失败原始 query 详情（来自 StateManager）
        # --------------------------------------------------------------
        rewrite_failure_records = stats.get("rewrite_failure_records", [])
        ws_rewrite_failure = wb.create_sheet("改写失败Query")

        ws_rewrite_failure.append(["工具名", "模式", "模型", "原始Query"])

        for record in rewrite_failure_records:
            ws_rewrite_failure.append([
                record.get("tool_name", ""),
                record.get("mode", ""),
                record.get("model_name", ""),
                record.get("original_query", ""),
            ])

        logger.info(f"改写失败Query数量: {len(rewrite_failure_records)}")

        # 保存 Excel
        wb.save(excel_path)
        logger.info(f"改写统计报告已保存到: {excel_path}")

    except ImportError:
        raise ImportError("openpyxl 未安装，无法生成改写统计 Excel 报告。请运行: pip install openpyxl")
