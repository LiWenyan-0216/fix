import pandas as pd
import ast
from collections import defaultdict
import argparse
from embedding_top_k import calculate_topk_accuracy_from_hit_df


def rrf_fusion(rank_lists, k=60):
    scores = defaultdict(float)
    for ranking in rank_lists:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] += 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return fused  # [(tool, rrf_score)]


def parse_list_str(x):
    if pd.isna(x):
        return []
    if isinstance(x, list):
        return x
    try:
        return list(ast.literal_eval(str(x)))
    except:
        return [i.strip() for i in str(x).split(",") if i.strip()]


def rrf_from_excels(excel_paths, output_path, k=60, hit_not_found=0, top_k=20):
    excel_sheets = {}
    sheet_names_ref = None
    if not excel_paths:
        raise ValueError("excel_paths must not be empty")
    if top_k <= 0:
        raise ValueError(f"top_k must > 0")
    if k <= 0:
        raise ValueError(f"k must > 0")
    # ===== 读取excel =====
    for path in excel_paths:
        xls = pd.ExcelFile(path)
        sheet_names = xls.sheet_names
        if sheet_names_ref is None:
            sheet_names_ref = sheet_names
        else:
            if sheet_names != sheet_names_ref:
                raise ValueError(f"Sheet names mismatch\nExpected: {sheet_names_ref}\nGot: {sheet_names}\nFile: {path}")
        excel_sheets[path] = {sheet: pd.read_excel(path, sheet_name=sheet) for sheet in sheet_names}
    # ===== 写excel =====
    with pd.ExcelWriter(output_path, engine="xlsxwriter") as writer:
        # ===== 遍历sheet =====
        for sheet in sheet_names_ref:
            dfs = [excel_sheets[p][sheet] for p in excel_paths]
            row_num = len(dfs[0])
            # 行数强校验
            for i, df in enumerate(dfs):
                if len(df) != row_num:
                    raise ValueError(f"Row number mismatch in sheet {sheet} file {excel_paths[i]}")
            rows_out = []
            # ===== 行循环 =====
            for idx in range(row_num):
                base_row = dfs[0].iloc[idx]
                tools_ref = str(base_row["tools"])
                user_ref = base_row["user"]
                gt_tools = parse_list_str(tools_ref)
                rank_lists = []
                # 固定长度 score map
                tool_score_map = defaultdict(lambda: [None] * len(dfs))
                for model_idx, df in enumerate(dfs):
                    row = df.iloc[idx]
                    if str(row["tools"]) != tools_ref or row["user"] != user_ref:
                        raise ValueError(f"Row mismatch sheet={sheet} row={idx}")
                    names = parse_list_str(row["top10_tool_en_names"])
                    scores = [float(x) for x in parse_list_str(row["top10_tool_scores"])]
                    if len(names) != len(scores):
                        raise ValueError(f"name score length mismatch sheet={sheet} row={idx}")
                    rank_lists.append(names)
                    for n, s in zip(names, scores):
                        tool_score_map[n][model_idx] = s
                # ===== RRF =====
                fused = rrf_fusion(rank_lists, k=k)
                # 限制topk
                # topk = max(len(r) for r in rank_lists)
                fused = fused[:top_k]
                rrf_tool = []
                rrf_score = []
                rrf_emb_score = []
                for tool, score in fused:
                    rrf_tool.append(tool)
                    rrf_score.append(score)
                    if tool not in tool_score_map:
                        raise ValueError("tool score missing")
                    rrf_emb_score.append(tuple(tool_score_map[tool]))
                # ===== 计算命中位置 =====
                hit_positions = []
                all_hit = True
                for tool in gt_tools:
                    if tool in rrf_tool:
                        hit_positions.append(rrf_tool.index(tool) + 1)
                    else:
                        all_hit = False
                        break
                if all_hit and hit_positions:
                    max_hit_position = max(hit_positions)
                else:
                    max_hit_position = hit_not_found
                # ===== 保留需要的列（过滤垃圾列） =====
                new_row = {}
                for col, val in base_row.items():
                    col_str = str(col)
                    # 去掉 Excel 空列
                    if col_str.startswith("Unnamed"):
                        continue
                    # 去掉统计列
                    if col_str in {"top_k", "total", "hit", "accuracy"}:
                        continue
                    # 去掉旧 embedding 列
                    if col_str in {
                        "top10_tool_en_names",
                        "top10_tool_scores",
                        "命中位置",
                    }:
                        continue
                    new_row[col_str] = val
                # ===== 新增 RRF 列 =====
                new_row["rrf_tool"] = str(rrf_tool)
                new_row["rrf_emb_score"] = str(rrf_emb_score)
                new_row["rrf_score"] = str(rrf_score)
                new_row["rrf_命中位置"] = max_hit_position
                rows_out.append(new_row)
            df_out = pd.DataFrame(rows_out)
            # ===== Top-K 统计 =====
            topk_df = calculate_topk_accuracy_from_hit_df(
                df_out,
                "rrf_命中位置",
                top_k,
                hit_not_found,
            )
            # ===== 同一个 sheet 左右写 =====
            df_out.to_excel(writer, sheet_name=sheet, index=False, startcol=0)
            start_col = len(df_out.columns) + 2
            topk_df.to_excel(
                writer,
                sheet_name=sheet,
                index=False,
                startcol=start_col,
            )


def parse_args():
    parser = argparse.ArgumentParser(description="RRF Fusion rerank for excel (multi-sheet)")
    parser.add_argument("--input_excels", type=str, required=True, help="输入的emb结果excel,有多个,用英文逗号分割")
    parser.add_argument("--output_path", type=str, required=True, help="输出路径")
    parser.add_argument("--hit_not_found", type=int, default=0, help="未命中位置数默认为0")
    parser.add_argument("--top_k", type=int, default=20, help="计算命中位置的topk")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    # 解析输入excel
    excel_paths = [p.strip() for p in args.input_excels.split(",") if p.strip()]
    if not excel_paths:
        raise ValueError("input_excels 不能为空")
    print("===== RRF Fusion Start =====")
    print("Input excels:")
    for p in excel_paths:
        print(p)
    print(f"Output path: {args.output_path}")
    print(f"TopK: {args.top_k}")
    print(f"Hit_not_found: {args.hit_not_found}")
    # 执行RRF融合
    rrf_from_excels(
        excel_paths=excel_paths,
        output_path=args.output_path,
        hit_not_found=args.hit_not_found,
        top_k=args.top_k,
    )
    print("===== RRF Fusion Finished =====")
