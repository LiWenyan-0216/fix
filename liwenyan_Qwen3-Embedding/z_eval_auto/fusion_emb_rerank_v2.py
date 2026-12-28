import argparse
import ast
import pandas as pd
from embedding_top_k import calculate_topk_accuracy_from_hit_df


# =========================
# Utils
# =========================
def parse_list_str(s):
    """安全解析列表格式字符串"""
    if pd.isna(s):
        return []
    try:
        return ast.literal_eval(s)
    except Exception as e:
        raise ValueError(f"无法解析列表字符串: {s}") from e


def calc_hit_position(gt_tools, ranked_tool_names, hit_not_found_value=0):
    """
    命中位置计算逻辑（完全覆盖 GT）
    """
    hit_positions = []
    all_hit = True
    for tool in gt_tools:
        if tool in ranked_tool_names:
            hit_positions.append(ranked_tool_names.index(tool) + 1)
        else:
            all_hit = False
            break
    if all_hit and hit_positions:
        return max(hit_positions)
    return hit_not_found_value


# =========================
# Core Fusion Logic (Excel, Multi-Sheet)
# =========================
def fusion_rerank_excel(
    input_excel,
    output_excel,
    gt_col,
    emb_result_col,
    emb_score_col,
    rerank_result_col,
    rerank_score_col,
    fusion_weight_rerank,
    fusion_weight_embed,
    top_k,
    hit_not_found_value,
):
    xls = pd.ExcelFile(input_excel)
    with pd.ExcelWriter(output_excel, engine="xlsxwriter") as writer:
        # ===== 遍历所有 sheet =====
        for sheet_name in xls.sheet_names:
            df = pd.read_excel(input_excel, sheet_name=sheet_name)
            # V2: 过滤掉 rerank 结果表并排写入导致溢出的空行（user 为空的幽灵行）
            df = df[df["user"].notna()].reset_index(drop=True)
            fusion_results = []
            fusion_scores = []
            fusion_hit_positions = []
            # ===== 行级逻辑 =====
            for row_idx, row in df.iterrows():
                dialog_id = row.get("dialog_id", row_idx)
                # ===== Parse =====
                gt_tools = parse_list_str(row[gt_col])
                emb_tools = parse_list_str(row[emb_result_col])
                emb_scores = parse_list_str(row[emb_score_col])
                rerank_tools = parse_list_str(row[rerank_result_col])
                rerank_scores = parse_list_str(row[rerank_score_col])
                # ===== 强校验 1：数量一致 =====
                if len(emb_tools) != len(emb_scores):
                    raise ValueError(
                        f"[dialog_id={dialog_id}] embed_result 与 embed_score 数量不一致: "
                        f"{len(emb_tools)} vs {len(emb_scores)}"
                    )
                if len(rerank_tools) != len(rerank_scores):
                    raise ValueError(
                        f"[dialog_id={dialog_id}] reranked_result 与 reranked_score 数量不一致: "
                        f"{len(rerank_tools)} vs {len(rerank_scores)}"
                    )
                # ===== 强校验 2：工具集合一致 =====
                if set(emb_tools) != set(rerank_tools):
                    raise ValueError(
                        f"[dialog_id={dialog_id}] embed_result 与 reranked_result 工具集合不一致\n"
                        f"embed_only={set(emb_tools) - set(rerank_tools)}\n"
                        f"rerank_only={set(rerank_tools) - set(emb_tools)}"
                    )
                # ===== Score Map =====
                emb_score_map = dict(zip(emb_tools, emb_scores))
                rerank_score_map = dict(zip(rerank_tools, rerank_scores))
                # ===== Fusion =====
                fused = []
                for tool in emb_tools:
                    fusion_score = (fusion_weight_rerank * rerank_score_map[tool] + fusion_weight_embed * emb_score_map[tool])
                    fused.append((tool, fusion_score))
                # ===== Sort =====
                fused.sort(key=lambda x: x[1], reverse=True)
                fusion_tool_names = [x[0] for x in fused]
                fusion_tool_scores = [round(x[1], 6) for x in fused]
                # ===== Hit Position =====
                fusion_hit_pos = calc_hit_position(gt_tools, fusion_tool_names, hit_not_found_value)
                fusion_results.append(str(fusion_tool_names))
                fusion_scores.append(str(fusion_tool_scores))
                fusion_hit_positions.append(fusion_hit_pos)
            # ===== 写回结果 =====
            df["fusion_result"] = fusion_results
            df["fusion_score"] = fusion_scores
            df["fusioned_命中位置"] = fusion_hit_positions
            # ===== Top-K 统计 =====
            topk_df = calculate_topk_accuracy_from_hit_df(df, "fusioned_命中位置", top_k, hit_not_found_value,)
            # ===== 同一个 sheet，左右拼表 =====
            df.to_excel(writer, sheet_name=sheet_name, index=False, startcol=0)
            start_col = len(df.columns) + 2
            topk_df.to_excel(
                writer,
                sheet_name=sheet_name,
                index=False,
                startcol=start_col,
            )


# =========================
# Argparse
# =========================
def parse_args():
    parser = argparse.ArgumentParser(description="Fusion rerank for excel (multi-sheet)")
    parser.add_argument("--gt_col", type=str, default="tools")
    parser.add_argument("--emb_result_col", type=str, default="embed_result")
    parser.add_argument("--emb_score_col", type=str, default="embed_score")
    parser.add_argument("--rerank_result_col", type=str, default="reranked_result")
    parser.add_argument("--rerank_score_col", type=str, default="reranked_score")

    parser.add_argument("--input_excel", type=str, required=True)
    parser.add_argument("--output_excel", type=str, required=True)
    parser.add_argument("--top_k", type=int, required=True)
    parser.add_argument("--hit_not_found_value", type=int, required=True)
    parser.add_argument("--fusion_weight_rerank", type=float, default=0.6)
    parser.add_argument("--fusion_weight_embed", type=float, default=0.4)
    return parser.parse_args()


# =========================
# Main
# =========================
if __name__ == "__main__":
    args = parse_args()

    # ===== 权重合法性校验 =====
    if abs(args.fusion_weight_rerank + args.fusion_weight_embed - 1.0) > 1e-6:
        raise ValueError("fusion_weight_rerank + fusion_weight_embed 必须等于 1")

    fusion_rerank_excel(
        input_excel=args.input_excel,
        output_excel=args.output_excel,
        gt_col=args.gt_col,
        emb_result_col=args.emb_result_col,
        emb_score_col=args.emb_score_col,
        rerank_result_col=args.rerank_result_col,
        rerank_score_col=args.rerank_score_col,
        fusion_weight_rerank=args.fusion_weight_rerank,
        fusion_weight_embed=args.fusion_weight_embed,
        top_k=args.top_k,
        hit_not_found_value=args.hit_not_found_value,
    )
