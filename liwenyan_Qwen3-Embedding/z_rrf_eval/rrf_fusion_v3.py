import pandas as pd
import ast
from collections import defaultdict
from embedding_top_k import calculate_topk_accuracy_from_hit_df
from datetime import datetime
import math

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
def rrf_fusion(rank_lists, k=60):
    scores = defaultdict(float)
    for ranking in rank_lists:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] += 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return fused  # [(tool, rrf_score)]


def rrf_fusion_v2(rank_lists, k=60, first_list_weight=2.0, first_list_exp=False, alpha=0.1):
    """
    增强第一路头部文档权重的 RRF 融合
    参数:
        rank_lists:    各路排序列表
        k:             RRF 平滑常数            
        first_list_weight: 第一路的权重倍率 (>1 则第一路权重更高)
        first_list_exp:    第一路是否使用指数衰减 (True 则头部权重更大) 
        alpha:         指数衰减系数，越小头部优势越大
    """
    scores = defaultdict(float)
    for i, ranking in enumerate(rank_lists):
        for rank, doc in enumerate(ranking, start=1):
            if i == 0:
                # 第一路：加权 + 可选指数衰减
                if first_list_exp:
                    score = math.exp(-alpha * rank)  # 指数衰减，头部优势大     
                else:
                    score = 1.0 / (k + rank)           
                scores[doc] += first_list_weight * score
            else:
                scores[doc] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def parse_list_str(x):
    if pd.isna(x):
        return []
    if isinstance(x, list):
        return x
    try:
        return list(ast.literal_eval(str(x)))
    except:
        return [i.strip() for i in str(x).split(",") if i.strip()]


def rrf_from_excels(excel_paths, output_path, k=60, hit_not_found=0, top_k=20, first_list_weight=2.0, first_list_exp=False, alpha=0.1):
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
                    names = parse_list_str(row["output_tools"])
                    scores = [float(x) for x in parse_list_str(row["output_scores"])]
                    if len(names) != len(scores):
                        raise ValueError(f"name score length mismatch sheet={sheet} row={idx}")
                    rank_lists.append(names)
                    for n, s in zip(names, scores):
                        tool_score_map[n][model_idx] = s
                # ===== RRF =====
                fused = rrf_fusion_v2(rank_lists, k, first_list_weight, first_list_exp, alpha)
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
                        "output_tools",
                        "output_scores",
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


if __name__ == "__main__":
    output_dir=r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/260629-rrf/V2"
    # 解析输入excel
    excel_paths = [
        '/opt/nas/p/liwenyan_Qwen3-Embedding/data/260629-rrf/Qwen3-Embedding-0p6B-Skills40tools_153458-96_emb测试结果_20260629_144138.xlsx',
        '/opt/nas/p/liwenyan_Qwen3-Embedding/data/260629-rrf/Qwen3-Embedding-4B-Skills40tools_153825-96_emb测试结果_20260629_144138_rerank测试数据_rerank测试结果.xlsx',
    ]
    first_list_exps=[False]
    # first_list_exps=[True, False]
    # first_list_weights=[1.2, 1.5, 2.0, 2.5, 3.0]
    first_list_weights=[10]
    alphas = [0.03, 0.05, 0.1, 0.2]
    if not excel_paths:
        raise ValueError("input_excels 不能为空")
    print("===== RRF Fusion Start =====")
    print("Input excels:")
    for p in excel_paths:
        print(p)
    for first_list_exp in first_list_exps:
        if first_list_exp is True:
            for first_list_weight in first_list_weights:
                for alpha in alphas:
                        output_path = rf"{output_dir}/rrf_fusion_exps{first_list_exp}_weight{str(first_list_weight).replace('.','p')}_alpha{str(alpha).replace('.','p')}_{timestamp}.xlsx"
                        print(f"Output path: {output_path}")
                        print(f"TopK: 20")
                        print(f"Hit_not_found: 0")
                        print(f"first_list_exp: {first_list_exp}")
                        print(f"first_list_weight: {first_list_weight}")
                        print(f"alpha: {alpha}")
                        rrf_from_excels(
                            excel_paths=excel_paths,
                            output_path=output_path,
                            hit_not_found=0,
                            top_k=20,
                            first_list_exp=first_list_exp,
                            first_list_weight=first_list_weight,
                            alpha=alpha,
                        )
        else:
            for first_list_weight in first_list_weights:
                output_path = f"{output_dir}/rrf_fusion_exps{first_list_exp}_weight{str(first_list_weight).replace('.','p')}_{timestamp}.xlsx"
                print(f"Output path: {output_path}")
                print(f"TopK: 20")
                print(f"Hit_not_found: 0")
                print(f"first_list_exp: {first_list_exp}")
                print(f"first_list_weight: {first_list_weight}")
                rrf_from_excels(
                    excel_paths=excel_paths,
                    output_path=output_path,
                    hit_not_found=0,
                    top_k=20,
                    first_list_exp=first_list_exp,
                    first_list_weight=first_list_weight,
                )
    print("===== RRF Fusion Finished =====")
