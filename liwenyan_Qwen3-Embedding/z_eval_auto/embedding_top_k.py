import pandas as pd
import ast
from collections import defaultdict


def calculate_topk_accuracy_from_hit_df(df, hit_position_column, max_k=10, hit_not_found_value=0) -> pd.DataFrame:
    """
    基于「命中位置列」统计 Top‑k Accuracy
    - 输入：包含命中位置列的 DataFrame
    - 输出：Top‑k accuracy 的 DataFrame
    - 不重新计算检索结果
    - 不依赖 topk_tool_en_names
    """

    if hit_position_column not in df.columns:
        raise ValueError(f"找不到命中位置列: {hit_position_column}")

    total = len(df)
    hit_counter = defaultdict(int)

    for _, row in df.iterrows():
        hit_pos = row[hit_position_column]

        # 未命中样本直接跳过
        if pd.isna(hit_pos) or hit_pos == hit_not_found_value:
            continue

        hit_pos = int(hit_pos)

        # 从命中位置开始，所有 Top‑k 都算命中
        for k in range(hit_pos, max_k + 1):
            hit_counter[k] += 1

    # 汇总结果
    rows = []
    for k in range(1, max_k + 1):
        rows.append({
            "top_k": k,
            "total": total,
            "hit": hit_counter[k],
            "accuracy": round(hit_counter[k] / total, 4)
        })

    return pd.DataFrame(rows)


def calculate_topk_for_all_sheets(input_excel_path, output_excel_path):
    """
    读取 Excel 的所有 sheet，计算每个 sheet 的 Top‑K Accuracy，
    并保存到新的 Excel（保持相同 sheet 名）。
    """
    # 读取所有 sheet
    xls = pd.ExcelFile(input_excel_path)
    sheet_names = xls.sheet_names
    with pd.ExcelWriter(output_excel_path, engine="openpyxl") as writer:
        for sheet in sheet_names:
            print(f"Processing sheet: {sheet}")
            df = pd.read_excel(input_excel_path, sheet_name=sheet)
            result_df = calculate_topk_accuracy_from_hit_df(
                df,
                "命中位置",
                max_k=20,
                hit_not_found_value=0
            )
            # 写入新 excel
            result_df.to_excel(writer, sheet_name=sheet, index=False)
    print(f"Top‑K 统计已保存到: {output_excel_path}")



if __name__ == "__main__":
    calculate_topk_for_all_sheets(
        r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/260624_ourBench_result/OurBench测试结果0624_new.xlsx", 
        r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/260624_ourBench_result/OurBench测试结果0624_new-topk.xlsx"
    )

    # calculate_topk_for_all_sheets(
    #     r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/260624_ourBench_result/OurBench-0624-用未训过的4B-emb_new.xlsx", 
    #     r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/260624_ourBench_result/OurBench-0624-用未训过的4B-emb_new-topk.xlsx"
    # )







    