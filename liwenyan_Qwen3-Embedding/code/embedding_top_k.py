import pandas as pd
import ast
from collections import defaultdict


def calculate_topk_accuracy_from_hit_position(input_file,output_file,hit_position_column,max_k=10,hit_not_found_value=0):
    """
    基于「命中位置列」统计 Top‑k Accuracy
    - 不重新计算检索结果
    - 不依赖 topk_tool_en_names
    """

    # 读取 Excel
    df = pd.read_excel(input_file)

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

    # 输出 Excel
    pd.DataFrame(rows).to_excel(output_file, index=False)
    print("Top‑k accuracy 统计完成")


def calculate_topk_accuracy(input_file, output_file, topk_tool_en_names="top10_tool_en_names"):
    # 从 Excel 文件读取数据到 DataFrame
    df = pd.read_excel(input_file)

    # 将 Excel 中以字符串形式存储的 tools 列反序列化为 Python list
    df["tools"] = df["tools"].map(ast.literal_eval)
    # 将预测的 top‑k 工具列从字符串反序列化为 Python list
    df[topk_tool_en_names] = df[topk_tool_en_names].map(ast.literal_eval)

    # 样本总数
    total = len(df)
    # 统计不同 k 下命中次数的计数器
    hit_counter = defaultdict(int)
    # 记录所有样本中预测列表的最大长度（用于确定最大 k）
    max_k = 0

    # 逐行遍历每条样本
    for _, row in df.iterrows():
        # 真实工具集合（用 set 便于快速判断是否命中）
        gt_tools = set(row["tools"])
        # 预测得到的工具列表（按顺序）
        pred_tools = row[topk_tool_en_names]
        # 当前样本预测列表长度
        L = len(pred_tools)


        # 更新全局最大 k
        max_k = max(max_k, L)

        # 记录最早命中的排名位置（1-based），默认未命中
        hit_rank = None
        # 按顺序遍历预测工具列表
        for idx, tool in enumerate(pred_tools):
            # 如果预测工具出现在真实工具集合中，则视为命中
            if tool in gt_tools:
                hit_rank = idx + 1  # 转为 1-based 排名
                break               # 只取最早命中的位置

        # 如果存在命中
        if hit_rank is not None:
            # 从命中位置开始，到预测列表末尾的所有 Top‑k 都算命中
            for k in range(hit_rank, L + 1):
                hit_counter[k] += 1

    # 用于保存最终 Top‑k 准确率结果的行列表
    rows = []
    # 依次计算 Top‑1 到 Top‑max_k 的准确率
    for k in range(1, max_k + 1):
        rows.append({
            "top_k": k,                         # 当前的 k 值
            "total": total,                     # 总样本数
            "hit": hit_counter[k],              # Top‑k 下命中的样本数
            "accuracy": round(hit_counter[k] / total, 4)  # Top‑k 准确率
        })

    # 将结果写入 Excel 文件
    pd.DataFrame(rows).to_excel(output_file, index=False)
    # 输出完成提示
    print("done")


if __name__ == "__main__":
    # input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/deduplicated_all_test_160113/基座emb批量检索结果_20260113_233455.xlsx"
    # output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/deduplicated_all_test_160113/基座emb批量检索结果_20260113_233455_result.xlsx"

    # calculate_topk_accuracy(input_file, output_file)

    # input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/deduplicated_all_test_160114/一万数据训练5epoch的emb批量检索结果_20260114_101632.xlsx"
    # output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/deduplicated_all_test_160114/一万数据训练5epoch的emb批量检索结果_20260114_101632_result.xlsx"
    # calculate_topk_accuracy(input_file, output_file)

    # input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/deduplicated_all_test_160114/一万数据训练5epoch的emb批量检索结果-checkpoint-231_20260114_102759.xlsx"
    # output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/deduplicated_all_test_160114/一万数据训练5epoch的emb批量检索结果-checkpoint-231_20260114_102759_result.xlsx"
    # calculate_topk_accuracy(input_file, output_file)

    # input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/deduplicated_all_test_160114/一万数据训练5epoch的emb批量检索结果-带有命中位置_20260114_113303.xlsx"
    # output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/deduplicated_all_test_160114/一万数据训练5epoch的emb批量检索结果-带有命中位置_20260114_113303_result.xlsx"
    # calculate_topk_accuracy(input_file, output_file)

    # input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/deduplicated_all_test_160114/一万数据训练5epoch的emb批量检索结果-带有命中位置_20260114_115326.xlsx"
    # output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/deduplicated_all_test_160114/一万数据训练5epoch的emb批量检索结果-带有命中位置_20260114_115326_result.xlsx"
    # calculate_topk_accuracy(input_file, output_file)

    # input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/deduplicated_all_test_160114/基座emb检索V2测试集结果_20260114_121122.xlsx"
    # output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/deduplicated_all_test_160114/基座emb检索V2测试集结果_20260114_121122_result.xlsx"
    # calculate_topk_accuracy(input_file, output_file)

    # input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/deduplicated_all_test_160114/V2训练集训练emb检索V2测试集结果_20260114_142101.xlsx"
    # output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/deduplicated_all_test_160114/V2训练集训练emb检索V2测试集结果_20260114_142101_result.xlsx"
    # calculate_topk_accuracy(input_file, output_file)

    # input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/final_V2_test_260115/基座emb检索去重后V2测试集结果_20260115_123337.xlsx"
    # output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/final_V2_test_260115/基座emb检索去重后V2测试集结果_20260115_123337_result.xlsx"
    # calculate_topk_accuracy(input_file, output_file)

    # input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/final_V2_test_260115/V2训练集训练emb检索去重后V2测试集结果_20260115_123205.xlsx"
    # output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/final_V2_test_260115/V2训练集训练emb检索去重后V2测试集结果_20260115_123205_result.xlsx"
    # calculate_topk_accuracy(input_file, output_file)

    # input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/final_V1_test_260115/基座emb检索去重后V1测试集结果_20260115_123748.xlsx"
    # output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/final_V1_test_260115/基座emb检索去重后V1测试集结果_20260115_123748_result.xlsx"
    # calculate_topk_accuracy(input_file, output_file)

    # input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/final_V1_test_260115/V1训练集训练emb检索去重后V1测试集结果_20260115_124337.xlsx"
    # output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/final_V1_test_260115/V1训练集训练emb检索去重后V1测试集结果_20260115_124337_result.xlsx"
    # calculate_topk_accuracy(input_file, output_file)

    # input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260120/YOYO任务训练集-结果_20260120_154505.xlsx"
    # output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260120/YOYO任务训练集-结果_20260120_154505.xlsx_result.xlsx"
    # calculate_topk_accuracy(input_file, output_file)

    # input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260120/8_2_test_260120_20260120_162035.xlsx"
    # output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260120/8_2_test_260120_20260120_162035_result.xlsx"
    # calculate_topk_accuracy(input_file, output_file)

    # input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260120/基座emb_8_2_test_260120_20260120_163113.xlsx"
    # output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260120/基座emb_8_2_test_260120_20260120_163113_result_2.xlsx"
    # calculate_topk_accuracy(input_file, output_file)

    # input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260120/基座rerank_test_result.xlsx"
    # output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260120/基座rerank_test_result_topk_result.xlsx"
    # topk_tool_en_names = "reranked_result"
    # calculate_topk_accuracy(input_file, output_file, topk_tool_en_names)

    # input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260121/基座emb_V4测试集_20260120_223923.xlsx"
    # output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260120/基座emb_V4测试集_20260120_223923_result.xlsx"
    # calculate_topk_accuracy(input_file, output_file)

    # input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260121/训练emb_V4测试集_20260120_224234.xlsx"
    # output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260120/训练emb_V4测试集_20260120_224234_result.xlsx"
    # calculate_topk_accuracy(input_file, output_file)

    # input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260121/训练emb_V4测试集_10_20260120_225459.xlsx"
    # output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260121/训练emb_V4测试集_10_20260120_225459_result.xlsx"
    # calculate_topk_accuracy(input_file, output_file)

    # input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260121/训练emb_V4测试集_10_3_20260121_213853.xlsx"
    # output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260121/训练emb_V4测试集_10_3_20260121_213853_result.xlsx"
    # calculate_topk_accuracy(input_file, output_file)

    # input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260121/训练emb_V4测试集_10_3_20260121_213853.xlsx"
    # output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260121/训练emb_V4测试集_10_3_20260121_213853_result_from_hit_position.xlsx"
    # hit_position_column = "命中位置"
    # calculate_topk_accuracy_from_hit_position(input_file,output_file,hit_position_column,max_k=10,hit_not_found_value=0)

    r"""input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练emb_8垂域_20260122_105449.xlsx"
    output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练emb_8垂域_20260122_105449_统计.xlsx"
    hit_position_column = "命中位置"
    calculate_topk_accuracy_from_hit_position(input_file,output_file,hit_position_column,max_k=10,hit_not_found_value=0)

    input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练emb_多轮_20260122_110258.xlsx"
    output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练emb_多轮_20260122_110258_统计.xlsx"
    hit_position_column = "命中位置"
    calculate_topk_accuracy_from_hit_position(input_file,output_file,hit_position_column,max_k=10,hit_not_found_value=0)

    input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练emb_多任务_20260122_110520.xlsx"
    output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练emb_多任务_20260122_110520_统计.xlsx"
    hit_position_column = "命中位置"
    calculate_topk_accuracy_from_hit_position(input_file,output_file,hit_position_column,max_k=10,hit_not_found_value=0)




    input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练rerank_8垂域_20260122_105449_测试结果.xlsx"
    output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练rerank_8垂域_20260122_105449_测试结果_统计.xlsx"
    hit_position_column = "reranked_命中位置"
    calculate_topk_accuracy_from_hit_position(input_file,output_file,hit_position_column,max_k=10,hit_not_found_value=0)

    input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练rerank_多轮_20260122_110258_测试结果.xlsx"
    output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练rerank_多轮_20260122_110258_测试结果_统计.xlsx"
    hit_position_column = "reranked_命中位置"
    calculate_topk_accuracy_from_hit_position(input_file,output_file,hit_position_column,max_k=10,hit_not_found_value=0)

    input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练rerank_多任务_20260122_110520_测试结果.xlsx"
    output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练rerank_多任务_20260122_110520_测试结果_统计.xlsx"
    hit_position_column = "reranked_命中位置"
    calculate_topk_accuracy_from_hit_position(input_file,output_file,hit_position_column,max_k=10,hit_not_found_value=0)"""
    
    




    r"""input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练emb_8垂域_V2_20260122_123749.xlsx"
    output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练emb_8垂域_V2_20260122_123749_统计.xlsx"
    hit_position_column = "命中位置"
    calculate_topk_accuracy_from_hit_position(input_file,output_file,hit_position_column,max_k=10,hit_not_found_value=0)

    input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练emb_多轮_V2_20260122_122948.xlsx"
    output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练emb_多轮_V2_20260122_122948_统计.xlsx"
    hit_position_column = "命中位置"
    calculate_topk_accuracy_from_hit_position(input_file,output_file,hit_position_column,max_k=10,hit_not_found_value=0)

    input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练emb_多任务_V2_20260122_122139.xlsx"
    output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练emb_多任务_V2_20260122_122139_统计.xlsx"
    hit_position_column = "命中位置"
    calculate_topk_accuracy_from_hit_position(input_file,output_file,hit_position_column,max_k=10,hit_not_found_value=0)

    input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练rerank_8垂域_V2_20260122_123749_测试结果.xlsx"
    output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练rerank_8垂域_V2_20260122_123749_测试结果_统计.xlsx"
    hit_position_column = "reranked_命中位置"
    calculate_topk_accuracy_from_hit_position(input_file,output_file,hit_position_column,max_k=10,hit_not_found_value=0)

    input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练rerank_多轮_V2_20260122_122948_测试结果.xlsx"
    output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练rerank_多轮_V2_20260122_122948_测试结果_统计.xlsx"
    hit_position_column = "reranked_命中位置"
    calculate_topk_accuracy_from_hit_position(input_file,output_file,hit_position_column,max_k=10,hit_not_found_value=0)

    input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练rerank_多任务_V2_20260122_122139_测试结果.xlsx"
    output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练rerank_多任务_V2_20260122_122139_测试结果_统计.xlsx"
    hit_position_column = "reranked_命中位置"
    calculate_topk_accuracy_from_hit_position(input_file,output_file,hit_position_column,max_k=10,hit_not_found_value=0)"""




    max_k=20
    input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V3_扩充测试集_top20/训练emb_8垂域_V3_20260122_164137.xlsx"
    output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V3_扩充测试集_top20/训练emb_8垂域_V3_20260122_164137_统计.xlsx"
    hit_position_column = "命中位置"
    calculate_topk_accuracy_from_hit_position(input_file,output_file,hit_position_column,max_k,hit_not_found_value=0)

    input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V3_扩充测试集_top20/训练emb_多轮_V3_20260122_163408.xlsx"
    output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V3_扩充测试集_top20/训练emb_多轮_V3_20260122_163408_统计.xlsx"
    hit_position_column = "命中位置"
    calculate_topk_accuracy_from_hit_position(input_file,output_file,hit_position_column,max_k,hit_not_found_value=0)

    input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V3_扩充测试集_top20/训练emb_多任务_V3_20260122_162442.xlsx"
    output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V3_扩充测试集_top20/训练emb_多任务_V3_20260122_162442_统计.xlsx"
    hit_position_column = "命中位置"
    calculate_topk_accuracy_from_hit_position(input_file,output_file,hit_position_column,max_k,hit_not_found_value=0)

    input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V3_扩充测试集_top20/训练rerank_8垂域_V3_20260122_164137_测试结果.xlsx"
    output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V3_扩充测试集_top20/训练rerank_8垂域_V3_20260122_164137_测试结果_统计.xlsx"
    hit_position_column = "reranked_命中位置"
    calculate_topk_accuracy_from_hit_position(input_file,output_file,hit_position_column,max_k,hit_not_found_value=0)

    input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V3_扩充测试集_top20/训练rerank_多轮_V3_20260122_163408_测试结果.xlsx"
    output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V3_扩充测试集_top20/训练rerank_多轮_V3_20260122_163408_测试结果_统计.xlsx"
    hit_position_column = "reranked_命中位置"
    calculate_topk_accuracy_from_hit_position(input_file,output_file,hit_position_column,max_k,hit_not_found_value=0)

    input_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V3_扩充测试集_top20/训练rerank_多任务_V3_20260122_162442_测试结果.xlsx"
    output_file = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V3_扩充测试集_top20/训练rerank_多任务_V3_20260122_162442_测试结果_统计.xlsx"
    hit_position_column = "reranked_命中位置"
    calculate_topk_accuracy_from_hit_position(input_file,output_file,hit_position_column,max_k,hit_not_found_value=0)








    