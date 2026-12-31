import os
import json
import pandas as pd
import pyarrow.ipc as ipc
import pyarrow as pa
import numpy as np
from collections import defaultdict
from utils import strip_df_strings
import ast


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


def convert_all_arrow_to_excel(folder_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for file in os.listdir(folder_path):
        if file.endswith(".arrow"):
            arrow_path = os.path.join(folder_path, file)
            excel_name = file.replace(".arrow", ".xlsx")
            excel_path = os.path.join(output_dir, excel_name)
            with pa.memory_map(arrow_path, "r") as source:
                reader = ipc.RecordBatchStreamReader(source)
                table = reader.read_all()
            df = table.to_pandas()
            # 处理 list / numpy array，保证完整输出
            for col in df.columns:
                df[col] = df[col].apply(
                    lambda x: json.dumps(x.tolist(), ensure_ascii=False)
                    if isinstance(x, np.ndarray)
                    else json.dumps(x, ensure_ascii=False)
                    if isinstance(x, (list, tuple))
                    else x
                )
            df.to_excel(excel_path, index=False)
            print("已转换:", excel_path)


def build_output_excel(data_path, mid_result_path, output_path):
    writer = pd.ExcelWriter(output_path, engine="xlsxwriter")
    excel_files = [f for f in os.listdir(data_path) if f.endswith(".xlsx")]
    for excel_file in excel_files:
        # 提取 XXX
        name = excel_file.replace("bright-", "").replace(".xlsx", "").strip()
        txt_file = os.path.join(mid_result_path, f"{name}.txt")
        if not os.path.exists(txt_file):
            print(f"skip {excel_file}, txt not found")
            continue
        excel_path = os.path.join(data_path, excel_file)
        df = pd.read_excel(excel_path)
        df = strip_df_strings(df)
        # 读取TREC文件
        trec_dict = defaultdict(list)

        with open(txt_file, "r") as f:
            for line in f:
                # 0 Q0 tax_evasion/taxevasion_14.txt 1 0.540609 reasonir
                parts = [i.strip() for i in line.strip().split()]
                if len(parts) < 6:
                    print(f"{name} TREC格式文件解析出现错误：{line}")
                    continue
                query_id = parts[0]
                doc_id = parts[2]
                rank = int(parts[3])
                score = float(parts[4])
                trec_dict[query_id].append((rank, doc_id, score))
        rows = []

        for _, row in df.iterrows():
            qid = str(row["id"])
            query = row["query"]
            gold_ids = [str(i) for i in ast.literal_eval(row["gold_ids"])]
            docs = trec_dict.get(qid, [])
            # 按 rank 排序
            docs = sorted(docs, key=lambda x: x[0])
            doc_ids = [str(d[1]) for d in docs]
            doc_scores = [d[2] for d in docs]
            # ===== 计算 rerank 后的命中位置（完全覆盖 GT） =====
            hit_positions = []
            all_hit = True
            for gold_id in gold_ids:
                if gold_id in doc_ids:
                    hit_positions.append(doc_ids.index(gold_id) + 1)
                else:
                    all_hit = False
                    break
            if all_hit and hit_positions:
                hit_pos = max(hit_positions)
            else:
                hit_pos = 0
            rows.append({"id": qid,"query": query,"gold_ids": gold_ids,"doc_ids": doc_ids,"doc_scores": doc_scores,"命中位置":hit_pos})
        result_df = pd.DataFrame(rows)
        topk_df=calculate_topk_accuracy_from_hit_df(result_df, "命中位置", max_k=100, hit_not_found_value=0)
        sheet_name = name[:31]  # excel sheet名限制31字符

        result_df.to_excel(writer, sheet_name=sheet_name, index=False, startcol=0)

        start_col = len(result_df.columns) + 2
        topk_df.to_excel(writer,sheet_name=sheet_name,index=False,startcol=start_col)
        print(f"processed {excel_file}")
    writer.close()


def convert_obj(obj):
    """递归转换所有不能被json序列化的类型"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    elif isinstance(obj, (np.float64, np.float32, np.float16)):
        return float(obj)
    elif isinstance(obj, dict):
        return {k: convert_obj(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_obj(v) for v in obj]
    else:
        return obj


def parquet_to_jsonl(parquet_path, jsonl_path):
    df = pd.read_parquet(parquet_path)
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for record in df.to_dict(orient="records"):
            record = convert_obj(record)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    arrow_folder = "/opt/nas/p/liwenyan/0_BRIGHT/cache/xlangai___bright/examples/0.0.0/3066d29c9651a576c8aba4832d249807b181ecae"
    output_folder = "/opt/nas/p/liwenyan/0_BRIGHT/cache/xlangai___bright/xlangai_bright_output"
    convert_all_arrow_to_excel(arrow_folder, output_folder)

    # parquet_file = "/opt/nas/p/liwenyan/0_ReasonRank/data/reasonrank_data_rl/val.parquet"
    # jsonl_file = "/opt/nas/p/liwenyan/0_ReasonRank/data/reasonrank_data_rl/val.jsonl"
    # parquet_to_jsonl(parquet_file, jsonl_file)

    # arrow_folder = "/opt/nas/p/liwenyan/0_ReasonRank/data/bright/xlangai___bright/examples/0.0.0/3066d29c9651a576c8aba4832d249807b181ecae"
    # output_folder = "/opt/nas/p/liwenyan/0_ReasonRank/data/bright/xlangai_bright_output"
    # convert_all_arrow_to_excel(arrow_folder, output_folder)

    # data_path="/opt/nas/p/liwenyan/0_ReasonRank/data/bright/xlangai_bright_output"
    # mid_result_path="/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260310_ZH/eval"
    # output_path="/opt/nas/p/liwenyan/0_ReasonRank/output_data/260316/Qwen3-8B-base-RL/result6.xlsx"
    # build_output_excel(data_path, mid_result_path, output_path)