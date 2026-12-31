import os
import json
import re
from collections import defaultdict
import pandas as pd

from utils import strip_strings, strip_df_strings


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


def read_jsonl(file_path):
    result = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            data = strip_strings(data)
            result.append(data)
    return result


def get_model_name(path):
    parts = path.split(os.sep)
    if "eval" in parts:
        idx = parts.index("eval")
        return parts[idx - 1]
    return "unknown"


def get_hit(label_20, answer_list):
    # ===== 计算命中位置 =====
    hit_positions = []
    all_hit = True
    for tool in label_20:
        if tool in answer_list:
            hit_positions.append(answer_list.index(tool) + 1)
        else:
            all_hit = False
            break
    if all_hit and hit_positions:
        max_hit_position = max(hit_positions)
    else:
        max_hit_position = 0
    return max_hit_position


def get_multi_thinks_result_excel(input_paths, output_path):
    jsonl_files = {}
    model_names = set()
    for path in input_paths:
        for root, dirs, files in os.walk(path):
            for file in files:
                if file.endswith(".jsonl"):
                    full_path = os.path.join(root, file)
                    model_name = get_model_name(full_path)
                    model_names.add(model_name)
                    if file not in jsonl_files:
                        jsonl_files[file] = []
                    jsonl_files[file].append(full_path)
    model_names = sorted(list(model_names))
    print(f"一共有 {len(jsonl_files)} 个 jsonl 文件（按文件名去重）")
    print(f"一共有 {len(model_names)} 个 模型，分别为：{model_names}")
    for name, paths in jsonl_files.items():
        print(name)
        for p in paths:
            print("   ", p)
    # 读取每个jsonl文件
    name2result = {}
    for name, paths in jsonl_files.items():
        name2result[name] = {}
        for p in paths:
            result = read_jsonl(p)
            model_name = get_model_name(p)
            name2result[name][model_name] = result
    print(name2result["aops_multi_thinks_test_final_260407.jsonl"].keys())
    rows = []
    # 搭建excel框架
    for dataset_name, model_results in name2result.items():
        # 取一个模型作为 reference
        ref_model = list(model_results.keys())[0]
        ref_data = model_results[ref_model]
        for item in ref_data:
            row = {}
            docs = item["docs"]
            docs_len = len(docs)
            # dataset
            row["dataset"] = dataset_name
            # jsonl 字段
            row["qid"] = item["qid"]
            row["user"] = item["user"]
            labels_origin = item["label"]
            row["label_origin"] = labels_origin
            label_20 = []
            for label_origin in labels_origin:
                for doc in docs:
                    if label_origin.strip() == doc["docid"].strip():
                        label_20.append(f"[{doc['rank']}]")
            row["label_20"] = label_20
            # think1 think2
            thinks = item.get("thinks", {})
            think_keys = list(thinks.keys())
            # think1
            think1 = thinks[think_keys[0]]
            m1 = re.search(r"<answer>(.*?)</answer>", think1, re.S)
            think1_answer = m1.group(1).strip()
            think1_answer_list = [think1_num.strip().replace(" ", "") for think1_num in think1_answer.split(">") if
                                  think1_num.strip().replace(" ", "").strip("[]")]
            row["think1"] = think1_answer
            row["think1_hit"] = get_hit(label_20, think1_answer_list)
            # think2
            think2 = thinks[think_keys[1]]
            m2 = re.search(r"<answer>(.*?)</answer>", think2, re.S)
            think2_answer = m2.group(1).strip()
            think2_answer_list = [think2_num.strip().replace(" ", "") for think2_num in think2_answer.split(">") if
                                  think2_num.strip().replace(" ", "").strip("[]")]
            row["think2"] = think2_answer
            row["think2_hit"] = get_hit(label_20, think2_answer_list)
            # 为每个模型补充列（先置空）
            for model in model_names:
                row[f"{model}_response"] = None
                row[f"{model}"] = None
                row[f"{model}_form"] = None
                row[f"{model}_hit"] = None
            row["docs_len"] = docs_len
            rows.append(row)
    # 建立 row 索引，方便快速定位
    row_map = {}
    for row in rows:
        key = (row["dataset"], row["qid"])
        row_map[key] = row
    # 填充每个模型的结果
    for dataset_name, results in name2result.items():
        for model_name, result in results.items():
            for item in result:
                key = (dataset_name, item["qid"])
                if key not in row_map:
                    raise ValueError(f"找不到对应的 row: dataset={dataset_name}, qid={item['qid']}")
                row = row_map[key]
                response = item.get("think", "")
                m = re.search(r"<answer>(.*?)</answer>", response, re.S)
                answer = m.group(1).strip() if m else ""
                try:
                    # 检查 answer 是否正确 [] > [] > [] > []... 不要有其他符号
                    answer_check_list = [x.strip().replace(" ", "") for x in answer.split(">") if
                                         x.strip().replace(" ", "").strip("[]")]
                    for answer_check in answer_check_list:
                        num_check = int(answer_check.strip().strip("[]").strip())
                    count = {}
                    for x in answer_check_list:
                        count[x] = count.get(x, 0) + 1
                    missing = []
                    duplicate = []
                    invalid = []
                    for j in range(1, row["docs_len"] + 1):
                        key = f"[{j}]"
                        if key not in count:
                            missing.append(key)
                        elif count[key] > 1:
                            duplicate.append(key)
                    for k in count:
                        num = int(k.strip("[]").strip())
                        if num < 1 or num > row["docs_len"]:
                            invalid.append(k)
                    if len(answer_check_list) == row["docs_len"] and (not missing and not duplicate and not invalid):
                        answer_form = True
                    else:
                        answer_form = False
                except Exception:
                    answer_form = False

                answer_list = [x.strip().replace(" ", "") for x in answer.split(">") if
                               x.strip().replace(" ", "").strip("[]")]
                row[f"{model_name}_response"] = response
                row[model_name] = answer
                row[f"{model_name}_form"] = answer_form
                row[f"{model_name}_hit"] = get_hit(row["label_20"], answer_list)
    df = pd.DataFrame(rows)
    df = strip_df_strings(df)
    # ===============================
    # 计算 Top‑k accuracy
    # ===============================
    hit_columns = ["think1_hit", "think2_hit"] + [f"{m}_hit" for m in model_names]
    topk_tables = []
    for col in hit_columns:
        if col in df.columns:
            tmp = calculate_topk_accuracy_from_hit_df(df, col, max_k=20)
            # 构造两层表头
            tmp.columns = pd.MultiIndex.from_product([[col], tmp.columns])
            topk_tables.append(tmp)
            # 空列分隔
            spacer = pd.DataFrame({("", ""): [""] * len(tmp)})
            topk_tables.append(spacer)
    topk_sheet = pd.concat(topk_tables, axis=1)
    # ===============================
    # 写入 Excel 两个 sheet
    # ===============================
    with pd.ExcelWriter(output_path) as writer:
        df.to_excel(writer, sheet_name="detail", index=False)
        topk_sheet = topk_sheet.reset_index(drop=True)
        topk_sheet.index = [""] * len(topk_sheet)
        topk_sheet.to_excel(writer, sheet_name="topk_accuracy")
    print("Excel 已保存到:", output_path)


if __name__ == '__main__':
    input_paths = [
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260408\260407_1839\Qwen2.5-7B-Instruct\eval\bright",
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260408\260407_1839\Qwen2.5-7B-Instruct-6k_multi_thinks_sft_5epoch_20260401_223825\eval\bright",
        r"D:\PythonCode\PhoneAgent\0_reasonrank\260408\260407_1839\Qwen2.5-7B-Instruct-6k_multi_thinks_sft_5epoch_20260401_223825-6k_p1p2_multi_thinks_RL_20260403_170655\eval\bright",
    ]
    output_path = r"D:\PythonCode\PhoneAgent\0_reasonrank\260409-2\multi_thinks_result_excel_260409_4.xlsx"
    get_multi_thinks_result_excel(input_paths, output_path)
