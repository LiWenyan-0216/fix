import json
import os
import random

import numpy as np
import pandas as pd

from utils import strip_strings



multi_thinks_system_prompt = "You are RankLLM, an intelligent assistant that ranks passages by their relevance to a given query. You are given:  - a query,  - a list of passages, and  - several reasoning traces produced by other models (each reasoning trace is wrapped in `<think> ... </think>` tags).  Your task is to aggregate these reasoning traces and produce the most reliable ranking of the passages. Internal steps you should follow (do NOT describe these steps in your output):  1. Understand the query and infer the user’s underlying information need.  2. Read all passages and assess how each relates to the query.  3. Analyze the provided `<think>` reasoning traces, internally deciding which parts are useful or flawed.  4. Integrate only the useful parts of the reasoning traces and form your own final reasoning for ranking the passages.  5. Based on this internal reasoning, rank all passages from most to least relevant. Output format requirement: Your output must strictly follow this format: 1. First, output an empty or minimal placeholder reasoning section inside <think>...</think> tags: - Do NOT reveal your detailed reasoning process. - Do NOT explain which parts of the other models’ reasoning you accepted or rejected.  - Keep this section either empty or with a very short generic phrase (e.g., “OK” or “Done”).  2. Then, output the final ranked list of passages inside <answer>...</answer> tags: - The answer must be a reordered list of passage identifiers, from most to least relevant: - Use the exact format: [id] > [id] > ... on a single line, with no extra text or line breaks. Example format:  <think></think><answer>[3] > [7] > [1] > [12] > ...</answer>"

# multi_thinks_instruction:$${PASSAGES_NUM}$$ $${QUERY}$$ $${PASSAGES}$$ / $${REASONS}$$ $${REASON_NUM}$$
multi_thinks_instruction = r"""I will provide a search query, $${PASSAGES_NUM}$$ passages, and $${REASON_NUM}$$ reasoning traces.Each passage is labeled with a numeric identifier 1–$${PASSAGES_NUM}$$, and each reasoning trace is labeled with a letter identifier [A], [B].

Search query: $${QUERY}$$.

Passages:
$${PASSAGES}$$

Reasoning traces:
$${REASONS}$$

Please rank all $${PASSAGES_NUM}$$ passages by their relevance to the given search query, using both the passage content and the $${REASON_NUM}$$ provided reasoning traces. Your output must contain exactly two parts, in this order: 1) A `<think>...</think>` section that is **empty or contains only a very short generic phrase** (e.g., “OK”).  - Do NOT provide any visible reasoning or explanation here. 2) An `<answer>...</answer>` section containing **only one line** with the final ranking of all $${PASSAGES_NUM}$$ passages, in descending order of relevance, using all passage identifiers exactly once. The answer format must be:  `[id] > [id] > ...`  For example:  `<think></think><answer>[6] > [14] > [12] > [7] > [2] > [3] > [4] > [1] > [18] > [17] > [5] > [11] > [8] > [9] > [10] > [15] > [16] > [19] > [20] > [13]</answer>`"""


def get_13k_rl_data(jsonl_path, json_output_path, parquet_output_path):
    # 2. 处理输入的 JSONL 文件
    processed_data = []
    with open(jsonl_path, 'r', encoding='utf-8') as f_in:
        for i, line in enumerate(f_in):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            item = strip_strings(item)
            dataset = item["dataset"]
            old_dataset = item["old_dataset"]
            qid = item["qid"]
            old_qid = item["old_qid"]
            step = item["step"]
            user = item["user"].strip()
            label = item["label"]
            docs_len = item["docs_len"]
            final_num_str = item["final_num_str"]
            docs = item["docs"]
            thinks = item["thinks"]

            real_label = final_num_str
            relevant_docids = label
            initial_list = [doc["docid"] for doc in docs]
            final_num_list = [int(final_num.strip().strip('[]').strip()) for final_num in final_num_str.split(">")]
            final_list = [docs[j - 1]["docid"] for j in final_num_list]
            real_dataset = old_dataset
            data_source = "ranking"
            ability = "ranking"
            reward_model = {"ground_truth": real_label, "style": "rule"}
            extra_info = {
                "final_list": final_list,
                "index": i,
                "initial_list": initial_list,
                "relevant_docids": relevant_docids,
                "split": "train"
            }

            passages_num = len(docs)

            passages = "\n".join([f"[{idx + 1}] {doc['contents']}" for idx, doc in enumerate(docs)])

            # 只保留非空 think
            valid_thinks = []
            for v in thinks.values():
                t = v.get("think", "").strip()
                if t:
                    valid_thinks.append(t)
            # reasoning traces
            # 随机选两个
            reasons_list = []
            selected = random.sample(valid_thinks, 2)
            for i, t in enumerate(selected):
                label = chr(ord("A") + i)
                reasons_list.append(f"[{label}] <think>{t}</think>")
            reasons = "\n".join(reasons_list)
            reasons_num = len(reasons_list)

            instruction = (
                multi_thinks_instruction
                .replace("$${PASSAGES_NUM}$$", str(passages_num))
                .replace("$${REASON_NUM}$$", str(reasons_num))
                .replace("$${QUERY}$$", user)
                .replace("$${PASSAGES}$$", passages)
                .replace("$${REASONS}$$", reasons)
            )
            prompt = [
                {"role": "system", "content": multi_thinks_system_prompt},
                {"role": "user", "content": instruction}
            ]
            processed_data.append({
                "prompt": prompt,
                "label": real_label,
                "initial_list": initial_list,
                "final_list": final_list,
                "relevant_docids": relevant_docids,
                "dataset": real_dataset,
                "data_source": data_source,
                "ability": ability,
                "reward_model": reward_model,
                "extra_info": extra_info
            })
    with open(json_output_path, "w", encoding="utf-8") as f_out:
        for item in processed_data:
            f_out.write(json.dumps(item, ensure_ascii=False) + "\n")
    df = pd.DataFrame(processed_data)
    df.to_parquet(parquet_output_path, index=False)


def split_parquet_dataset(input_path, train_ratio=0.9926, seed=42, train_output=None, eval_output=None):
    df = pd.read_parquet(input_path)

    if train_output is None:
        train_output = input_path.replace(".parquet", "_train.parquet")
    if eval_output is None:
        eval_output = input_path.replace(".parquet", "_eval.parquet")

    np.random.seed(seed)
    indices = np.random.permutation(len(df))

    train_size = int(len(df) * train_ratio)

    train_idx = indices[:train_size]
    eval_idx = indices[train_size:]

    train_df = df.iloc[train_idx]
    eval_df = df.iloc[eval_idx]

    train_df.to_parquet(train_output, index=False)
    eval_df.to_parquet(eval_output, index=False)

    print("total:", len(df))
    print("train:", len(train_df))
    print("eval:", len(eval_df))
    print("train file:", train_output)
    print("eval file:", eval_output)


if __name__ == '__main__':
    # jsonl_path = r"D:\PythonCode\PhoneAgent\0_reasonrank\260326\training_data_all_trans_multi_thinks_normalized_260325.jsonl"
    # json_output_path = r"D:\PythonCode\PhoneAgent\0_reasonrank\260326\output_data_p1\training_data_all_13k_multi_thinks_rl_260326.jsonl"
    # parquet_output_data = r"D:\PythonCode\PhoneAgent\0_reasonrank\260326\output_data_p1\training_data_all_13k_multi_thinks_rl_260326.parquet"
    # get_13k_rl_data(jsonl_path, json_output_path, parquet_output_data)

    split_parquet_dataset(
        input_path=r"D:\PythonCode\PhoneAgent\0_reasonrank\260326\output_data\training_data_all_13k_multi_thinks_rl_260326.parquet",
        train_ratio=0.9926,
        seed=42,
        train_output=r"D:\PythonCode\PhoneAgent\0_reasonrank\260326\output_data\training_data_all_13k_multi_thinks_rl_260326_train.parquet",
        eval_output=r"D:\PythonCode\PhoneAgent\0_reasonrank\260326\output_data\training_data_all_13k_multi_thinks_rl_260326_eval.parquet"
    )