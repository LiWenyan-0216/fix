import os
import json
import pandas as pd
from transformers import AutoTokenizer


def stat_multi_model(jsonl_model_pairs, output_excel):
    writer = pd.ExcelWriter(output_excel, engine="xlsxwriter")
    summary_rows = []
    all_files = set()
    for model_path, jsonl_dir, model_name in jsonl_model_pairs:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        rows = []
        summary = {"模型": model_name}
        for fname in os.listdir(jsonl_dir):
            if not fname.endswith(".jsonl"):
                continue
            file_key = os.path.splitext(fname)[0]
            fpath = os.path.join(jsonl_dir, fname)
            total_tokens = 0
            count = 0
            with open(fpath, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    think_text = data.get("think", "")
                    tokens = tokenizer.encode(think_text, add_special_tokens=False)
                    token_len = len(tokens)
                    rows.append({
                        "jsonl文件名": file_key,
                        "think": think_text,
                        "think_token数": token_len
                    })
                    total_tokens += token_len
                    count += 1
            avg_tokens = total_tokens / count if count > 0 else 0
            summary[file_key] = avg_tokens
            all_files.add(file_key)
        df = pd.DataFrame(rows)
        df.to_excel(writer, sheet_name=model_name, index=False)
        summary_rows.append(summary)
    # summary横表
    columns = ["模型"] + sorted(all_files)
    summary_df = pd.DataFrame(summary_rows)
    summary_df = summary_df.reindex(columns=columns)
    summary_df.to_excel(writer, sheet_name="summary", index=False)
    writer.close()


if __name__ == "__main__":
    jsonl_model_pairs = [
        (
            r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260520_new_ZH/Qwen3-8B-with_nothink_20260426_150957_848_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_20260520_162911/model_hf/checkpoint-750-hf", 
            r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/2node_4567_14B8B测试_250524/0_run_rank_llm_lsh_bright_batch_datas26-2node-4567-100doc_260524_204432_4567测试/Qwen3-8B-with_nothink_20260426_150957_848_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_20260520_162911-750-100doc/eval/bright/JSONL",
            r"8B-mpt-100doc"
        ),
        # (
        #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260428_ZH/Qwen2.5-7B-Instruct-with_20260417_171845_sftandrl-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_20260428_215932-OOM/model/checkpoint-150", 
        #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/四卡7B推理长度测试_0123_0node_2/0_run_rank_llm_lsh_bright_batch_datas25-0node-4567-reasonrank_7B_100doc-4卡512batch_推理长度测试_260522_213724/Qwen2.5-7B-Instruct-with_20260417_171845_sftandrl-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_20260428_215932-150-20doc/eval/bright/JSONL",
        #     r"7B-mpt-20doc-1"
        # ),
        # (
        #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260428_ZH/Qwen2.5-7B-Instruct-with_20260417_171845_sftandrl-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_20260428_215932-OOM/model/checkpoint-150", 
        #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/四卡7B推理长度测试_0123_0node_2/0_run_rank_llm_lsh_bright_batch_datas25-0node-0123-reasonrank_7B_100doc-4卡512batch_推理长度测试_260522_194504/Qwen2.5-7B-Instruct-with_20260417_171845_sftandrl-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_20260428_215932-150-20doc/eval/bright/JSONL",
        #     r"7B-mpt-20doc-2"
        # ),
        # (
        #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260428_ZH/Qwen2.5-7B-Instruct-with_20260417_171845_sftandrl-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_20260428_215932-OOM/model/checkpoint-150", 
        #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/四卡7B推理长度测试_0123_0node_2/0_run_rank_llm_lsh_bright_batch_datas25-0node-0123-reasonrank_7B_100doc-4卡512batch_推理长度测试_260522_194504/Qwen2.5-7B-Instruct-with_20260417_171845_sftandrl-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_20260428_215932-150-100doc/eval/bright/JSONL",
        #     r"7B-mpt-100doc"
        # ),
        # (
        #     r"/opt/nas/s/cloud-llm/lwy/history/trained_models/lwy_20260316_ZH/Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927_RL/model/checkpoint-420", 
        #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/四卡7B推理长度测试_4567_0node_2/0_run_rank_llm_lsh_bright_batch_datas25-0node-4567-reasonrank_7B_20doc-4卡512batch_推理长度测试_260522_194515/Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927_RL-420-100doc/eval/bright/JSONL",
        #     r"7B-原版提示词-100doc"
        # ),
        # (
        #     r"/opt/nas/s/cloud-llm/lwy/history/trained_models/lwy_20260316_ZH/Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927_RL/model/checkpoint-420", 
        #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/四卡7B推理长度测试_4567_0node_2/0_run_rank_llm_lsh_bright_batch_datas25-0node-4567-reasonrank_7B_20doc-4卡512batch_推理长度测试_260522_194515/Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927_RL-420-20doc/eval/bright/JSONL",
        #     r"7B-原版提示词-20doc"
        # )
    ]
    output_excel = "/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260523/think_token_detail.xlsx"
    stat_multi_model(jsonl_model_pairs, output_excel)