import json
import numpy as np
from transformers import AutoTokenizer
from tqdm import tqdm
import pandas as pd


def analyze_length_distribution_rl_parquet(parquet_path, model_path):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    df = pd.read_parquet(parquet_path)
    prompt_lens = []
    response_lens = []
    total_lens = []
    for row in tqdm(df.to_dict("records")):
        messages = row.get("prompt", [])
        response = row.get("output", "")
        # 拼接prompt
        prompt_text = ""
        for m in messages:
            role = m.get("role", "")
            content = m.get("content", "")
            prompt_text += f"{role}: {content}\n"
        # tokenize
        prompt_tokens = tokenizer(
            prompt_text,
            add_special_tokens=False
        )["input_ids"]
        response_tokens = tokenizer(
            response,
            add_special_tokens=False
        )["input_ids"]
        prompt_len = len(prompt_tokens)
        response_len = len(response_tokens)
        total_len = prompt_len + response_len
        prompt_lens.append(prompt_len)
        response_lens.append(response_len)
        total_lens.append(total_len)
    def print_stats(name, arr):
        arr = np.array(arr)
        print(f"\n{name} length stats:")
        print(f"mean: {arr.mean():.1f}")
        print(f"p50: {np.percentile(arr,50):.0f}")
        print(f"p90: {np.percentile(arr,90):.0f}")
        print(f"p95: {np.percentile(arr,95):.0f}")
        print(f"p99: {np.percentile(arr,99):.0f}")
        print(f"max: {arr.max()}")
    print_stats("Prompt", prompt_lens)
    print_stats("Response", response_lens)
    print_stats("Total", total_lens)


def analyze_length_distribution_rl(jsonl_path, model_path):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    prompt_lens = []
    response_lens = []
    total_lens = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in tqdm(f):
            data = json.loads(line)
            messages = data.get("prompt", [])
            response = data.get("output", "")
            # 拼接prompt
            prompt_text = ""
            for m in messages:
                role = m.get("role", "")
                content = m.get("content", "")
                prompt_text += f"{role}: {content}\n"
            # tokenize
            prompt_tokens = tokenizer(
                prompt_text,
                add_special_tokens=False
            )["input_ids"]
            response_tokens = tokenizer(
                response,
                add_special_tokens=False
            )["input_ids"]
            prompt_len = len(prompt_tokens)
            response_len = len(response_tokens)
            total_len = prompt_len + response_len
            prompt_lens.append(prompt_len)
            response_lens.append(response_len)
            total_lens.append(total_len)
    def print_stats(name, arr):
        arr = np.array(arr)
        print(f"\n{name} length stats:")
        print(f"mean: {arr.mean():.1f}")
        print(f"p10: {np.percentile(arr,10):.0f}")
        print(f"p20: {np.percentile(arr,20):.0f}")
        print(f"p30: {np.percentile(arr,30):.0f}")
        print(f"p50: {np.percentile(arr,50):.0f}")
        print(f"p80: {np.percentile(arr,80):.0f}")
        print(f"p90: {np.percentile(arr,90):.0f}")
        print(f"p95: {np.percentile(arr,95):.0f}")
        print(f"p99: {np.percentile(arr,99):.0f}")
        print(f"max: {arr.max()}")
    print_stats("Prompt", prompt_lens)
    print_stats("Response", response_lens)
    print_stats("Total", total_lens)


def analyze_length_distribution(jsonl_path, model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    prompt_lens = []
    response_lens = []
    total_lens = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in tqdm(f):
            data = json.loads(line)
            system = data.get("system", "")
            instruction = data.get("instruction", "")
            output = data.get("output", "")
            prompt_text = system + instruction
            prompt_tokens = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            response_tokens = tokenizer(output, add_special_tokens=False)["input_ids"]
            prompt_len = len(prompt_tokens)
            response_len = len(response_tokens)
            total_len = prompt_len + response_len
            prompt_lens.append(prompt_len)
            response_lens.append(response_len)
            total_lens.append(total_len)
    def print_stats(name, arr):
        arr = np.array(arr)
        print(f"\n{name} length stats:")
        print(f"mean: {arr.mean():.1f}")
        print(f"p50: {np.percentile(arr,50):.0f}")
        print(f"p90: {np.percentile(arr,90):.0f}")
        print(f"p95: {np.percentile(arr,95):.0f}")
        print(f"p99: {np.percentile(arr,99):.0f}")
        print(f"max: {arr.max()}")
    print_stats("Prompt", prompt_lens)
    print_stats("Response", response_lens)
    print_stats("Total", total_lens)


def analyze_length_distribution_v2(jsonl_path, model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    prompt_lens = []
    response_lens = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in tqdm(f):
            data = json.loads(line)
            system = data.get("system", "")
            instruction = data.get("instruction", "")
            output = data.get("output", "")
            prompt_text = system + instruction
            prompt_tokens = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            response_tokens = tokenizer(output, add_special_tokens=False)["input_ids"]
            prompt_lens.append(len(prompt_tokens))
            response_lens.append(len(response_tokens))
    def print_stats(name, arr):
        arr = np.array(arr)
        print(f"\n{name} length stats:")
        print(f"mean: {arr.mean():.1f}")
        print(f"p50: {np.percentile(arr,50):.0f}")
        print(f"p90: {np.percentile(arr,90):.0f}")
        print(f"p95: {np.percentile(arr,95):.0f}")
        print(f"p99: {np.percentile(arr,99):.0f}")
        print(f"max: {arr.max()}")
    print_stats("Prompt", prompt_lens)
    print_stats("Response", response_lens)


def analyze_length_distribution_json(json_path, model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    prompt_lens = []
    response_lens = []
    total_lens = []
    with open(json_path, "r", encoding="utf-8") as f:
        data_list = json.load(f)
    for data in tqdm(data_list):
        system = data.get("system", "")
        instruction = data.get("instruction", "")
        output = data.get("output", "")
        prompt_text = system + instruction
        prompt_tokens = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        response_tokens = tokenizer(output, add_special_tokens=False)["input_ids"]
        prompt_len = len(prompt_tokens)
        response_len = len(response_tokens)
        total_len = prompt_len + response_len
        prompt_lens.append(prompt_len)
        response_lens.append(response_len)
        total_lens.append(total_len)
    def print_stats(name, arr):
        arr = np.array(arr)
        print(f"\n{name} length stats:")
        print(f"mean: {arr.mean():.1f}")
        print(f"p10: {np.percentile(arr,10):.0f}")
        print(f"p20: {np.percentile(arr,20):.0f}")
        print(f"p30: {np.percentile(arr,30):.0f}")
        print(f"p40: {np.percentile(arr,40):.0f}")
        print(f"p50: {np.percentile(arr,50):.0f}")
        print(f"p80: {np.percentile(arr,80):.0f}")
        print(f"p90: {np.percentile(arr,90):.0f}")
        print(f"p95: {np.percentile(arr,95):.0f}")
        print(f"p99: {np.percentile(arr,99):.0f}")
        print(f"max: {arr.max()}")
    print_stats("Prompt", prompt_lens)
    print_stats("Response", response_lens)
    print_stats("Total", total_lens)


def analyze_length_distribution_json_v2(json_path, model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    prompt_lens = []
    response_lens = []
    total_lens = []
    with open(json_path, "r", encoding="utf-8") as f:
        data_list = json.load(f)
    for data in tqdm(data_list):
        system = data.get("system", "")
        instruction = data.get("instruction", "")
        output = data.get("output", "")
        prompt_text = system + instruction
        prompt_tokens = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        response_tokens = tokenizer(output, add_special_tokens=False)["input_ids"]
        prompt_len = len(prompt_tokens)
        response_len = len(response_tokens)
        total_len = prompt_len + response_len
        prompt_lens.append(prompt_len)
        response_lens.append(response_len)
        total_lens.append(total_len)
    def print_stats(name, arr):
        arr = np.array(arr)
        print(f"\n{name} length stats:")
        print(f"mean: {arr.mean():.1f}")
        print(f"p10: {np.percentile(arr,10):.0f}")
        print(f"p20: {np.percentile(arr,20):.0f}")
        print(f"p30: {np.percentile(arr,30):.0f}")
        print(f"p40: {np.percentile(arr,40):.0f}")
        print(f"p50: {np.percentile(arr,50):.0f}")
        print(f"p80: {np.percentile(arr,80):.0f}")
        print(f"p90: {np.percentile(arr,90):.0f}")
        print(f"p95: {np.percentile(arr,95):.0f}")
        print(f"p99: {np.percentile(arr,99):.0f}")
        print(f"max: {arr.max()}")
    print_stats("Prompt", prompt_lens)
    print_stats("Response", response_lens)


if __name__ == "__main__":
    model_path = r"/opt/nas/s/cloud-llm/lwy/0_ToolBench/model/Qwen3-4B-2"
    analyze_length_distribution_json(
        r"/opt/nas/s/cloud-llm/lwy/0_ToolOmni/data/260605/train_toolomni_sft_260605_2037.json", 
        model_path
    )

    # model_path = r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    # analyze_length_distribution_rl(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260422/rl/train-00000-of-00001_no_ground_truth_rl.jsonl", 
    #     model_path
    # )
    # analyze_length_distribution_rl(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260422/rl/train-00000-of-00001_with_ground_truth_rl.jsonl", 
    #     model_path
    # )

    # analyze_length_distribution_rl(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260416-2/tfrank_p1p2_multi_perspective_thinks_rl_data_260416.jsonl", 
    #     model_path
    # )

    # analyze_length_distribution_json(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260413/output_data/reasonrank_sft_multi_perspective_thinks_260413.json", 
    #     model_path
    # )
    # print("==================================================================================================")
    # analyze_length_distribution_json(
    #      r"/opt/nas/p/liwenyan/0_ReasonRank/data/260413/output_data/tfrank_sft_multi_perspective_thinks_260413.json", 
    #     model_path
    # ) 
    # print("==================================================================================================")
    # analyze_length_distribution_json_v2(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260413/output_data/reasonrank_sft_multi_perspective_thinks_260413.json", 
    #     model_path
    # )
    # print("==================================================================================================")
    # analyze_length_distribution_json_v2(
    #      r"/opt/nas/p/liwenyan/0_ReasonRank/data/260413/output_data/tfrank_sft_multi_perspective_thinks_260413.json", 
    #     model_path
    # )    
    # print("==================================================================================================")
    # analyze_length_distribution_json(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260401-2/merge/output_data/reasonrank_sft-data_multi_thinks_sft_260401.json", 
    #     model_path
    # )
    # print("==================================================================================================")
    # analyze_length_distribution_json(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260407-4/train_tfrank_p1p2_multi_thinks_sft_260407.json", 
    #     model_path
    # )


    # r"/opt/nas/p/liwenyan/0_ReasonRank/data/260410/final/reasonrank_sft_data_multi_thinks_final_think_DS_260410_sft.jsonl"
    # r"/opt/nas/p/liwenyan/0_ReasonRank/data/260410/final/tfrank_build_p1p2_multi_thinks_final_think_DS_260410_sft.jsonl"
    # model_path = r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    # analyze_length_distribution_json_v2(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260410/final/reasonrank_sft_data_multi_thinks_final_think_DS_260410_sft.json", 
    #     model_path
    # )
    # print("==================================================================================================")
    # analyze_length_distribution_json_v2(
    #      r"/opt/nas/p/liwenyan/0_ReasonRank/data/260410/final/tfrank_build_p1p2_multi_thinks_final_think_DS_260410_sft.json", 
    #     model_path
    # )    
    # print("==================================================================================================")
    # analyze_length_distribution_json(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260401-2/merge/output_data/reasonrank_sft-data_multi_thinks_sft_260401.json", 
    #     model_path
    # )
    # print("==================================================================================================")
    # analyze_length_distribution_json(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260407-4/train_tfrank_p1p2_multi_thinks_sft_260407.json", 
    #     model_path
    # )

    # analyze_length_distribution_json(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260407-2/merge_thinks/tfrank_build_p1p2_multi_thinks_sft_260407.json", 
    #     model_path
    # )
    # print("==================================================================================================")
    # analyze_length_distribution_json(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260401-2/merge/output_data/reasonrank_sft-data_multi_thinks_sft_260401.json", 
    #     model_path
    # )
    # analyze_length_distribution_rl(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260407-2/merge_thinks/tfrank_build_p1p2_multi_thinks_rl_260407.jsonl", 
    #     model_path
    # )
    # print("==================================================================================================")
    # analyze_length_distribution_rl(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260403/train/train_p1p2_multi_thinks_rl_260403.jsonl", 
    #     model_path
    # )

    # analyze_length_distribution_json(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/reasonrank_data_sft/reasonrank_sft-data.json", 
    #     model_path
    # )
    # print("==================================================================================================")
    # analyze_length_distribution_json(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260401/final/reasonrank_sft-data_p2_DeepSeek_V3_final.json", 
    #     model_path
    # )
    # print("==================================================================================================")
    # analyze_length_distribution_json(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260401/final/reasonrank_sft-data_p1_DeepSeek_V3_final.json", 
    #     model_path
    # )

    # analyze_length_distribution_rl(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260403/train/train_p1p2_multi_thinks_rl_260403.jsonl", 
    #     r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    # )
    # print("==================================================================================================")
    # analyze_length_distribution_rl(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/reasonrank_data_rl/train.jsonl", 
    #     r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    # )

    # analyze_length_distribution_json(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260402-2/reasonrank_sft-data_7B_8B_DS_multi_thinks_sft_260401.json", 
    #     r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    # )
    # print("===============================================================================================================")
    # analyze_length_distribution_json(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260401-2/merge/output_data/reasonrank_sft-data_multi_thinks_sft_260401.json", 
    #     r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    # )
    # print("==================================================================================================")
    # analyze_length_distribution_json(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/reasonrank_data_sft/reasonrank_sft-data.json", 
    #     r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    # )
    # print("==================================================================================================")
    # analyze_length_distribution_json(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260401/final/reasonrank_sft-data_p1_DeepSeek_V3_final.json", 
    #     r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    # )
    # print("==================================================================================================")
    # analyze_length_distribution_json(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260401/final/reasonrank_sft-data_p2_DeepSeek_V3_final.json", 
    #     r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    # )

    # analyze_length_distribution_rl_parquet(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260318/output_data/training_data_all_trans_test.parquet", 
    #     r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    # )
    # analyze_length_distribution_rl_parquet(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260326/output_data/training_data_all_13k_multi_thinks_rl_260326_eval.parquet", 
    #     r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    # )
    
    # analyze_length_distribution_rl_parquet(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260318/split/training_data_all_trans_train_le_p90.parquet", 
    #     r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    # )
    # analyze_length_distribution_rl_parquet(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260326/split/training_data_all_13k_multi_thinks_rl_260326_train_le_p90.parquet", 
    #     r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    # )



    # analyze_length_distribution_rl(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/reasonrank_data_rl/train.jsonl", 
    #     r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    # )
    # print("==================================================================================================")
    # analyze_length_distribution_rl(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260326/output_data/training_data_all_13k_multi_thinks_rl_260326.jsonl", 
    #     r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    # )
    # print("==================================================================================================")
    # analyze_length_distribution_rl(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/data/260318/output_data/training_data_all_trans.jsonl", 
    #     r"/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    # )

    # analyze_length_distribution_json(
    #     json_path="/opt/nas/p/liwenyan/0_ReasonRank/data/reasonrank_data_sft/reasonrank_sft-data.json",
    #     model_path="/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    # )
    # print("==================================================================================================")
    # analyze_length_distribution_json(
    #     json_path="/opt/nas/p/liwenyan/0_ReasonRank/data/260325/output_data/training_data_all_trans_multi_thinks_sft_260325.json",
    #     model_path="/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    # )
    # print("==================================================================================================")
    # analyze_length_distribution_json(
    #     json_path="/opt/nas/p/liwenyan/0_ReasonRank/data/260325-2/training_data_all_13k_sft_260325.json",
    #     model_path="/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    # )
