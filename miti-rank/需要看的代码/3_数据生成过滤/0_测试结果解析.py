import os
import re
import ast
import pandas as pd


def natural_key(s):
    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r'(\d+)', str(s))
    ]


def collect_ndcg10_to_excel(root_path, output_file="result.xlsx"):
    datasets = [
        "economics",
        "earth_science",
        "robotics",
        "biology",
        "psychology",
        "stackoverflow",
        "sustainable_living",
        "leetcode",
        "pony",
        "aops",
        "theoremqa_questions",
        "theoremqa_theorems"
    ]
    results = []
    for model in os.listdir(root_path):
        model_path = os.path.join(root_path, model, "log", "log_bright.log")
        if not os.path.exists(model_path):
            continue
        row = {"Models": model}
        with open(model_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        i = 0
        while i < len(lines):
            line = lines[i]
            match = re.search(r"#+\s*(.*?)\s*#+", line)
            if match:
                data_name = match.group(1).strip()
                if i + 1 < len(lines):
                    try:
                        metric_dict = ast.literal_eval(lines[i + 1].strip())
                        ndcg10 = metric_dict.get("NDCG@10", "")
                        row[data_name] = ndcg10
                    except:
                        pass
                i += 2
            else:
                i += 1
        results.append(row)
    df = pd.DataFrame(results)
    for d in datasets:
        if d not in df.columns:
            df[d] = None
    df = df[["Models"] + datasets]
    df["Avg"] = df[datasets].astype(float).mean(axis=1)
    df = df.sort_values(by="Models", key=lambda x: x.map(natural_key))
    df.to_excel(output_file, index=False)


if __name__ == "__main__":
    collect_ndcg10_to_excel(
        r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/2node_0123_32B14B8B测试_250525/0_run_rank_llm_lsh_bright_batch_datas27-2node-0123-100doc_260526_005118_0123测试",
        output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260526/0_run_rank_llm_lsh_bright_batch_datas27-2node-0123-100doc_260526_005118_0123测试.xlsx"
    )

    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/2node_0123_14B8B测试_250524/0_run_rank_llm_lsh_bright_batch_datas26-2node-0123-100doc_260524_204227_0123测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260525/0_run_rank_llm_lsh_bright_batch_datas26-2node-0123-100doc_260524_204227_0123测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/2node_4567_14B8B测试_250524/0_run_rank_llm_lsh_bright_batch_datas26-2node-4567-100doc_260524_204432_4567测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260525/0_run_rank_llm_lsh_bright_batch_datas26-2node-4567-100doc_260524_204432_4567测试.xlsx"
    # )

    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/2node_0123_qw3p5_4B9B测试/0_run_rank_llm_lsh_bright_batch_datas_2node_qwen3p5_4B_9B_0123_100doc3_260523_155557_4B9B测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260524/0_run_rank_llm_lsh_bright_batch_datas_2node_qwen3p5_4B_9B_0123_100doc3_260523_155557_4B9B测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/2node_4567_qw3p5_4B9B测试/0_run_rank_llm_lsh_bright_batch_datas_2node_qwen3p5_4B_9B_4567_100doc4_260523_155657_4B9B测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260524/0_run_rank_llm_lsh_bright_batch_datas_2node_qwen3p5_4B_9B_4567_100doc4_260523_155657_4B9B测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/2node_4567_qw3p5_4B9B测试/0_run_rank_llm_lsh_bright_batch_datas_2node_qwen3p5_4B_9B_4567_100doc4_260522_172044_4B9B测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260523/0_run_rank_llm_lsh_bright_batch_datas_2node_qwen3p5_4B_9B_4567_100doc4_260522_172044_4B9B测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/2node_0123_qw3p5_4B9B测试/0_run_rank_llm_lsh_bright_batch_datas_2node_qwen3p5_4B_9B_0123_100doc3_260522_125935_4B9B测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260523/0_run_rank_llm_lsh_bright_batch_datas_2node_qwen3p5_4B_9B_0123_100doc3_260522_125935_4B9B测试.xlsx"
    # )

    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/2node_0123_14B8B测试/0_run_rank_llm_lsh_bright_batch_datas23-2node-0123-100doc_260521_153059_0123测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260522/0_run_rank_llm_lsh_bright_batch_datas23-2node-0123-100doc_260521_153059_0123测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/2node_0123_14B8B测试/0_run_rank_llm_lsh_bright_batch_datas23-2node-0123-100doc_260521_211904_0123测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260522/0_run_rank_llm_lsh_bright_batch_datas23-2node-0123-100doc_260521_211904_0123测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/2node_4567_14B8B测试/0_run_rank_llm_lsh_bright_batch_datas23-2node-4567-100doc_260521_153100_4567测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260522/0_run_rank_llm_lsh_bright_batch_datas23-2node-4567-100doc_260521_153100_4567测试.xlsx"
    # )

    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/2node_0123_14B8B测试/0_run_rank_llm_lsh_bright_batch_datas23-2node-0123-100doc_260521_153059_0123测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260521/0_run_rank_llm_lsh_bright_batch_datas23-2node-0123-100doc_260521_153059_0123测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/2node_4567_14B8B测试/0_run_rank_llm_lsh_bright_batch_datas23-2node-4567-100doc_260521_153100_4567测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260521/0_run_rank_llm_lsh_bright_batch_datas23-2node-4567-100doc_260521_153100_4567测试.xlsx"
    # )


    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/14B8B测试/0_run_rank_llm_lsh_bright_batch_datas22-1node-0123-100doc_260520_095144_0123测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260521/0_run_rank_llm_lsh_bright_batch_datas22-1node-0123-100doc_260520_095144_0123测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/14B8B测试/0_run_rank_llm_lsh_bright_batch_datas22-1node-0123-100doc_260520_164625_0123测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260521/0_run_rank_llm_lsh_bright_batch_datas22-1node-0123-100doc_260520_164625_0123测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_merged_20260518_ZH/Qwen3-32B-lora-6k_multi_perspective_thinks_sft_7epoch_withthink_20260517_024514_merged_20260518_162854/0_run_rank_llm_lsh_bright_batch_datas21-reasonrank_new_3-2345-100doc_260519_174207_2345测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260521/0_run_rank_llm_lsh_bright_batch_datas21-reasonrank_new_3-2345-100doc_260519_174207_2345测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_merged_20260518_ZH/Qwen3-32B-lora-6k_multi_perspective_thinks_sft_7epoch_withthink_20260517_024514_merged_20260518_162854/0_run_rank_llm_lsh_bright_batch_datas21-reasonrank_new_3-2345-100doc_260520_164601_2345测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260521/0_run_rank_llm_lsh_bright_batch_datas21-reasonrank_new_3-2345-100doc_260520_164601_2345测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_merged_20260518_ZH/Qwen3-32B-lora-6k_multi_perspective_thinks_sft_7epoch_nothink_20260515_215824_merged_20260518_155429/0_run_rank_llm_lsh_bright_batch_datas21-reasonrank_new_3-0167-100doc_260518_191915_0167测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260521/0_run_rank_llm_lsh_bright_batch_datas21-reasonrank_new_3-0167-100doc_260518_191915_0167测试.xlsx"
    # )


    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/ReasonIR召回_改写query重排/0_run_rank_llm_lsh_bright_batch_datas22-7B-4567-100doc_260520_221751_4567测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260521/0_run_rank_llm_lsh_bright_batch_datas22-7B-4567-100doc_260520_221751_4567测试.xlsx"
    # )

    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/ReasonIR召回_改写query重排/0_run_rank_llm_lsh_bright_batch_datas22-7B-4567-100doc_260519_224208_4567测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260520/0_run_rank_llm_lsh_bright_batch_datas22-7B-4567-100doc_260519_224208_4567测试.xlsx"
    # )

    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260514_ZH/Qwen3-4B-Instruct-2507-with_20260509_220344_848_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_20260514_154028/0_run_rank_llm_lsh_bright_batch_datas21-reasonrank-2345-100doc_260518_171152_2345测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260520/0_run_rank_llm_lsh_bright_batch_datas21-reasonrank-2345-100doc_260518_171152_2345测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_merged_20260518_ZH/Qwen3-32B-lora-6k_multi_perspective_thinks_sft_7epoch_nothink_20260515_215824_merged_20260518_155429/0_run_rank_llm_lsh_bright_batch_datas21-reasonrank_new_3-0167-100doc_260518_191915_0167测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260520/0_run_rank_llm_lsh_bright_batch_datas21-reasonrank_new_3-0167-100doc_260518_191915_0167测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_merged_20260518_ZH/Qwen3-32B-lora-6k_multi_perspective_thinks_sft_7epoch_withthink_20260517_024514_merged_20260518_162854/0_run_rank_llm_lsh_bright_batch_datas21-reasonrank_new_3-2345-100doc_260519_174207_2345测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260520/0_run_rank_llm_lsh_bright_batch_datas21-reasonrank_new_3-2345-100doc_260519_174207_2345测试.xlsx"
    # )

    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260514_ZH/Qwen3-4B-Instruct-2507-with_20260509_220344_848_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_20260514_154028/0_run_rank_llm_lsh_bright_batch_datas21-reasonrank-2345-100doc_260518_171152_2345测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260519/0_run_rank_llm_lsh_bright_batch_datas21-reasonrank-2345-100doc_260518_171152_2345测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_merged_20260518_ZH/Qwen3-32B-lora-6k_multi_perspective_thinks_sft_7epoch_nothink_20260515_215824_merged_20260518_155429/0_run_rank_llm_lsh_bright_batch_datas21-reasonrank_new_3-0167-100doc_260518_191915_0167测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260519/0_run_rank_llm_lsh_bright_batch_datas21-reasonrank_new_3-0167-100doc_260518_191915_0167测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_merged_20260518_ZH/Qwen3-32B-lora-6k_multi_perspective_thinks_sft_7epoch_withthink_20260517_024514_merged_20260518_162854/0_run_rank_llm_lsh_bright_batch_datas21-reasonrank_new_3-2345-100doc_260518_211024_2345测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260519/0_run_rank_llm_lsh_bright_batch_datas21-reasonrank_new_3-2345-100doc_260518_211024_2345测试.xlsx"
    # )

    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/BM召回改写uery_重排改写query/0_run_rank_llm_lsh_bright_batch_datas19-7B-0167-100doc_260518_145229_0167测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260518/0_run_rank_llm_lsh_bright_batch_datas19-7B-0167-100doc_260518_145229_0167测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260514_ZH/Qwen3-4B-Instruct-2507-with_nothink_20260510_190125_1060_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_20260514_230841/0_run_rank_llm_lsh_bright_batch_datas19-4B-0167-100doc-nothink_260515_161451_0167测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260518/0_run_rank_llm_lsh_bright_batch_datas19-4B-0167-100doc-nothink_260515_161451_0167测试.xlsx"
    # )

    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260514_ZH/Qwen3-4B-Instruct-2507-with_20260509_220344_848_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_20260514_154028/0_run_rank_llm_lsh_bright_batch_datas19-4B-2345-100doc_260515_192256_2345测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260518/0_run_rank_llm_lsh_bright_batch_datas19-4B-2345-100doc_260515_192256_2345测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260514_ZH/Qwen3-4B-Instruct-2507-with_nothink_20260510_190125_1060_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_20260514_230841/0_run_rank_llm_lsh_bright_batch_datas19-4B-0167-100doc-nothink_260515_161451_0167测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260518/0_run_rank_llm_lsh_bright_batch_datas19-4B-0167-100doc-nothink_260515_161451_0167测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260514_ZH/Qwen3-4B-Instruct-2507-with_nothink_20260510_190125_1060_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_20260514_230841/0_run_rank_llm_lsh_bright_batch_datas19-4B-0167-100doc-nothink_260515_182157_0167测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260518/0_run_rank_llm_lsh_bright_batch_datas19-4B-0167-100doc-nothink_260515_182157_0167测试.xlsx"
    # )



    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/BM召回改写uery_重排改写query/0_run_rank_llm_lsh_bright_batch_datas19-7B-0167-100doc_260517_000235_0167测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260518/BM召回改写uery_重排改写query.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/BM召回改写uery_重排原始query/0_run_rank_llm_lsh_bright_batch_datas19-7B-0167-100doc_260516_195412_0167测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260518/BM召回改写uery_重排原始query.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/BM召回原始uery_重排原始query/0_run_rank_llm_lsh_bright_batch_datas19-7B-0167-100doc_260516_160753_0167测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260518/BM召回原始uery_重排原始query.xlsx"
    # )

    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260511_ZH/0_run_rank_llm_lsh_bright_batch_datas16-4B-01-20doc-nothink_260511_123243_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260513-2/0_run_rank_llm_lsh_bright_batch_datas16-4B-01-20doc-nothink_260511_123243_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260511_ZH/0_run_rank_llm_lsh_bright_batch_datas16-4B-23-20doc_260511_123312_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260513-2/0_run_rank_llm_lsh_bright_batch_datas16-4B-23-20doc_260511_123312_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260511_ZH/0_run_rank_llm_lsh_bright_batch_datas16-4B-45-100doc_260511_123516_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260513-2/0_run_rank_llm_lsh_bright_batch_datas16-4B-45-100doc_260511_123516_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260511_ZH/0_run_rank_llm_lsh_bright_batch_datas16-4B-67-100doc-nothink_260511_124012_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260513-2/0_run_rank_llm_lsh_bright_batch_datas16-4B-67-100doc-nothink_260511_124012_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260511_ZH/0_run_rank_llm_lsh_bright_batch_datas17-4B-67-100doc_260512_114855_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260513-2/0_run_rank_llm_lsh_bright_batch_datas17-4B-67-100doc_260512_114855_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260511_ZH/Qwen2.5-32B-Instruct-6k_multi_perspective_thinks_7epoch_20260508_154420_merged_20260511_111129/0_run_rank_llm_lsh_bright_batch_datas16-32B-34-100doc_260511_115052_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260513-2/0_run_rank_llm_lsh_bright_batch_datas16-32B-34-100doc_260511_115052_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260511_ZH/Qwen2.5-32B-Instruct-6k_multi_perspective_thinks_7epoch_20260508_154420_merged_20260511_111129/0_run_rank_llm_lsh_bright_batch_datas16-32B-56-20doc_260511_115059_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260513-2/0_run_rank_llm_lsh_bright_batch_datas16-32B-56-20doc_260511_115059_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260511_ZH/Qwen2.5-32B-Instruct-6k_multi_perspective_thinks_7epoch_20260508_154420_merged_20260511_111129/0_run_rank_llm_lsh_bright_batch_datas17-32B-1234-100doc_260512_112907_四卡测试_开的第二个",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260513-2/0_run_rank_llm_lsh_bright_batch_datas17-32B-1234-100doc_260512_112907_四卡测试_开的第二个.xlsx"
    # )

    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260511_ZH/0_run_rank_llm_lsh_bright_batch_datas16-4B-01-20doc-nothink_260511_123243_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260512/0_run_rank_llm_lsh_bright_batch_datas16-4B-01-20doc-nothink_260511_123243_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260511_ZH/0_run_rank_llm_lsh_bright_batch_datas16-4B-67-100doc-nothink_260511_124012_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260512/0_run_rank_llm_lsh_bright_batch_datas16-4B-67-100doc-nothink_260511_124012_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260511_ZH/0_run_rank_llm_lsh_bright_batch_datas16-4B-23-20doc_260511_123312_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260512/0_run_rank_llm_lsh_bright_batch_datas16-4B-23-20doc_260511_123312_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260511_ZH/0_run_rank_llm_lsh_bright_batch_datas16-4B-45-100doc_260511_123516_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260512/0_run_rank_llm_lsh_bright_batch_datas16-4B-45-100doc_260511_123516_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260511_ZH/Qwen2.5-32B-Instruct-6k_multi_perspective_thinks_7epoch_20260508_154420_merged_20260511_111129/0_run_rank_llm_lsh_bright_batch_datas16-32B-34-100doc_260511_115052_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260512/0_run_rank_llm_lsh_bright_batch_datas16-32B-34-100doc_260511_115052_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260511_ZH/Qwen2.5-32B-Instruct-6k_multi_perspective_thinks_7epoch_20260508_154420_merged_20260511_111129/0_run_rank_llm_lsh_bright_batch_datas16-32B-56-20doc_260511_115059_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260512/0_run_rank_llm_lsh_bright_batch_datas16-32B-56-20doc_260511_115059_单卡测试.xlsx"
    # )

    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260511_ZH/0_run_rank_llm_lsh_bright_batch_datas16-4B-01-20doc-nothink_260511_123243_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260511-2/0_run_rank_llm_lsh_bright_batch_datas16-4B-01-20doc-nothink_260511_123243_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260511_ZH/0_run_rank_llm_lsh_bright_batch_datas16-4B-23-20doc_260511_123312_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260511-2/0_run_rank_llm_lsh_bright_batch_datas16-4B-23-20doc_260511_123312_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260511_ZH/0_run_rank_llm_lsh_bright_batch_datas16-4B-45-100doc_260511_123516_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260511-2/0_run_rank_llm_lsh_bright_batch_datas16-4B-45-100doc_260511_123516_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260511_ZH/0_run_rank_llm_lsh_bright_batch_datas16-4B-67-100doc-nothink_260511_124012_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260511-2/0_run_rank_llm_lsh_bright_batch_datas16-4B-67-100doc-nothink_260511_124012_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260511_ZH/Qwen2.5-32B-Instruct-6k_multi_perspective_thinks_7epoch_20260508_154420_merged_20260511_111129",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260511-2/Qwen2.5-32B-Instruct-6k_multi_perspective_thinks_7epoch_20260508_154420_merged_20260511_111129.xlsx"
    # )

    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas_4B_8B_9B_100doc_260508_103929_8B4B9B测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260511/0_run_rank_llm_lsh_bright_batch_datas_4B_8B_9B_100doc_260508_103929_8B4B9B测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas_4B_8B_9B_100doc2_260508_103933_8B4B9B测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260511/0_run_rank_llm_lsh_bright_batch_datas_4B_8B_9B_100doc2_260508_103933_8B4B9B测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas_4B_8B_9B_100doc3_260508_103948_8B4B9B测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260511/0_run_rank_llm_lsh_bright_batch_datas_4B_8B_9B_100doc3_260508_103948_8B4B9B测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas_4B_8B_9B_100doc4_260508_110618_8B4B9B测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260511/0_run_rank_llm_lsh_bright_batch_datas_4B_8B_9B_100doc4_260508_110618_8B4B9B测试.xlsx"
    # )

    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas_4B_8B_9B_20doc_260507_202038_8B4B9B测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260508-2/0_run_rank_llm_lsh_bright_batch_datas_4B_8B_9B_20doc_260507_202038_8B4B9B测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas_4B_8B_9B_20doc2_260507_202041_8B4B9B测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260508-2/0_run_rank_llm_lsh_bright_batch_datas_4B_8B_9B_20doc2_260507_202041_8B4B9B测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas_4B_8B_9B_20doc3_260507_202043_8B4B9B测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260508-2/0_run_rank_llm_lsh_bright_batch_datas_4B_8B_9B_20doc3_260507_202043_8B4B9B测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas_4B_8B_9B_20doc4_260507_212408_8B4B9B测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260508-2/0_run_rank_llm_lsh_bright_batch_datas_4B_8B_9B_20doc4_260507_212408_8B4B9B测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas_4B_8B_9B_20doc4_260508_102046_8B4B9B测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260508-2/0_run_rank_llm_lsh_bright_batch_datas_4B_8B_9B_20doc4_260508_102046_8B4B9B测试.xlsx"
    # )

    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas14-4_260507_170140_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260508/0_run_rank_llm_lsh_bright_batch_datas14-4_260507_170140_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas14-5_260507_170151_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260508/0_run_rank_llm_lsh_bright_batch_datas14-5_260507_170151_单卡测试.xlsx"
    # )

    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas11-3_260430_170355_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507-4/0_run_rank_llm_lsh_bright_batch_datas11-3_260430_170355_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas11-3-5_260507_124859_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507-4/0_run_rank_llm_lsh_bright_batch_datas11-3-5_260507_124859_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas11-3-6_260507_124901_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507-4/0_run_rank_llm_lsh_bright_batch_datas11-3-6_260507_124901_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas11-4_260506_144325_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507-4/0_run_rank_llm_lsh_bright_batch_datas11-4_260506_144325_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas11-5_260506_144328_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507-4/0_run_rank_llm_lsh_bright_batch_datas11-5_260506_144328_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas11-6_260506_144330_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507-4/0_run_rank_llm_lsh_bright_batch_datas11-6_260506_144330_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas11-7_260506_144332_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507-4/0_run_rank_llm_lsh_bright_batch_datas11-7_260506_144332_单卡测试.xlsx"
    # )


    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas13-0_260506_160111_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507-3/0_run_rank_llm_lsh_bright_batch_datas13-0_260506_160111_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas13-0_260507_142904_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507-3/0_run_rank_llm_lsh_bright_batch_datas13-0_260507_142904_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas13-1_260506_163416_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507-3/0_run_rank_llm_lsh_bright_batch_datas13-1_260506_163416_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas13-2_260506_163426_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507-3/0_run_rank_llm_lsh_bright_batch_datas13-2_260506_163426_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas13-2_260507_144226_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507-3/0_run_rank_llm_lsh_bright_batch_datas13-2_260507_144226_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas13-3_260506_163653_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507-3/0_run_rank_llm_lsh_bright_batch_datas13-3_260506_163653_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas13-4_260506_163926_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507-3/0_run_rank_llm_lsh_bright_batch_datas13-4_260506_163926_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas13-5_260506_163934_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507-3/0_run_rank_llm_lsh_bright_batch_datas13-5_260506_163934_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas13-6_260506_163452_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507-3/0_run_rank_llm_lsh_bright_batch_datas13-6_260506_163452_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas13-7_260506_163459_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507-3/0_run_rank_llm_lsh_bright_batch_datas13-7_260506_163459_单卡测试.xlsx"
    # )


    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas12-2_260506_125321_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507/0_run_rank_llm_lsh_bright_batch_datas12-2_260506_125321_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas12-3_260506_125321_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507/0_run_rank_llm_lsh_bright_batch_datas12-3_260506_125321_单卡测试.xlsx"
    # )

    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas11-4_260506_144325_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507/0_run_rank_llm_lsh_bright_batch_datas11-4_260506_144325_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas11-5_260506_144328_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507/0_run_rank_llm_lsh_bright_batch_datas11-5_260506_144328_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas11-6_260506_144330_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507/0_run_rank_llm_lsh_bright_batch_datas11-6_260506_144330_单卡测试.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/0_run_rank_llm_lsh_bright_batch_datas11-7_260506_144332_单卡测试",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260507/0_run_rank_llm_lsh_bright_batch_datas11-7_260506_144332_单卡测试.xlsx"
    # )

    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/260429_103118",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260430-2/260429_103118.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/260429_142514",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260430-2/260429_142514.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/260429_205718",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260430-2/260429_205718.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/260430_094721",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260430-2/260430_094721.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/260430_095602",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260430-2/260430_095602.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/260430_100322",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260430-2/260430_100322.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/260430_100736",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260430-2/260430_100736.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/260430_101414",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260430-2/260430_101414.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/260430_101740",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260430-2/260430_101740.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/260430_102151",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260430-2/260430_102151.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/260430_103630",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260430-2/260430_103630.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/260430_104254",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260430-2/260430_104254.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/260430_113131",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260430-2/260430_113131.xlsx"
    # )
    # collect_ndcg10_to_excel(
    #     r"/opt/nas/p/liwenyan/0_ReasonRank/output_data/260430_115424",
    #     output_file="/opt/nas/p/liwenyan/0_ReasonRank_new/output_data/260430-2/260430_115424.xlsx"
    # )














