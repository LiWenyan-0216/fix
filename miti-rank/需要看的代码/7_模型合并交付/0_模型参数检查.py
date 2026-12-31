import torch
from transformers import AutoModelForCausalLM

def compare_models(model1_path, model2_path, max_print=20):
    """
    比较两个 HuggingFace 模型参数是否一致
    """
    print(f"Loading model1: {model1_path}")
    model1 = AutoModelForCausalLM.from_pretrained(
        model1_path,
        torch_dtype=torch.float16,
        device_map="cpu"
    )
    print(f"Loading model2: {model2_path}")
    model2 = AutoModelForCausalLM.from_pretrained(
        model2_path,
        torch_dtype=torch.float16,
        device_map="cpu"
    )
    sd1 = model1.state_dict()
    sd2 = model2.state_dict()
    diff_layers = []
    for k in sd1:
        if k not in sd2:
            print(f"Missing key in model2: {k}")
            continue
        t1 = sd1[k]
        t2 = sd2[k]
        if not torch.equal(t1, t2):
            max_diff = (t1 - t2).abs().max().item()
            diff_layers.append((k, max_diff))
    print(f"\n不同参数层数量: {len(diff_layers)}")
    if len(diff_layers) == 0:
        print("✅ 两个模型完全一致")
        return True
    print("\n部分不同的层：")
    for name, diff in diff_layers[:max_print]:
        print(f"{name}  max_diff={diff}")
    return False


from safetensors.torch import load_file
import torch


def compare_lora_adapters(lora_path1, lora_path2, max_print=10):
    """
    比较两个 LoRA adapter 的参数是否一致
    """
    print(f"Loading LoRA1: {lora_path1}")
    a = load_file(lora_path1)
    print(f"Loading LoRA2: {lora_path2}")
    b = load_file(lora_path2)
    diff_layers = []
    for k in a:
        if k not in b:
            print(f"Missing key in LoRA2: {k}")
            continue
        if not torch.equal(a[k], b[k]):
            max_diff = (a[k] - b[k]).abs().max().item()
            diff_layers.append((k, max_diff))
    print(f"\n不同参数层数量: {len(diff_layers)}")
    if len(diff_layers) == 0:
        print("✅ 两个 LoRA 完全一致")
        return True
    print("\n部分不同的层：")
    for name, diff in diff_layers[:max_print]:
        print(f"{name}  max_diff={diff}")
    return False



if __name__ == "__main__":
    # compare_lora_adapters(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf/checkpoint-150-hf/lora_adapter/adapter_model.safetensors", 
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf/checkpoint-300-hf/lora_adapter/adapter_model.safetensors", 
    #     max_print=10
    # )
    # compare_lora_adapters(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf/checkpoint-300-hf/lora_adapter/adapter_model.safetensors", 
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf/checkpoint-450-hf/lora_adapter/adapter_model.safetensors", 
    #     max_print=10
    # )
    # compare_lora_adapters(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf/checkpoint-450-hf/lora_adapter/adapter_model.safetensors", 
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf/checkpoint-600-hf/lora_adapter/adapter_model.safetensors", 
    #     max_print=10
    # )
    compare_models(
        r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf_merged_2/checkpoint-150", 
        r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf_merged_2/checkpoint-300", 
        max_print=20
    )
    compare_models(
        r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf_merged_2/checkpoint-300", 
        r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf_merged_2/checkpoint-450", 
        max_print=20
    )
    compare_models(
        r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf_merged_2/checkpoint-450", 
        r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf_merged_2/checkpoint-600", 
        max_print=20
    )

    # compare_models(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf_merged/checkpoint-150", 
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf_merged/checkpoint-300", 
    #     max_print=20
    # )
    # compare_models(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf_merged/checkpoint-300",
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf_merged/checkpoint-450",
    #     max_print=20
    # )
    # compare_models(
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf_merged/checkpoint-450",
    #     r"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf_merged/checkpoint-600",
    #     max_print=20
    # )
    