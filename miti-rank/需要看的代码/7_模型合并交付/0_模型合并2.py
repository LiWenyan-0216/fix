from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch


def count_lora_params(model):
    return sum(1 for n, _ in model.named_parameters() if "lora_" in n)


def get_sample_weight(model):
    """
    找一个非 LoRA 权重用于检测 merge 前后变化
    """
    for name, param in model.named_parameters():
        if "lora_" not in name:
            return name, param.detach().cpu().clone()
    return None, None


def merge_lora_model(base_model_path, lora_path, output_path):

    print("=" * 60)
    print("Base model:", base_model_path)
    print("LoRA path:", lora_path)

    print("\nLoading base model...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map=None,
        low_cpu_mem_usage=True
    )

    print("Loading LoRA...")
    model = PeftModel.from_pretrained(model, lora_path)

    # 检查 LoRA 是否加载
    lora_count = count_lora_params(model)
    print("LoRA param count:", lora_count)

    if lora_count == 0:
        print("❌ LoRA 没有成功加载")
        return

    # merge 前记录权重
    name_before, weight_before = get_sample_weight(model)

    print("Sample layer before merge:", name_before)

    print("\nMerging LoRA weights...")
    model = model.merge_and_unload()

    # merge 后参数名字可能变化，做自动匹配
    params_after = dict(model.named_parameters())

    name_after = None
    for k in params_after.keys():
        if k.endswith(name_before.split(".")[-1]):
            name_after = k
            break

    if name_after is None:
        print("❌ 找不到对应层用于检测")
        name_after = list(params_after.keys())[0]

    weight_after = params_after[name_after].detach().cpu()

    diff = (weight_after - weight_before).abs().max().item()

    print("Sample layer after merge:", name_after)
    print("Max weight diff after merge:", diff)

    if diff == 0:
        print("❌ merge 没有改变权重")
    else:
        print("✅ merge 生效")

    print("\nSaving merged model...")
    model.save_pretrained(output_path)

    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    tokenizer.save_pretrained(output_path)

    print("✅ Merge finished")
    print("=" * 60)


if __name__ == "__main__":

    base_model = "/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_merged_20260518_ZH/Qwen3-32B-lora-6k_multi_perspective_thinks_sft_7epoch_nothink_20260515_215824_merged_20260518_155429/model/merge_20260518_155429/Qwen3-32B-lora-6k_multi_perspective_thinks_sft_7epoch_nothink_20260515_215824_merged_20260518_155429_ckpt742"
    merge_lora_model(
        base_model,
        "/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf/checkpoint-600-hf/lora_adapter",
        "/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf_merged_2/checkpoint-600"
    )
    merge_lora_model(
        base_model,
        "/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf/checkpoint-450-hf/lora_adapter",
        "/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260524_new_ZH/Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159/model_hf_merged_2/checkpoint-450"
    )
