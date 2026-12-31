#!/bin/bash

# 定义 RensonRank 的根目录
RENSONRANK_BASE_DIR="/opt/nas/p/liwenyan/0_ReasonRank/RensonRank"
# 使用 pushd 切换到 RensonRank 根目录
# pushd 会将当前目录保存到目录堆栈，并切换到指定目录
# > /dev/null 用于抑制 pushd 和 popd 的输出
echo "Changing directory to: ${RENSONRANK_BASE_DIR}"
pushd "${RENSONRANK_BASE_DIR}" > /dev/null || { echo "Failed to change directory to ${RENSONRANK_BASE_DIR}"; exit 1; }

# GPU 设置
GPUS=6,7
num_gpus=$(echo "$GPUS" | tr ',' '\n' | wc -l)
export CUDA_VISIBLE_DEVICES=${GPUS}
export VLLM_WORKER_MULTIPROC_METHOD=spawn

workspace_dir=$(grep "WORKSPACE_DIR" config.py | cut -d "'" -f 2)
# 时间戳，精确到年月日时分秒
RUN_DATE=$(date +"%y%m%d_%H%M%S")
SCRIPT_NAME=$(basename "$(realpath "${BASH_SOURCE[0]}")" .sh)
EXP_DIR=/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260511_ZH/${SCRIPT_NAME}_${RUN_DATE}_单卡测试
########### 公共参数 ###########
DATASETS=('economics' 'earth_science' 'robotics' 'biology' 'psychology' 'stackoverflow' 'sustainable_living' 'leetcode' 'pony' 'aops' 'theoremqa_questions' 'theoremqa_theorems')
gpu_memory_utilization=0.9
batch_size=512
###############################

############################################################
# 模型配置
# 格式：model_path|model_tag|prompt_mode|window_size|step_size|retrieval_num
MODELS=(
"/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260510_new_ZH/Qwen3-4B-Instruct-2507-6k_multi_perspective_thinks_sft_5epoch_nothink_20260510_190125/model/checkpoint-424|Qwen3-4B-Instruct-2507-6k_multi_perspective_thinks_sft_5epoch_nothink_20260510_190125-424-100doc|rank_GPT_qwen3_nothink_multi_perspective|20|10|100"
"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260509_ZH/Qwen3-4B-Instruct-2507-6k_multi_perspective_thinks_sft_5epoch_withthink_20260509_220344/model/checkpoint-848|Qwen3-4B-Instruct-2507-6k_multi_perspective_thinks_sft_5epoch_withthink_20260509_220344-848-100doc|rank_GPT_qwen3_multi_perspective|20|10|100"
"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260509_ZH/Qwen3-4B-Instruct-2507-6k_multi_perspective_thinks_sft_5epoch_withthink_20260509_220344/model/checkpoint-1060|Qwen3-4B-Instruct-2507-6k_multi_perspective_thinks_sft_5epoch_withthink_20260509_220344-1060-100doc|rank_GPT_qwen3_multi_perspective|20|10|100"
)
############################################################

for m in "${MODELS[@]}"
do
# 解析模型配置，现在包含 window_size, step_size, retrieval_num
IFS="|" read -r model_name model_tag prompt_mode window_size step_size retrieval_num <<< "$m"

BASE_DIR=${EXP_DIR}/${model_tag}
EVAL_DIR=${BASE_DIR}/eval/bright
OUTPUT_DIR=${EVAL_DIR}/TREC
JSONL_DIR=${EVAL_DIR}/JSONL
LOG_DIR=${BASE_DIR}/log
mkdir -p "${LOG_DIR}" "${OUTPUT_DIR}" "${JSONL_DIR}"
log_file=${LOG_DIR}/log_bright.log

echo "########################################" | tee -a "${log_file}"
echo "Running model: ${model_name}" | tee -a "${log_file}"
echo "  window_size: ${window_size}" | tee -a "${log_file}"
echo "  step_size: ${step_size}" | tee -a "${log_file}"
echo "  retrieval_num: ${retrieval_num}" | tee -a "${log_file}"
echo "########################################" | tee -a "${log_file}"

echo "=======================================" | tee -a "${log_file}"
echo "Running datasets: ${DATASETS[*]}" | tee -a "${log_file}"
echo "=======================================" | tee -a "${log_file}"

python run_rank_llm_batch_datas.py \
    --retrieval_results_name reasonir_gpt4cot_top100.txt \
    --model_path "${model_name}" \
    --window_size "${window_size}" \
    --step_size "${step_size}" \
    --retrieval_num "${retrieval_num}" \
    --num_passes 1 \
    --reasoning_maxlen 3072 \
    --retrieval_method reasonir \
    --use_gpt4cot_retrieval True \
    --datasets "${DATASETS[@]}" \
    --shuffle_candidates False \
    --prompt_mode "${prompt_mode}" \
    --context_size 32768 \
    --vllm_batched True \
    --batch_size "${batch_size}" \
    --output "${OUTPUT_DIR}" \
    --num_gpus "${num_gpus}" \
    --notes "" \
    --jsonl_output "${JSONL_DIR}" \
    --gpu_memory_utilization "${gpu_memory_utilization}" \
    2>&1 | tee -a "${log_file}"

done

echo "All models and datasets finished."

# 使用 popd 返回到脚本最初执行的目录
echo "Returning to original directory."
popd > /dev/null