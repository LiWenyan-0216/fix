#!/bin/bash
# bash 0_run_rank_llm_lwy_bright.sh

# 定义 RensonRank 的根目录
RENSONRANK_BASE_DIR="/opt/nas/p/liwenyan/0_ReasonRank/RensonRank"
# 使用 pushd 切换到 RensonRank 根目录
# pushd 会将当前目录保存到目录堆栈，并切换到指定目录
# > /dev/null 用于抑制 pushd 和 popd 的输出
echo "Changing directory to: ${RENSONRANK_BASE_DIR}"
pushd "${RENSONRANK_BASE_DIR}" > /dev/null || { echo "Failed to change directory to ${RENSONRANK_BASE_DIR}"; exit 1; }

# GPU 设置
GPUS=4,5,6,7
num_gpus=$(echo "$GPUS" | tr ',' '\n' | wc -l)
export CUDA_VISIBLE_DEVICES=${GPUS}
export VLLM_WORKER_MULTIPROC_METHOD=spawn

workspace_dir=$(grep "WORKSPACE_DIR" config.py | cut -d "'" -f 2)

# 时间戳，精确到年月日时分
RUN_DATE=$(date +"%y%m%d_%H%M")

########### 公共参数 ###########
DATASETS=('economics' 'earth_science' 'robotics' 'biology' 'psychology' 'stackoverflow' 'sustainable_living' 'leetcode' 'pony' 'aops' 'theoremqa_questions' 'theoremqa_theorems')
batch_size=512
#############################

############################################################
# 模型配置
# 格式：
# model_path|model_tag|prompt_mode|window_size|step_size|retrieval_num
MODELS=(
"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260415_ZH/Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329/model/checkpoint-150|Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329-150-20doc|rank_GPT_reasoning_multi_perspective|20|20|20"
"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260415_ZH/Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329/model/checkpoint-300|Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329-300-20doc|rank_GPT_reasoning_multi_perspective|20|20|20"
"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260415_ZH/Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329/model/checkpoint-450|Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329-450-20doc|rank_GPT_reasoning_multi_perspective|20|20|20"
"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260415_ZH/Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329/model/checkpoint-600|Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329-600-20doc|rank_GPT_reasoning_multi_perspective|20|20|20"
"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260415_ZH/Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329/model/checkpoint-750|Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329-750-20doc|rank_GPT_reasoning_multi_perspective|20|20|20"
"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260415_ZH/Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329/model/checkpoint-900|Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329-900-20doc|rank_GPT_reasoning_multi_perspective|20|20|20"
"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260414_ZH/Qwen2.5-7B-Instruct-6k_multi_perspective_thinks_sft_5epoch_20260414_155829/model/checkpoint-424|Qwen2.5-7B-Instruct-6k_multi_perspective_thinks_sft_5epoch_20260414_155829-424-20doc|rank_GPT_reasoning_multi_perspective|20|20|20"

"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260415_ZH/Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329/model/checkpoint-150|Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329-150-100doc|rank_GPT_reasoning_multi_perspective|20|10|100"
"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260415_ZH/Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329/model/checkpoint-300|Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329-300-100doc|rank_GPT_reasoning_multi_perspective|20|10|100"
"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260415_ZH/Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329/model/checkpoint-450|Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329-450-100doc|rank_GPT_reasoning_multi_perspective|20|10|100"
"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260415_ZH/Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329/model/checkpoint-600|Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329-600-100doc|rank_GPT_reasoning_multi_perspective|20|10|100"
"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260415_ZH/Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329/model/checkpoint-750|Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329-750-100doc|rank_GPT_reasoning_multi_perspective|20|10|100"
"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260415_ZH/Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329/model/checkpoint-900|Qwen2.5-7B-Instruct-6k_p1p2_multi_perspective_thinks_RL-3epoch_20260415_110329-900-100doc|rank_GPT_reasoning_multi_perspective|20|10|100"

"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260414_ZH/Qwen2.5-7B-Instruct-9k_multi_perspective_thinks_sft_5epoch_20260414_155848/model/checkpoint-594|Qwen2.5-7B-Instruct-9k_multi_perspective_thinks_sft_5epoch_20260414_155848-594-100doc|rank_GPT_reasoning_multi_perspective|20|10|100"
"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260414_ZH/Qwen2.5-7B-Instruct-9k_multi_perspective_thinks_sft_5epoch_20260414_155848/model/checkpoint-891|Qwen2.5-7B-Instruct-9k_multi_perspective_thinks_sft_5epoch_20260414_155848-891-100doc|rank_GPT_reasoning_multi_perspective|20|10|100"
"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260414_ZH/Qwen2.5-7B-Instruct-9k_multi_perspective_thinks_sft_5epoch_20260414_155848/model/checkpoint-1188|Qwen2.5-7B-Instruct-9k_multi_perspective_thinks_sft_5epoch_20260414_155848-1188-100doc|rank_GPT_reasoning_multi_perspective|20|10|100"
"/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260414_ZH/Qwen2.5-7B-Instruct-9k_multi_perspective_thinks_sft_5epoch_20260414_155848/model/checkpoint-1485|Qwen2.5-7B-Instruct-9k_multi_perspective_thinks_sft_5epoch_20260414_155848-1485-100doc|rank_GPT_reasoning_multi_perspective|20|10|100"
)
############################################################

for m in "${MODELS[@]}"
do

IFS="|" read -r model_name model_tag prompt_mode window_size step_size retrieval_num <<< "$m"

BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/output_data/${RUN_DATE}/${model_tag}
EVAL_DIR=${BASE_DIR}/eval/bright
LOG_DIR=${BASE_DIR}/log

mkdir -p "${EVAL_DIR}" "${LOG_DIR}"

log_file=${LOG_DIR}/log_bright.log

echo "########################################" | tee -a "${log_file}"
echo "Running model: ${model_name}" | tee -a "${log_file}"
echo "########################################" | tee -a "${log_file}"

for dataset in "${DATASETS[@]}"
do

echo "=======================================" | tee -a "${log_file}"
echo "Running dataset: ${dataset}" | tee -a "${log_file}"
echo "=======================================" | tee -a "${log_file}"

output=${EVAL_DIR}/${dataset}.txt
jsonl_output=${EVAL_DIR}/${dataset}.jsonl

python run_rank_llm.py \
    --retrieval_results_name reasonir_gpt4cot_top100.txt \
    --model_path "${model_name}" \
    --window_size ${window_size} \
    --step_size ${step_size} \
    --retrieval_num ${retrieval_num} \
    --num_passes 1 \
    --reasoning_maxlen 3072 \
    --retrieval_method reasonir \
    --use_gpt4cot_retrieval True \
    --datasets "${dataset}" \
    --shuffle_candidates False \
    --prompt_mode ${prompt_mode} \
    --context_size 32768 \
    --vllm_batched True \
    --batch_size ${batch_size} \
    --output "${output}" \
    --num_gpus ${num_gpus} \
    --notes "" \
    --jsonl_output "${jsonl_output}" \
    2>&1 | tee -a "${log_file}"

done
done

echo "All models and datasets finished."

# 使用 popd 返回到脚本最初执行的目录
echo "Returning to original directory."
popd > /dev/null






