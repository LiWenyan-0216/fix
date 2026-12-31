#!/bin/bash

# 定义 RensonRank 的根目录
RENSONRANK_BASE_DIR="/opt/nas/p/liwenyan/0_ReasonRank/RensonRank"
# 使用 pushd 切换到 RensonRank 根目录
# pushd 会将当前目录保存到目录堆栈，并切换到指定目录
# > /dev/null 用于抑制 pushd 和 popd 的输出
echo "Changing directory to: ${RENSONRANK_BASE_DIR}"
pushd "${RENSONRANK_BASE_DIR}" > /dev/null || { echo "Failed to change directory to ${RENSONRANK_BASE_DIR}"; exit 1; }

# 锁定GPU为独占模式，防止其他人抢卡
GPUS=4,5,6,7
num_gpus=$(echo "$GPUS" | tr ',' '\n' | wc -l)
# echo "Locking GPUs ${GPUS} to EXCLUSIVE_PROCESS mode"
# sudo nvidia-smi -i ${GPUS} -c EXCLUSIVE_PROCESS
# trap "sudo nvidia-smi -i ${GPUS} -c DEFAULT" EXIT
export CUDA_VISIBLE_DEVICES=${GPUS}

export VLLM_WORKER_MULTIPROC_METHOD=spawn
workspace_dir=$(grep "WORKSPACE_DIR" config.py | cut -d "'" -f 2)

# 时间戳，精确到年月日时分
RUN_DATE=$(date +"%y%m%d_%H%M")

# DATASETS=('economics' 'earth_science' 'robotics' 'biology' 'psychology' 'stackoverflow' 'sustainable_living' 'leetcode' 'pony' 'aops' 'theoremqa_questions' 'theoremqa_theorems')
DATASETS=('economics' )


# MODELS=(
# /opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260316_ZH/Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927_RL/model/checkpoint-420
# /opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260307_ZH/Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927/model/checkpoint-106
# /opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
# )

# BASE_DIR_NAME=(
# Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927_RL
# Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927
# Qwen2.5-7B-Instruct
# )

MODELS=(
/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260316_ZH/Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927_RL/model/checkpoint-420
)

BASE_DIR_NAME=(
Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927_RL
)


window_size=20
step_size=20
retrieval_num=20
prompt_mode=rank_GPT_reasoning

for ((i=0;i<${#MODELS[@]};i++))
do

model_name=${MODELS[$i]}
model_tag=${BASE_DIR_NAME[$i]}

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

python run_rank_llm_llj.py \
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
    --batch_size 512 \
    --output "${output}" \
    --num_gpus ${num_gpus} \
    --notes "" \
    --jsonl_output ${jsonl_output} \
    2>&1 | tee -a "${log_file}"

done
done

echo "All models and datasets finished."

########################################################################################################################################################################################################################
# MODELS=(
# /opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260310_ZH/checkpoint-840
# /opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260309_ZH/Qwen3-8B-base-reasonrank_sft-data-lwy_20260309_190144/model/checkpoint-212
# /opt/nas/p/liwenyan_ToolGEN/0_lwy_models/Qwen3-8B-base
# )

# BASE_DIR_NAME=(
# Qwen3-8B-base-reasonrank_sft-data-lwy_20260309_190144_RL
# Qwen3-8B-base-reasonrank_sft-data-lwy_20260309_190144
# Qwen3-8B-base
# )

MODELS=(
/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260310_ZH/checkpoint-840
)

BASE_DIR_NAME=(
Qwen3-8B-base-reasonrank_sft-data-lwy_20260309_190144_RL
)

prompt_mode=rank_GPT_qwen3

for ((i=0;i<${#MODELS[@]};i++))
do

model_name=${MODELS[$i]}
model_tag=${BASE_DIR_NAME[$i]}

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

python run_rank_llm_llj.py \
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
    --batch_size 512 \
    --output "${output}" \
    --num_gpus ${num_gpus} \
    --notes "" \
    --jsonl_output ${jsonl_output} \
    2>&1 | tee -a "${log_file}"

done
done

echo "All models and datasets finished."

# 使用 popd 返回到脚本最初执行的目录
echo "Returning to original directory."
popd > /dev/null