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






# #!/bin/bash
# # bash 0_run_rank_llm_lwy_bright.sh

# # 定义 RensonRank 的根目录
# RENSONRANK_BASE_DIR="/opt/nas/p/liwenyan/0_ReasonRank/RensonRank"
# # 使用 pushd 切换到 RensonRank 根目录
# # pushd 会将当前目录保存到目录堆栈，并切换到指定目录
# # > /dev/null 用于抑制 pushd 和 popd 的输出
# echo "Changing directory to: ${RENSONRANK_BASE_DIR}"
# pushd "${RENSONRANK_BASE_DIR}" > /dev/null || { echo "Failed to change directory to ${RENSONRANK_BASE_DIR}"; exit 1; }

# # 锁定GPU为独占模式，防止其他人抢卡
# GPUS=0,1,2,3
# num_gpus=$(echo "$GPUS" | tr ',' '\n' | wc -l)
# # echo "Locking GPUs ${GPUS} to EXCLUSIVE_PROCESS mode"
# # sudo nvidia-smi -i ${GPUS} -c EXCLUSIVE_PROCESS
# # trap "sudo nvidia-smi -i ${GPUS} -c DEFAULT" EXIT
# export CUDA_VISIBLE_DEVICES=${GPUS}

# export VLLM_WORKER_MULTIPROC_METHOD=spawn
# workspace_dir=$(grep "WORKSPACE_DIR" config.py | cut -d "'" -f 2)

# # 时间戳，精确到年月日时分
# RUN_DATE=$(date +"%y%m%d_%H%M")

# DATASETS=('economics' 'earth_science' 'robotics' 'biology' 'psychology' 'stackoverflow' 'sustainable_living' 'leetcode' 'pony' 'aops' 'theoremqa_questions' 'theoremqa_theorems')
# MODELS=(
# "/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260414_ZH/Qwen2.5-7B-Instruct-6k_multi_perspective_thinks_sft_5epoch_20260414_155829/model/checkpoint-212"
# "/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260414_ZH/Qwen2.5-7B-Instruct-6k_multi_perspective_thinks_sft_5epoch_20260414_155829/model/checkpoint-424"
# "/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260414_ZH/Qwen2.5-7B-Instruct-6k_multi_perspective_thinks_sft_5epoch_20260414_155829/model/checkpoint-636"
# "/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260414_ZH/Qwen2.5-7B-Instruct-6k_multi_perspective_thinks_sft_5epoch_20260414_155829/model/checkpoint-848"
# "/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260414_ZH/Qwen2.5-7B-Instruct-6k_multi_perspective_thinks_sft_5epoch_20260414_155829/model/checkpoint-1060"
# "/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260414_ZH/Qwen2.5-7B-Instruct-9k_multi_perspective_thinks_sft_5epoch_20260414_155848/model/checkpoint-297"
# "/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260414_ZH/Qwen2.5-7B-Instruct-9k_multi_perspective_thinks_sft_5epoch_20260414_155848/model/checkpoint-594"
# "/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260414_ZH/Qwen2.5-7B-Instruct-9k_multi_perspective_thinks_sft_5epoch_20260414_155848/model/checkpoint-891"
# "/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260414_ZH/Qwen2.5-7B-Instruct-9k_multi_perspective_thinks_sft_5epoch_20260414_155848/model/checkpoint-1188"
# "/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models/lwy_20260414_ZH/Qwen2.5-7B-Instruct-9k_multi_perspective_thinks_sft_5epoch_20260414_155848/model/checkpoint-1485"
# )
# BASE_DIR_NAME=(
# "Qwen2.5-7B-Instruct-6k_multi_perspective_thinks_sft_5epoch_20260414_155829-212"
# "Qwen2.5-7B-Instruct-6k_multi_perspective_thinks_sft_5epoch_20260414_155829-424"
# "Qwen2.5-7B-Instruct-6k_multi_perspective_thinks_sft_5epoch_20260414_155829-636"
# "Qwen2.5-7B-Instruct-6k_multi_perspective_thinks_sft_5epoch_20260414_155829-848"
# "Qwen2.5-7B-Instruct-6k_multi_perspective_thinks_sft_5epoch_20260414_155829-1060"
# "Qwen2.5-7B-Instruct-9k_multi_perspective_thinks_sft_5epoch_20260414_155848-297"
# "Qwen2.5-7B-Instruct-9k_multi_perspective_thinks_sft_5epoch_20260414_155848-594"
# "Qwen2.5-7B-Instruct-9k_multi_perspective_thinks_sft_5epoch_20260414_155848-891"
# "Qwen2.5-7B-Instruct-9k_multi_perspective_thinks_sft_5epoch_20260414_155848-1188"
# "Qwen2.5-7B-Instruct-9k_multi_perspective_thinks_sft_5epoch_20260414_155848-1485"
# )

# window_size=20
# step_size=20
# retrieval_num=20
# prompt_mode=rank_GPT_reasoning_multi_perspective
# batch_size=512

# for ((i=0;i<${#MODELS[@]};i++))
# do

# model_name=${MODELS[$i]}
# model_tag=${BASE_DIR_NAME[$i]}

# BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/output_data/${RUN_DATE}/${model_tag}
# EVAL_DIR=${BASE_DIR}/eval/bright
# LOG_DIR=${BASE_DIR}/log
# mkdir -p "${EVAL_DIR}" "${LOG_DIR}"

# log_file=${LOG_DIR}/log_bright.log

# echo "########################################" | tee -a "${log_file}"
# echo "Running model: ${model_name}" | tee -a "${log_file}"
# echo "########################################" | tee -a "${log_file}"

# for dataset in "${DATASETS[@]}"
# do

# echo "=======================================" | tee -a "${log_file}"
# echo "Running dataset: ${dataset}" | tee -a "${log_file}"
# echo "=======================================" | tee -a "${log_file}"

# output=${EVAL_DIR}/${dataset}.txt
# jsonl_output=${EVAL_DIR}/${dataset}.jsonl

# python run_rank_llm.py \
#     --retrieval_results_name reasonir_gpt4cot_top100.txt \
#     --model_path "${model_name}" \
#     --window_size ${window_size} \
#     --step_size ${step_size} \
#     --retrieval_num ${retrieval_num} \
#     --num_passes 1 \
#     --reasoning_maxlen 3072 \
#     --retrieval_method reasonir \
#     --use_gpt4cot_retrieval True \
#     --datasets "${dataset}" \
#     --shuffle_candidates False \
#     --prompt_mode ${prompt_mode} \
#     --context_size 32768 \
#     --vllm_batched True \
#     --batch_size ${batch_size} \
#     --output "${output}" \
#     --num_gpus ${num_gpus} \
#     --notes "" \
#     --jsonl_output ${jsonl_output} \
#     2>&1 | tee -a "${log_file}"

# done
# done

# echo "All models and datasets finished."

# # 使用 popd 返回到脚本最初执行的目录
# echo "Returning to original directory."
# popd > /dev/null





# #!/bin/bash
# # bash 0_run_rank_llm_lwy_bright.sh


# # 定义 RensonRank 的根目录
# RENSONRANK_BASE_DIR="/opt/nas/p/liwenyan/0_ReasonRank/RensonRank"
# # 使用 pushd 切换到 RensonRank 根目录
# # pushd 会将当前目录保存到目录堆栈，并切换到指定目录
# # > /dev/null 用于抑制 pushd 和 popd 的输出
# echo "Changing directory to: ${RENSONRANK_BASE_DIR}"
# pushd "${RENSONRANK_BASE_DIR}" > /dev/null || { echo "Failed to change directory to ${RENSONRANK_BASE_DIR}"; exit 1; }

# # 锁定GPU为独占模式，防止其他人抢卡
# GPUS=0,1,2,3
# num_gpus=$(echo "$GPUS" | tr ',' '\n' | wc -l)
# # echo "Locking GPUs ${GPUS} to EXCLUSIVE_PROCESS mode"
# # sudo nvidia-smi -i ${GPUS} -c EXCLUSIVE_PROCESS
# # trap "sudo nvidia-smi -i ${GPUS} -c DEFAULT" EXIT
# export CUDA_VISIBLE_DEVICES=${GPUS}

# export VLLM_WORKER_MULTIPROC_METHOD=spawn
# workspace_dir=$(grep "WORKSPACE_DIR" config.py | cut -d "'" -f 2)

# # 时间戳，精确到年月日时分
# RUN_DATE=$(date +"%y%m%d_%H%M")

# DATASETS=('economics' 'earth_science' 'robotics' 'biology' 'psychology' 'stackoverflow' 'sustainable_living' 'leetcode' 'pony' 'aops' 'theoremqa_questions' 'theoremqa_theorems')
# MODELS=(
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/holiday_train/Qwen2.5-7B-Instruct-6k_p2_sft_5epoch_holiday_train-6k_p2_RL_20260407_102520/model/checkpoint-420"
# )
# BASE_DIR_NAME=(
# "get_user_docs"
# )

# window_size=20
# step_size=20
# retrieval_num=20
# prompt_mode=rank_GPT_reasoning_p2
# batch_size=512

# for ((i=0;i<${#MODELS[@]};i++))
# do

# model_name=${MODELS[$i]}
# model_tag=${BASE_DIR_NAME[$i]}

# BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/output_data/${RUN_DATE}/${model_tag}
# EVAL_DIR=${BASE_DIR}/eval/bright
# LOG_DIR=${BASE_DIR}/log
# mkdir -p "${EVAL_DIR}" "${LOG_DIR}"

# log_file=${LOG_DIR}/log_bright.log

# echo "########################################" | tee -a "${log_file}"
# echo "Running model: ${model_name}" | tee -a "${log_file}"
# echo "########################################" | tee -a "${log_file}"

# for dataset in "${DATASETS[@]}"
# do

# echo "=======================================" | tee -a "${log_file}"
# echo "Running dataset: ${dataset}" | tee -a "${log_file}"
# echo "=======================================" | tee -a "${log_file}"

# output=${EVAL_DIR}/${dataset}.txt
# jsonl_output=${EVAL_DIR}/${dataset}.jsonl

# python run_rank_llm.py \
#     --retrieval_results_name lwy_top1000.txt \
#     --model_path "${model_name}" \
#     --window_size ${window_size} \
#     --step_size ${step_size} \
#     --retrieval_num ${retrieval_num} \
#     --num_passes 1 \
#     --reasoning_maxlen 3072 \
#     --retrieval_method reasonir \
#     --use_gpt4cot_retrieval True \
#     --datasets "${dataset}" \
#     --shuffle_candidates False \
#     --prompt_mode ${prompt_mode} \
#     --context_size 32768 \
#     --vllm_batched True \
#     --batch_size ${batch_size} \
#     --output "${output}" \
#     --num_gpus ${num_gpus} \
#     --notes "" \
#     --jsonl_output ${jsonl_output} \
#     2>&1 | tee -a "${log_file}"

# done
# done

# echo "All models and datasets finished."

# # 使用 popd 返回到脚本最初执行的目录
# echo "Returning to original directory."
# popd > /dev/null




# #!/bin/bash
# # bash 0_run_rank_llm_lwy_bright.sh


# # 定义 RensonRank 的根目录
# RENSONRANK_BASE_DIR="/opt/nas/p/liwenyan/0_ReasonRank/RensonRank"
# # 使用 pushd 切换到 RensonRank 根目录
# # pushd 会将当前目录保存到目录堆栈，并切换到指定目录
# # > /dev/null 用于抑制 pushd 和 popd 的输出
# echo "Changing directory to: ${RENSONRANK_BASE_DIR}"
# pushd "${RENSONRANK_BASE_DIR}" > /dev/null || { echo "Failed to change directory to ${RENSONRANK_BASE_DIR}"; exit 1; }

# # 锁定GPU为独占模式，防止其他人抢卡
# GPUS=3,4,5,6
# num_gpus=$(echo "$GPUS" | tr ',' '\n' | wc -l)
# # echo "Locking GPUs ${GPUS} to EXCLUSIVE_PROCESS mode"
# # sudo nvidia-smi -i ${GPUS} -c EXCLUSIVE_PROCESS
# # trap "sudo nvidia-smi -i ${GPUS} -c DEFAULT" EXIT
# export CUDA_VISIBLE_DEVICES=${GPUS}

# export VLLM_WORKER_MULTIPROC_METHOD=spawn
# workspace_dir=$(grep "WORKSPACE_DIR" config.py | cut -d "'" -f 2)

# # 时间戳，精确到年月日时分
# RUN_DATE=$(date +"%y%m%d_%H%M")

# DATASETS=('economics' 'earth_science' 'robotics' 'biology' 'psychology' 'stackoverflow' 'sustainable_living' 'leetcode' 'pony' 'aops' 'theoremqa_questions' 'theoremqa_theorems')
# MODELS=(
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/holiday_train/Qwen2.5-7B-Instruct-6k_p2_sft_5epoch_holiday_train-6k_p2_RL_20260407_102520/model/checkpoint-420"
# "/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
# )
# BASE_DIR_NAME=(
# "Qwen2.5-7B-Instruct-6k_p2_sft_5epoch_holiday_train-6k_p2_RL_20260407_102520"
# "Qwen2.5-7B-Instruct"
# )

# window_size=20
# step_size=20
# retrieval_num=20
# prompt_mode=rank_GPT_reasoning_p2

# for ((i=0;i<${#MODELS[@]};i++))
# do

# model_name=${MODELS[$i]}
# model_tag=${BASE_DIR_NAME[$i]}

# BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/output_data/${RUN_DATE}/${model_tag}
# EVAL_DIR=${BASE_DIR}/eval/bright
# LOG_DIR=${BASE_DIR}/log
# mkdir -p "${EVAL_DIR}" "${LOG_DIR}"

# log_file=${LOG_DIR}/log_bright.log

# echo "########################################" | tee -a "${log_file}"
# echo "Running model: ${model_name}" | tee -a "${log_file}"
# echo "########################################" | tee -a "${log_file}"

# for dataset in "${DATASETS[@]}"
# do

# echo "=======================================" | tee -a "${log_file}"
# echo "Running dataset: ${dataset}" | tee -a "${log_file}"
# echo "=======================================" | tee -a "${log_file}"

# output=${EVAL_DIR}/${dataset}.txt
# jsonl_output=${EVAL_DIR}/${dataset}.jsonl

# python run_rank_llm.py \
#     --retrieval_results_name reasonir_gpt4cot_top100.txt \
#     --model_path "${model_name}" \
#     --window_size ${window_size} \
#     --step_size ${step_size} \
#     --retrieval_num ${retrieval_num} \
#     --num_passes 1 \
#     --reasoning_maxlen 3072 \
#     --retrieval_method reasonir \
#     --use_gpt4cot_retrieval True \
#     --datasets "${dataset}" \
#     --shuffle_candidates False \
#     --prompt_mode ${prompt_mode} \
#     --context_size 32768 \
#     --vllm_batched True \
#     --batch_size 512 \
#     --output "${output}" \
#     --num_gpus ${num_gpus} \
#     --notes "" \
#     --jsonl_output ${jsonl_output} \
#     2>&1 | tee -a "${log_file}"

# done
# done

# ########################################################################################################################################################################################################################
# MODELS=(
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/holiday_train/Qwen3-8B-base-6k_p2_sft_5epoch_holiday_train-6k_p2_RL_20260407_102511/model/checkpoint-420"
# "/opt/nas/p/liwenyan_ToolGEN/0_lwy_models/Qwen3-8B-base"
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/holiday_train/Qwen3-8B-base-6k_p2_sft_5epoch_holiday_train-6k_p2_RL_20260406_101616/model/checkpoint-150"
# )

# BASE_DIR_NAME=(
# "Qwen3-8B-base-6k_p2_sft_5epoch_holiday_train-6k_p2_RL_20260407_102511"
# "Qwen3-8B-base"
# "Qwen3-8B-base-6k_p2_sft_5epoch_holiday_train-6k_p2_RL_20260406_101616-150"
# )

# prompt_mode=rank_GPT_qwen3_p2

# for ((i=0;i<${#MODELS[@]};i++))
# do

# model_name=${MODELS[$i]}
# model_tag=${BASE_DIR_NAME[$i]}

# BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/output_data/${RUN_DATE}/${model_tag}
# EVAL_DIR=${BASE_DIR}/eval/bright
# LOG_DIR=${BASE_DIR}/log
# mkdir -p "${EVAL_DIR}" "${LOG_DIR}"

# log_file=${LOG_DIR}/log_bright.log

# echo "########################################" | tee -a "${log_file}"
# echo "Running model: ${model_name}" | tee -a "${log_file}"
# echo "########################################" | tee -a "${log_file}"

# for dataset in "${DATASETS[@]}"
# do

# echo "=======================================" | tee -a "${log_file}"
# echo "Running dataset: ${dataset}" | tee -a "${log_file}"
# echo "=======================================" | tee -a "${log_file}"

# output=${EVAL_DIR}/${dataset}.txt
# jsonl_output=${EVAL_DIR}/${dataset}.jsonl

# python run_rank_llm.py \
#     --retrieval_results_name reasonir_gpt4cot_top100.txt \
#     --model_path "${model_name}" \
#     --window_size ${window_size} \
#     --step_size ${step_size} \
#     --retrieval_num ${retrieval_num} \
#     --num_passes 1 \
#     --reasoning_maxlen 3072 \
#     --retrieval_method reasonir \
#     --use_gpt4cot_retrieval True \
#     --datasets "${dataset}" \
#     --shuffle_candidates False \
#     --prompt_mode ${prompt_mode} \
#     --context_size 32768 \
#     --vllm_batched True \
#     --batch_size 512 \
#     --output "${output}" \
#     --num_gpus ${num_gpus} \
#     --notes "" \
#     --jsonl_output ${jsonl_output} \
#     2>&1 | tee -a "${log_file}"

# done
# done

# echo "All models and datasets finished."

# # 使用 popd 返回到脚本最初执行的目录
# echo "Returning to original directory."
# popd > /dev/null







# #!/bin/bash
# # bash 0_run_rank_llm_lwy_bright.sh


# # 定义 RensonRank 的根目录
# RENSONRANK_BASE_DIR="/opt/nas/p/liwenyan/0_ReasonRank/RensonRank"
# # 使用 pushd 切换到 RensonRank 根目录
# # pushd 会将当前目录保存到目录堆栈，并切换到指定目录
# # > /dev/null 用于抑制 pushd 和 popd 的输出
# echo "Changing directory to: ${RENSONRANK_BASE_DIR}"
# pushd "${RENSONRANK_BASE_DIR}" > /dev/null || { echo "Failed to change directory to ${RENSONRANK_BASE_DIR}"; exit 1; }

# # 锁定GPU为独占模式，防止其他人抢卡
# GPUS=3,4,5,6
# num_gpus=$(echo "$GPUS" | tr ',' '\n' | wc -l)
# # echo "Locking GPUs ${GPUS} to EXCLUSIVE_PROCESS mode"
# # sudo nvidia-smi -i ${GPUS} -c EXCLUSIVE_PROCESS
# # trap "sudo nvidia-smi -i ${GPUS} -c DEFAULT" EXIT
# export CUDA_VISIBLE_DEVICES=${GPUS}

# export VLLM_WORKER_MULTIPROC_METHOD=spawn
# workspace_dir=$(grep "WORKSPACE_DIR" config.py | cut -d "'" -f 2)

# # 时间戳，精确到年月日时分
# RUN_DATE=$(date +"%y%m%d_%H%M")

# DATASETS=('economics' 'earth_science' 'robotics' 'biology' 'psychology' 'stackoverflow' 'sustainable_living' 'leetcode' 'pony' 'aops' 'theoremqa_questions' 'theoremqa_theorems')
# MODELS=(
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/holiday_train/Qwen2.5-7B-Instruct-6k_p2_sft_5epoch_holiday_train/model/checkpoint-1060"
# )

# BASE_DIR_NAME=(
# "Qwen2.5-7B-Instruct-6k_p2_sft_5epoch_holiday_train"
# )

# window_size=20
# step_size=20
# retrieval_num=20
# prompt_mode=rank_GPT_reasoning_p2

# for ((i=0;i<${#MODELS[@]};i++))
# do

# model_name=${MODELS[$i]}
# model_tag=${BASE_DIR_NAME[$i]}

# BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/output_data/${RUN_DATE}/${model_tag}
# EVAL_DIR=${BASE_DIR}/eval/bright
# LOG_DIR=${BASE_DIR}/log
# mkdir -p "${EVAL_DIR}" "${LOG_DIR}"

# log_file=${LOG_DIR}/log_bright.log

# echo "########################################" | tee -a "${log_file}"
# echo "Running model: ${model_name}" | tee -a "${log_file}"
# echo "########################################" | tee -a "${log_file}"

# for dataset in "${DATASETS[@]}"
# do

# echo "=======================================" | tee -a "${log_file}"
# echo "Running dataset: ${dataset}" | tee -a "${log_file}"
# echo "=======================================" | tee -a "${log_file}"

# output=${EVAL_DIR}/${dataset}.txt
# jsonl_output=${EVAL_DIR}/${dataset}.jsonl

# python run_rank_llm.py \
#     --retrieval_results_name reasonir_gpt4cot_top100.txt \
#     --model_path "${model_name}" \
#     --window_size ${window_size} \
#     --step_size ${step_size} \
#     --retrieval_num ${retrieval_num} \
#     --num_passes 1 \
#     --reasoning_maxlen 3072 \
#     --retrieval_method reasonir \
#     --use_gpt4cot_retrieval True \
#     --datasets "${dataset}" \
#     --shuffle_candidates False \
#     --prompt_mode ${prompt_mode} \
#     --context_size 32768 \
#     --vllm_batched True \
#     --batch_size 512 \
#     --output "${output}" \
#     --num_gpus ${num_gpus} \
#     --notes "" \
#     --jsonl_output ${jsonl_output} \
#     2>&1 | tee -a "${log_file}"

# done
# done

# ########################################################################################################################################################################################################################
# MODELS=(
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/holiday_train/Qwen3-8B-base-6k_p2_sft_5epoch_holiday_train/model/checkpoint-1060"
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/holiday_train/Qwen3-8B-base-6k_p2_sft_5epoch_holiday_train-6k_p2_RL_20260406_101616/model/checkpoint-150"
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/holiday_train/Qwen3-8B-base-6k_p2_sft_5epoch_holiday_train-6k_p2_RL_20260406_113937/model/checkpoint-150"
# )

# BASE_DIR_NAME=(
# "Qwen3-8B-base-6k_p2_sft_5epoch_holiday_train"
# "Qwen3-8B-base-6k_p2_sft_5epoch_holiday_train-6k_p2_RL_20260406_101616-150"
# "Qwen3-8B-base-6k_p2_sft_5epoch_holiday_train-6k_p2_RL_20260406_113937-150"
# )

# prompt_mode=rank_GPT_qwen3_p2

# for ((i=0;i<${#MODELS[@]};i++))
# do

# model_name=${MODELS[$i]}
# model_tag=${BASE_DIR_NAME[$i]}

# BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/output_data/${RUN_DATE}/${model_tag}
# EVAL_DIR=${BASE_DIR}/eval/bright
# LOG_DIR=${BASE_DIR}/log
# mkdir -p "${EVAL_DIR}" "${LOG_DIR}"

# log_file=${LOG_DIR}/log_bright.log

# echo "########################################" | tee -a "${log_file}"
# echo "Running model: ${model_name}" | tee -a "${log_file}"
# echo "########################################" | tee -a "${log_file}"

# for dataset in "${DATASETS[@]}"
# do

# echo "=======================================" | tee -a "${log_file}"
# echo "Running dataset: ${dataset}" | tee -a "${log_file}"
# echo "=======================================" | tee -a "${log_file}"

# output=${EVAL_DIR}/${dataset}.txt
# jsonl_output=${EVAL_DIR}/${dataset}.jsonl

# python run_rank_llm.py \
#     --retrieval_results_name reasonir_gpt4cot_top100.txt \
#     --model_path "${model_name}" \
#     --window_size ${window_size} \
#     --step_size ${step_size} \
#     --retrieval_num ${retrieval_num} \
#     --num_passes 1 \
#     --reasoning_maxlen 3072 \
#     --retrieval_method reasonir \
#     --use_gpt4cot_retrieval True \
#     --datasets "${dataset}" \
#     --shuffle_candidates False \
#     --prompt_mode ${prompt_mode} \
#     --context_size 32768 \
#     --vllm_batched True \
#     --batch_size 512 \
#     --output "${output}" \
#     --num_gpus ${num_gpus} \
#     --notes "" \
#     --jsonl_output ${jsonl_output} \
#     2>&1 | tee -a "${log_file}"

# done
# done

# echo "All models and datasets finished."

# # 使用 popd 返回到脚本最初执行的目录
# echo "Returning to original directory."
# popd > /dev/null





# #!/bin/bash
# # bash 0_run_rank_llm_lwy_bright.sh


# # 定义 RensonRank 的根目录
# RENSONRANK_BASE_DIR="/opt/nas/p/liwenyan/0_ReasonRank/RensonRank"
# # 使用 pushd 切换到 RensonRank 根目录
# # pushd 会将当前目录保存到目录堆栈，并切换到指定目录
# # > /dev/null 用于抑制 pushd 和 popd 的输出
# echo "Changing directory to: ${RENSONRANK_BASE_DIR}"
# pushd "${RENSONRANK_BASE_DIR}" > /dev/null || { echo "Failed to change directory to ${RENSONRANK_BASE_DIR}"; exit 1; }

# # 锁定GPU为独占模式，防止其他人抢卡
# GPUS=4,5,6,7
# num_gpus=$(echo "$GPUS" | tr ',' '\n' | wc -l)
# # echo "Locking GPUs ${GPUS} to EXCLUSIVE_PROCESS mode"
# # sudo nvidia-smi -i ${GPUS} -c EXCLUSIVE_PROCESS
# # trap "sudo nvidia-smi -i ${GPUS} -c DEFAULT" EXIT
# export CUDA_VISIBLE_DEVICES=${GPUS}

# export VLLM_WORKER_MULTIPROC_METHOD=spawn
# workspace_dir=$(grep "WORKSPACE_DIR" config.py | cut -d "'" -f 2)

# # 时间戳，精确到年月日时分
# RUN_DATE=$(date +"%y%m%d_%H%M")

# DATASETS=('economics' 'earth_science' 'robotics' 'biology' 'psychology' 'stackoverflow' 'sustainable_living' 'leetcode' 'pony' 'aops' 'theoremqa_questions' 'theoremqa_theorems')
# MODELS=(
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260402_ZH/Qwen2.5-7B-Instruct-6k_p1_sft_5epoch_20260401_195542-6k_p1_RL_20260402_174535/model/checkpoint-420"
# )

# BASE_DIR_NAME=(
# "Qwen2.5-7B-Instruct-6k_p1_sft_5epoch_20260401_195542-6k_p1_RL_20260402_174535"
# )

# window_size=20
# step_size=20
# retrieval_num=20
# prompt_mode=rank_GPT_reasoning_p1

# for ((i=0;i<${#MODELS[@]};i++))
# do

# model_name=${MODELS[$i]}
# model_tag=${BASE_DIR_NAME[$i]}

# BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/output_data/${RUN_DATE}/${model_tag}
# EVAL_DIR=${BASE_DIR}/eval/bright
# LOG_DIR=${BASE_DIR}/log
# mkdir -p "${EVAL_DIR}" "${LOG_DIR}"

# log_file=${LOG_DIR}/log_bright.log

# echo "########################################" | tee -a "${log_file}"
# echo "Running model: ${model_name}" | tee -a "${log_file}"
# echo "########################################" | tee -a "${log_file}"

# for dataset in "${DATASETS[@]}"
# do

# echo "=======================================" | tee -a "${log_file}"
# echo "Running dataset: ${dataset}" | tee -a "${log_file}"
# echo "=======================================" | tee -a "${log_file}"

# output=${EVAL_DIR}/${dataset}.txt
# jsonl_output=${EVAL_DIR}/${dataset}.jsonl

# python run_rank_llm.py \
#     --retrieval_results_name reasonir_gpt4cot_top100.txt \
#     --model_path "${model_name}" \
#     --window_size ${window_size} \
#     --step_size ${step_size} \
#     --retrieval_num ${retrieval_num} \
#     --num_passes 1 \
#     --reasoning_maxlen 3072 \
#     --retrieval_method reasonir \
#     --use_gpt4cot_retrieval True \
#     --datasets "${dataset}" \
#     --shuffle_candidates False \
#     --prompt_mode ${prompt_mode} \
#     --context_size 32768 \
#     --vllm_batched True \
#     --batch_size 512 \
#     --output "${output}" \
#     --num_gpus ${num_gpus} \
#     --notes "" \
#     --jsonl_output ${jsonl_output} \
#     2>&1 | tee -a "${log_file}"

# done
# done

# ########################################################################################################################################################################################################################
# MODELS=(
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260402_ZH/Qwen3-8B-base-6k_p1_sft_5epoch_20260401_201106-6k_p1_RL_20260402_230334/model/checkpoint-420"
# )

# BASE_DIR_NAME=(
# "Qwen3-8B-base-6k_p1_sft_5epoch_20260401_201106-6k_p1_RL_20260402_230334"
# )

# prompt_mode=rank_GPT_qwen3_p1

# for ((i=0;i<${#MODELS[@]};i++))
# do

# model_name=${MODELS[$i]}
# model_tag=${BASE_DIR_NAME[$i]}

# BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/output_data/${RUN_DATE}/${model_tag}
# EVAL_DIR=${BASE_DIR}/eval/bright
# LOG_DIR=${BASE_DIR}/log
# mkdir -p "${EVAL_DIR}" "${LOG_DIR}"

# log_file=${LOG_DIR}/log_bright.log

# echo "########################################" | tee -a "${log_file}"
# echo "Running model: ${model_name}" | tee -a "${log_file}"
# echo "########################################" | tee -a "${log_file}"

# for dataset in "${DATASETS[@]}"
# do

# echo "=======================================" | tee -a "${log_file}"
# echo "Running dataset: ${dataset}" | tee -a "${log_file}"
# echo "=======================================" | tee -a "${log_file}"

# output=${EVAL_DIR}/${dataset}.txt
# jsonl_output=${EVAL_DIR}/${dataset}.jsonl

# python run_rank_llm.py \
#     --retrieval_results_name reasonir_gpt4cot_top100.txt \
#     --model_path "${model_name}" \
#     --window_size ${window_size} \
#     --step_size ${step_size} \
#     --retrieval_num ${retrieval_num} \
#     --num_passes 1 \
#     --reasoning_maxlen 3072 \
#     --retrieval_method reasonir \
#     --use_gpt4cot_retrieval True \
#     --datasets "${dataset}" \
#     --shuffle_candidates False \
#     --prompt_mode ${prompt_mode} \
#     --context_size 32768 \
#     --vllm_batched True \
#     --batch_size 512 \
#     --output "${output}" \
#     --num_gpus ${num_gpus} \
#     --notes "" \
#     --jsonl_output ${jsonl_output} \
#     2>&1 | tee -a "${log_file}"

# done
# done

# echo "All models and datasets finished."

# # 使用 popd 返回到脚本最初执行的目录
# echo "Returning to original directory."
# popd > /dev/null






# #!/bin/bash
# # bash 0_run_rank_llm_lwy_bright.sh


# # 定义 RensonRank 的根目录
# RENSONRANK_BASE_DIR="/opt/nas/p/liwenyan/0_ReasonRank/RensonRank"
# # 使用 pushd 切换到 RensonRank 根目录
# # pushd 会将当前目录保存到目录堆栈，并切换到指定目录
# # > /dev/null 用于抑制 pushd 和 popd 的输出
# echo "Changing directory to: ${RENSONRANK_BASE_DIR}"
# pushd "${RENSONRANK_BASE_DIR}" > /dev/null || { echo "Failed to change directory to ${RENSONRANK_BASE_DIR}"; exit 1; }

# # 锁定GPU为独占模式，防止其他人抢卡
# GPUS=4,5,6,7
# num_gpus=$(echo "$GPUS" | tr ',' '\n' | wc -l)
# # echo "Locking GPUs ${GPUS} to EXCLUSIVE_PROCESS mode"
# # sudo nvidia-smi -i ${GPUS} -c EXCLUSIVE_PROCESS
# # trap "sudo nvidia-smi -i ${GPUS} -c DEFAULT" EXIT
# export CUDA_VISIBLE_DEVICES=${GPUS}

# export VLLM_WORKER_MULTIPROC_METHOD=spawn
# workspace_dir=$(grep "WORKSPACE_DIR" config.py | cut -d "'" -f 2)

# # 时间戳，精确到年月日时分
# RUN_DATE=$(date +"%y%m%d_%H%M")

# DATASETS=('economics' 'earth_science' 'robotics' 'biology' 'psychology' 'stackoverflow' 'sustainable_living' 'leetcode' 'pony' 'aops' 'theoremqa_questions' 'theoremqa_theorems')
# MODELS=(
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260401_ZH/Qwen2.5-7B-Instruct-6k_p1_sft_5epoch_20260401_195542/model/checkpoint-1060"
# )

# BASE_DIR_NAME=(
# "Qwen2.5-7B-Instruct-6k_p1_sft_5epoch_20260401_195542"
# )

# window_size=20
# step_size=20
# retrieval_num=20
# prompt_mode=rank_GPT_reasoning_p1

# for ((i=0;i<${#MODELS[@]};i++))
# do

# model_name=${MODELS[$i]}
# model_tag=${BASE_DIR_NAME[$i]}

# BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/output_data/${RUN_DATE}/${model_tag}
# EVAL_DIR=${BASE_DIR}/eval/bright
# LOG_DIR=${BASE_DIR}/log
# mkdir -p "${EVAL_DIR}" "${LOG_DIR}"

# log_file=${LOG_DIR}/log_bright.log

# echo "########################################" | tee -a "${log_file}"
# echo "Running model: ${model_name}" | tee -a "${log_file}"
# echo "########################################" | tee -a "${log_file}"

# for dataset in "${DATASETS[@]}"
# do

# echo "=======================================" | tee -a "${log_file}"
# echo "Running dataset: ${dataset}" | tee -a "${log_file}"
# echo "=======================================" | tee -a "${log_file}"

# output=${EVAL_DIR}/${dataset}.txt
# jsonl_output=${EVAL_DIR}/${dataset}.jsonl

# python run_rank_llm.py \
#     --retrieval_results_name reasonir_gpt4cot_top100.txt \
#     --model_path "${model_name}" \
#     --window_size ${window_size} \
#     --step_size ${step_size} \
#     --retrieval_num ${retrieval_num} \
#     --num_passes 1 \
#     --reasoning_maxlen 3072 \
#     --retrieval_method reasonir \
#     --use_gpt4cot_retrieval True \
#     --datasets "${dataset}" \
#     --shuffle_candidates False \
#     --prompt_mode ${prompt_mode} \
#     --context_size 32768 \
#     --vllm_batched True \
#     --batch_size 512 \
#     --output "${output}" \
#     --num_gpus ${num_gpus} \
#     --notes "" \
#     --jsonl_output ${jsonl_output} \
#     2>&1 | tee -a "${log_file}"

# done
# done

# ########################################################################################################################################################################################################################
# MODELS=(
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260401_ZH/Qwen3-8B-base-6k_p1_sft_5epoch_20260401_201106/model/checkpoint-1060"
# )

# BASE_DIR_NAME=(
# "Qwen3-8B-base-6k_p1_sft_5epoch_20260401_201106"
# )

# prompt_mode=rank_GPT_qwen3_p1

# for ((i=0;i<${#MODELS[@]};i++))
# do

# model_name=${MODELS[$i]}
# model_tag=${BASE_DIR_NAME[$i]}

# BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/output_data/${RUN_DATE}/${model_tag}
# EVAL_DIR=${BASE_DIR}/eval/bright
# LOG_DIR=${BASE_DIR}/log
# mkdir -p "${EVAL_DIR}" "${LOG_DIR}"

# log_file=${LOG_DIR}/log_bright.log

# echo "########################################" | tee -a "${log_file}"
# echo "Running model: ${model_name}" | tee -a "${log_file}"
# echo "########################################" | tee -a "${log_file}"

# for dataset in "${DATASETS[@]}"
# do

# echo "=======================================" | tee -a "${log_file}"
# echo "Running dataset: ${dataset}" | tee -a "${log_file}"
# echo "=======================================" | tee -a "${log_file}"

# output=${EVAL_DIR}/${dataset}.txt
# jsonl_output=${EVAL_DIR}/${dataset}.jsonl

# python run_rank_llm.py \
#     --retrieval_results_name reasonir_gpt4cot_top100.txt \
#     --model_path "${model_name}" \
#     --window_size ${window_size} \
#     --step_size ${step_size} \
#     --retrieval_num ${retrieval_num} \
#     --num_passes 1 \
#     --reasoning_maxlen 3072 \
#     --retrieval_method reasonir \
#     --use_gpt4cot_retrieval True \
#     --datasets "${dataset}" \
#     --shuffle_candidates False \
#     --prompt_mode ${prompt_mode} \
#     --context_size 32768 \
#     --vllm_batched True \
#     --batch_size 512 \
#     --output "${output}" \
#     --num_gpus ${num_gpus} \
#     --notes "" \
#     --jsonl_output ${jsonl_output} \
#     2>&1 | tee -a "${log_file}"

# done
# done

# echo "All models and datasets finished."

# # 使用 popd 返回到脚本最初执行的目录
# echo "Returning to original directory."
# popd > /dev/null






# #!/bin/bash

# # 定义 RensonRank 的根目录
# RENSONRANK_BASE_DIR="/opt/nas/p/liwenyan/0_ReasonRank/RensonRank"
# # 使用 pushd 切换到 RensonRank 根目录
# # pushd 会将当前目录保存到目录堆栈，并切换到指定目录
# # > /dev/null 用于抑制 pushd 和 popd 的输出
# echo "Changing directory to: ${RENSONRANK_BASE_DIR}"
# pushd "${RENSONRANK_BASE_DIR}" > /dev/null || { echo "Failed to change directory to ${RENSONRANK_BASE_DIR}"; exit 1; }

# # 锁定GPU为独占模式，防止其他人抢卡
# GPUS=4,5,6,7
# num_gpus=$(echo "$GPUS" | tr ',' '\n' | wc -l)
# # echo "Locking GPUs ${GPUS} to EXCLUSIVE_PROCESS mode"
# # sudo nvidia-smi -i ${GPUS} -c EXCLUSIVE_PROCESS
# # trap "sudo nvidia-smi -i ${GPUS} -c DEFAULT" EXIT
# export CUDA_VISIBLE_DEVICES=${GPUS}

# export VLLM_WORKER_MULTIPROC_METHOD=spawn
# workspace_dir=$(grep "WORKSPACE_DIR" config.py | cut -d "'" -f 2)

# # 时间戳，精确到年月日时分
# RUN_DATE=$(date +"%y%m%d_%H%M")

# DATASETS=('economics' 'earth_science' 'robotics' 'biology' 'psychology' 'stackoverflow' 'sustainable_living' 'leetcode' 'pony' 'aops' 'theoremqa_questions' 'theoremqa_theorems')
# MODELS=(
# /opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260330_ZH/Qwen2.5-7B-Instruct-6k_sft_5epoch_20260330_204024/model/checkpoint-1060
# /opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260331_ZH/Qwen2.5-7B-Instruct-6k_sft_5epoch_20260330_204024-6k_RL_20260331_174030/model/checkpoint-420
# /opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260330_ZH/Qwen2.5-7B-Instruct-6k_sft_5epoch_20260330_204024/model/checkpoint-848
# /opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260330_ZH/Qwen2.5-7B-Instruct-6k_sft_5epoch_20260330_204024/model/checkpoint-636
# /opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260330_ZH/Qwen2.5-7B-Instruct-6k_sft_5epoch_20260330_204024/model/checkpoint-424
# /opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260330_ZH/Qwen2.5-7B-Instruct-6k_sft_5epoch_20260330_204024/model/checkpoint-212
# )

# BASE_DIR_NAME=(
# Qwen2.5-7B-Instruct-6k_sft_5epoch_20260330_204024-1060
# Qwen2.5-7B-Instruct-6k_sft_5epoch_20260330_204024-6k_RL_20260331_174030
# Qwen2.5-7B-Instruct-6k_sft_5epoch_20260330_204024-848
# Qwen2.5-7B-Instruct-6k_sft_5epoch_20260330_204024-636
# Qwen2.5-7B-Instruct-6k_sft_5epoch_20260330_204024-424
# Qwen2.5-7B-Instruct-6k_sft_5epoch_20260330_204024-212
# )

# window_size=20
# step_size=20
# retrieval_num=20
# prompt_mode=rank_GPT_reasoning

# for ((i=0;i<${#MODELS[@]};i++))
# do

# model_name=${MODELS[$i]}
# model_tag=${BASE_DIR_NAME[$i]}

# BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/output_data/${RUN_DATE}/${model_tag}
# EVAL_DIR=${BASE_DIR}/eval/bright
# LOG_DIR=${BASE_DIR}/log
# mkdir -p "${EVAL_DIR}" "${LOG_DIR}"

# log_file=${LOG_DIR}/log_bright.log

# echo "########################################" | tee -a "${log_file}"
# echo "Running model: ${model_name}" | tee -a "${log_file}"
# echo "########################################" | tee -a "${log_file}"

# for dataset in "${DATASETS[@]}"
# do

# echo "=======================================" | tee -a "${log_file}"
# echo "Running dataset: ${dataset}" | tee -a "${log_file}"
# echo "=======================================" | tee -a "${log_file}"

# output=${EVAL_DIR}/${dataset}.txt
# jsonl_output=${EVAL_DIR}/${dataset}.jsonl

# python run_rank_llm.py \
#     --retrieval_results_name reasonir_gpt4cot_top100.txt \
#     --model_path "${model_name}" \
#     --window_size ${window_size} \
#     --step_size ${step_size} \
#     --retrieval_num ${retrieval_num} \
#     --num_passes 1 \
#     --reasoning_maxlen 3072 \
#     --retrieval_method reasonir \
#     --use_gpt4cot_retrieval True \
#     --datasets "${dataset}" \
#     --shuffle_candidates False \
#     --prompt_mode ${prompt_mode} \
#     --context_size 32768 \
#     --vllm_batched True \
#     --batch_size 512 \
#     --output "${output}" \
#     --num_gpus ${num_gpus} \
#     --notes "" \
#     --jsonl_output ${jsonl_output} \
#     2>&1 | tee -a "${log_file}"

# done
# done

# ########################################################################################################################################################################################################################
# DATASETS=('economics' 'earth_science' 'robotics' 'biology' 'psychology' 'stackoverflow' 'sustainable_living' 'leetcode' 'pony' 'aops' 'theoremqa_questions' 'theoremqa_theorems')
# MODELS=(
# /opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260331_ZH/Qwen3-8B-base-6k_sft_5epoch_20260331_040831/model/checkpoint-1060
# /opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260331_ZH/Qwen3-8B-base-6k_sft_5epoch_20260331_040831/model/checkpoint-848
# /opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260331_ZH/Qwen3-8B-base-6k_sft_5epoch_20260331_040831/model/checkpoint-636
# /opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260331_ZH/Qwen3-8B-base-6k_sft_5epoch_20260331_040831/model/checkpoint-424
# /opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260331_ZH/Qwen3-8B-base-6k_sft_5epoch_20260331_040831/model/checkpoint-212
# )

# BASE_DIR_NAME=(
# Qwen3-8B-base-6k_sft_5epoch_20260331_040831-1060
# Qwen3-8B-base-6k_sft_5epoch_20260331_040831-848
# Qwen3-8B-base-6k_sft_5epoch_20260331_040831-636
# Qwen3-8B-base-6k_sft_5epoch_20260331_040831-424
# Qwen3-8B-base-6k_sft_5epoch_20260331_040831-212
# )

# prompt_mode=rank_GPT_qwen3

# for ((i=0;i<${#MODELS[@]};i++))
# do

# model_name=${MODELS[$i]}
# model_tag=${BASE_DIR_NAME[$i]}

# BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/output_data/${RUN_DATE}/${model_tag}
# EVAL_DIR=${BASE_DIR}/eval/bright
# LOG_DIR=${BASE_DIR}/log
# mkdir -p "${EVAL_DIR}" "${LOG_DIR}"

# log_file=${LOG_DIR}/log_bright.log

# echo "########################################" | tee -a "${log_file}"
# echo "Running model: ${model_name}" | tee -a "${log_file}"
# echo "########################################" | tee -a "${log_file}"

# for dataset in "${DATASETS[@]}"
# do

# echo "=======================================" | tee -a "${log_file}"
# echo "Running dataset: ${dataset}" | tee -a "${log_file}"
# echo "=======================================" | tee -a "${log_file}"

# output=${EVAL_DIR}/${dataset}.txt
# jsonl_output=${EVAL_DIR}/${dataset}.jsonl

# python run_rank_llm.py \
#     --retrieval_results_name reasonir_gpt4cot_top100.txt \
#     --model_path "${model_name}" \
#     --window_size ${window_size} \
#     --step_size ${step_size} \
#     --retrieval_num ${retrieval_num} \
#     --num_passes 1 \
#     --reasoning_maxlen 3072 \
#     --retrieval_method reasonir \
#     --use_gpt4cot_retrieval True \
#     --datasets "${dataset}" \
#     --shuffle_candidates False \
#     --prompt_mode ${prompt_mode} \
#     --context_size 32768 \
#     --vllm_batched True \
#     --batch_size 512 \
#     --output "${output}" \
#     --num_gpus ${num_gpus} \
#     --notes "" \
#     --jsonl_output ${jsonl_output} \
#     2>&1 | tee -a "${log_file}"

# done
# done

# echo "All models and datasets finished."

# # 使用 popd 返回到脚本最初执行的目录
# echo "Returning to original directory."
# popd > /dev/null








# #!/bin/bash

# # 定义 RensonRank 的根目录
# RENSONRANK_BASE_DIR="/opt/nas/p/liwenyan/0_ReasonRank/RensonRank"
# # 使用 pushd 切换到 RensonRank 根目录
# # pushd 会将当前目录保存到目录堆栈，并切换到指定目录
# # > /dev/null 用于抑制 pushd 和 popd 的输出
# echo "Changing directory to: ${RENSONRANK_BASE_DIR}"
# pushd "${RENSONRANK_BASE_DIR}" > /dev/null || { echo "Failed to change directory to ${RENSONRANK_BASE_DIR}"; exit 1; }

# # 锁定GPU为独占模式，防止其他人抢卡
# GPUS=0,1,2,3
# num_gpus=$(echo "$GPUS" | tr ',' '\n' | wc -l)
# # echo "Locking GPUs ${GPUS} to EXCLUSIVE_PROCESS mode"
# # sudo nvidia-smi -i ${GPUS} -c EXCLUSIVE_PROCESS
# # trap "sudo nvidia-smi -i ${GPUS} -c DEFAULT" EXIT
# export CUDA_VISIBLE_DEVICES=${GPUS}

# export VLLM_WORKER_MULTIPROC_METHOD=spawn
# workspace_dir=$(grep "WORKSPACE_DIR" config.py | cut -d "'" -f 2)

# # 时间戳，精确到年月日时分
# RUN_DATE=$(date +"%y%m%d_%H%M")

# DATASETS=('sustainable_living' 'leetcode' 'theoremqa_questions' 'theoremqa_theorems')
# MODELS=(
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260317_ZH/Qwen2.5-32B-Instruct-reasonrank_sft-data-lwy_20260317_120312/model/merge_20260317_120312"
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260325_ZH/Qwen2.5-7B-Instruct-13k_sft_5epoch_20260325_221318/model/checkpoint-424-old"
# )

# BASE_DIR_NAME=(
# "Qwen2.5-32B-Instruct-reasonrank_sft-data-lwy_20260317_120312"
# "Qwen2.5-7B-Instruct-13k_sft_5epoch_20260325_221318_424step"
# )

# window_size=20
# step_size=20
# retrieval_num=20
# prompt_mode=rank_GPT_reasoning

# for ((i=0;i<${#MODELS[@]};i++))
# do

# model_name=${MODELS[$i]}
# model_tag=${BASE_DIR_NAME[$i]}

# BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/output_data/${RUN_DATE}/${model_tag}
# EVAL_DIR=${BASE_DIR}/eval/bright
# LOG_DIR=${BASE_DIR}/log
# mkdir -p "${EVAL_DIR}" "${LOG_DIR}"

# log_file=${LOG_DIR}/log_bright.log

# echo "########################################" | tee -a "${log_file}"
# echo "Running model: ${model_name}" | tee -a "${log_file}"
# echo "########################################" | tee -a "${log_file}"

# for dataset in "${DATASETS[@]}"
# do

# echo "=======================================" | tee -a "${log_file}"
# echo "Running dataset: ${dataset}" | tee -a "${log_file}"
# echo "=======================================" | tee -a "${log_file}"

# output=${EVAL_DIR}/${dataset}.txt
# jsonl_output=${EVAL_DIR}/${dataset}.jsonl

# python run_rank_llm.py \
#     --retrieval_results_name reasonir_gpt4cot_top100.txt \
#     --model_path "${model_name}" \
#     --window_size ${window_size} \
#     --step_size ${step_size} \
#     --retrieval_num ${retrieval_num} \
#     --num_passes 1 \
#     --reasoning_maxlen 3072 \
#     --retrieval_method reasonir \
#     --use_gpt4cot_retrieval True \
#     --datasets "${dataset}" \
#     --shuffle_candidates False \
#     --prompt_mode ${prompt_mode} \
#     --context_size 32768 \
#     --vllm_batched True \
#     --batch_size 512 \
#     --output "${output}" \
#     --num_gpus ${num_gpus} \
#     --notes "" \
#     --jsonl_output ${jsonl_output} \
#     2>&1 | tee -a "${log_file}"

# done
# done

# ########################################################################################################################################################################################################################
# DATASETS=('economics' 'earth_science' 'robotics' 'biology' 'psychology' 'stackoverflow' 'sustainable_living' 'leetcode' 'pony' 'aops' 'theoremqa_questions' 'theoremqa_theorems')
# MODELS=(
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260326_ZH/Qwen3-8B-base-13k_sft_5epoch_20260326_171059/model/checkpoint-1272"
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260326_ZH/Qwen3-8B-base-13k_sft_5epoch_20260326_171059/model/checkpoint-1696"
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260326_ZH/Qwen3-8B-base-13k_sft_5epoch_20260326_171059/model/checkpoint-2120"
# )

# BASE_DIR_NAME=(
# "Qwen3-8B-base-13k_sft_5epoch_20260326_171059-1272step"
# "Qwen3-8B-base-13k_sft_5epoch_20260326_171059-1696step"
# "Qwen3-8B-base-13k_sft_5epoch_20260326_171059-2120step"
# )

# prompt_mode=rank_GPT_qwen3

# for ((i=0;i<${#MODELS[@]};i++))
# do

# model_name=${MODELS[$i]}
# model_tag=${BASE_DIR_NAME[$i]}

# BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/output_data/${RUN_DATE}/${model_tag}
# EVAL_DIR=${BASE_DIR}/eval/bright
# LOG_DIR=${BASE_DIR}/log
# mkdir -p "${EVAL_DIR}" "${LOG_DIR}"

# log_file=${LOG_DIR}/log_bright.log

# echo "########################################" | tee -a "${log_file}"
# echo "Running model: ${model_name}" | tee -a "${log_file}"
# echo "########################################" | tee -a "${log_file}"

# for dataset in "${DATASETS[@]}"
# do

# echo "=======================================" | tee -a "${log_file}"
# echo "Running dataset: ${dataset}" | tee -a "${log_file}"
# echo "=======================================" | tee -a "${log_file}"

# output=${EVAL_DIR}/${dataset}.txt
# jsonl_output=${EVAL_DIR}/${dataset}.jsonl

# python run_rank_llm.py \
#     --retrieval_results_name reasonir_gpt4cot_top100.txt \
#     --model_path "${model_name}" \
#     --window_size ${window_size} \
#     --step_size ${step_size} \
#     --retrieval_num ${retrieval_num} \
#     --num_passes 1 \
#     --reasoning_maxlen 3072 \
#     --retrieval_method reasonir \
#     --use_gpt4cot_retrieval True \
#     --datasets "${dataset}" \
#     --shuffle_candidates False \
#     --prompt_mode ${prompt_mode} \
#     --context_size 32768 \
#     --vllm_batched True \
#     --batch_size 512 \
#     --output "${output}" \
#     --num_gpus ${num_gpus} \
#     --notes "" \
#     --jsonl_output ${jsonl_output} \
#     2>&1 | tee -a "${log_file}"

# done
# done

# echo "All models and datasets finished."

# # 使用 popd 返回到脚本最初执行的目录
# echo "Returning to original directory."
# popd > /dev/null





# #!/bin/bash

# # 定义 RensonRank 的根目录
# RENSONRANK_BASE_DIR="/opt/nas/p/liwenyan/0_ReasonRank/RensonRank"
# # 使用 pushd 切换到 RensonRank 根目录
# # pushd 会将当前目录保存到目录堆栈，并切换到指定目录
# # > /dev/null 用于抑制 pushd 和 popd 的输出
# echo "Changing directory to: ${RENSONRANK_BASE_DIR}"
# pushd "${RENSONRANK_BASE_DIR}" > /dev/null || { echo "Failed to change directory to ${RENSONRANK_BASE_DIR}"; exit 1; }

# # 锁定GPU为独占模式，防止其他人抢卡
# GPUS=0,1,2,3
# num_gpus=$(echo "$GPUS" | tr ',' '\n' | wc -l)
# # echo "Locking GPUs ${GPUS} to EXCLUSIVE_PROCESS mode"
# # sudo nvidia-smi -i ${GPUS} -c EXCLUSIVE_PROCESS
# # trap "sudo nvidia-smi -i ${GPUS} -c DEFAULT" EXIT
# export CUDA_VISIBLE_DEVICES=${GPUS}

# export VLLM_WORKER_MULTIPROC_METHOD=spawn
# workspace_dir=$(grep "WORKSPACE_DIR" config.py | cut -d "'" -f 2)

# # 时间戳，精确到年月日时分
# RUN_DATE=$(date +"%y%m%d_%H%M")

# DATASETS=('economics' 'earth_science' 'robotics' 'biology' 'psychology' 'stackoverflow' 'sustainable_living' 'leetcode' 'pony' 'aops' 'theoremqa_questions' 'theoremqa_theorems')

# # "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260317_ZH/Qwen2.5-32B-Instruct-reasonrank_sft-data-lwy_20260317_120312/model/merge_20260317_120312"
# MODELS=(
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260325_ZH/Qwen2.5-7B-Instruct-13k_sft_5epoch_20260325_221318/model/checkpoint-424-old"
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260325_ZH/Qwen2.5-7B-Instruct-13k_sft_5epoch_20260325_221318/model/checkpoint-848-old"
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260325_ZH/Qwen2.5-7B-Instruct-13k_sft_5epoch_20260325_221318/model/checkpoint-1272-old"
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260325_ZH/Qwen2.5-7B-Instruct-13k_sft_5epoch_20260325_221318/model/checkpoint-1696-old"
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260317_ZH/Qwen2.5-7B-Instruct-RL_WITHOUT_SFT_20260317_203127/model/checkpoint-420"
# )

# # "Qwen2.5-32B-Instruct-reasonrank_sft-data-lwy_20260317_120312"
# BASE_DIR_NAME=(
# "Qwen2.5-7B-Instruct-13k_sft_5epoch_20260325_221318_424step"
# "Qwen2.5-7B-Instruct-13k_sft_5epoch_20260325_221318_848step"
# "Qwen2.5-7B-Instruct-13k_sft_5epoch_20260325_221318_1272step"
# "Qwen2.5-7B-Instruct-13k_sft_5epoch_20260325_221318_1696step"
# "Qwen2.5-7B-Instruct-RL_WITHOUT_SFT_20260317_203127"
# )

# window_size=20
# step_size=20
# retrieval_num=20
# prompt_mode=rank_GPT_reasoning

# for ((i=0;i<${#MODELS[@]};i++))
# do

# model_name=${MODELS[$i]}
# model_tag=${BASE_DIR_NAME[$i]}

# BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/output_data/${RUN_DATE}/${model_tag}
# EVAL_DIR=${BASE_DIR}/eval/bright
# LOG_DIR=${BASE_DIR}/log
# mkdir -p "${EVAL_DIR}" "${LOG_DIR}"

# log_file=${LOG_DIR}/log_bright.log

# echo "########################################" | tee -a "${log_file}"
# echo "Running model: ${model_name}" | tee -a "${log_file}"
# echo "########################################" | tee -a "${log_file}"

# for dataset in "${DATASETS[@]}"
# do

# echo "=======================================" | tee -a "${log_file}"
# echo "Running dataset: ${dataset}" | tee -a "${log_file}"
# echo "=======================================" | tee -a "${log_file}"

# output=${EVAL_DIR}/${dataset}.txt
# jsonl_output=${EVAL_DIR}/${dataset}.jsonl

# python run_rank_llm.py \
#     --retrieval_results_name reasonir_gpt4cot_top100.txt \
#     --model_path "${model_name}" \
#     --window_size ${window_size} \
#     --step_size ${step_size} \
#     --retrieval_num ${retrieval_num} \
#     --num_passes 1 \
#     --reasoning_maxlen 3072 \
#     --retrieval_method reasonir \
#     --use_gpt4cot_retrieval True \
#     --datasets "${dataset}" \
#     --shuffle_candidates False \
#     --prompt_mode ${prompt_mode} \
#     --context_size 32768 \
#     --vllm_batched True \
#     --batch_size 512 \
#     --output "${output}" \
#     --num_gpus ${num_gpus} \
#     --notes "" \
#     --jsonl_output ${jsonl_output} \
#     2>&1 | tee -a "${log_file}"

# done
# done

# ########################################################################################################################################################################################################################

# MODELS=(
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260326_ZH/Qwen3-8B-base-13k_sft_5epoch_20260326_171059/model/checkpoint-424"
# "/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260326_ZH/Qwen3-8B-base-13k_sft_5epoch_20260326_171059/model/checkpoint-848"
# )

# BASE_DIR_NAME=(
# "Qwen3-8B-base-13k_sft_5epoch_20260326_171059-424step"
# "Qwen3-8B-base-13k_sft_5epoch_20260326_171059-848step"
# )

# prompt_mode=rank_GPT_qwen3

# for ((i=0;i<${#MODELS[@]};i++))
# do

# model_name=${MODELS[$i]}
# model_tag=${BASE_DIR_NAME[$i]}

# BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/output_data/${RUN_DATE}/${model_tag}
# EVAL_DIR=${BASE_DIR}/eval/bright
# LOG_DIR=${BASE_DIR}/log
# mkdir -p "${EVAL_DIR}" "${LOG_DIR}"

# log_file=${LOG_DIR}/log_bright.log

# echo "########################################" | tee -a "${log_file}"
# echo "Running model: ${model_name}" | tee -a "${log_file}"
# echo "########################################" | tee -a "${log_file}"

# for dataset in "${DATASETS[@]}"
# do

# echo "=======================================" | tee -a "${log_file}"
# echo "Running dataset: ${dataset}" | tee -a "${log_file}"
# echo "=======================================" | tee -a "${log_file}"

# output=${EVAL_DIR}/${dataset}.txt
# jsonl_output=${EVAL_DIR}/${dataset}.jsonl

# python run_rank_llm.py \
#     --retrieval_results_name reasonir_gpt4cot_top100.txt \
#     --model_path "${model_name}" \
#     --window_size ${window_size} \
#     --step_size ${step_size} \
#     --retrieval_num ${retrieval_num} \
#     --num_passes 1 \
#     --reasoning_maxlen 3072 \
#     --retrieval_method reasonir \
#     --use_gpt4cot_retrieval True \
#     --datasets "${dataset}" \
#     --shuffle_candidates False \
#     --prompt_mode ${prompt_mode} \
#     --context_size 32768 \
#     --vllm_batched True \
#     --batch_size 512 \
#     --output "${output}" \
#     --num_gpus ${num_gpus} \
#     --notes "" \
#     --jsonl_output ${jsonl_output} \
#     2>&1 | tee -a "${log_file}"

# done
# done

# echo "All models and datasets finished."

# # 使用 popd 返回到脚本最初执行的目录
# echo "Returning to original directory."
# popd > /dev/null















# ======================================================================================================================================================================================

# #!/bin/bash

# # 定义 RensonRank 的根目录
# RENSONRANK_BASE_DIR="/opt/nas/p/liwenyan/0_ReasonRank/RensonRank"
# # 使用 pushd 切换到 RensonRank 根目录
# # pushd 会将当前目录保存到目录堆栈，并切换到指定目录
# # > /dev/null 用于抑制 pushd 和 popd 的输出
# echo "Changing directory to: ${RENSONRANK_BASE_DIR}"
# pushd "${RENSONRANK_BASE_DIR}" > /dev/null || { echo "Failed to change directory to ${RENSONRANK_BASE_DIR}"; exit 1; }

# # 锁定GPU为独占模式，防止其他人抢卡
# GPUS=4,5,6,7
# num_gpus=$(echo "$GPUS" | tr ',' '\n' | wc -l)
# # echo "Locking GPUs ${GPUS} to EXCLUSIVE_PROCESS mode"
# # sudo nvidia-smi -i ${GPUS} -c EXCLUSIVE_PROCESS
# # trap "sudo nvidia-smi -i ${GPUS} -c DEFAULT" EXIT
# export CUDA_VISIBLE_DEVICES=${GPUS}

# export VLLM_WORKER_MULTIPROC_METHOD=spawn
# workspace_dir=$(grep "WORKSPACE_DIR" config.py | cut -d "'" -f 2)

# # 时间戳，精确到年月日时分
# RUN_DATE=$(date +"%y%m%d_%H%M")

# DATASETS=('economics' 'earth_science' 'robotics' 'biology' 'psychology' 'stackoverflow' 'sustainable_living' 'leetcode' 'pony' 'aops' 'theoremqa_questions' 'theoremqa_theorems')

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

# window_size=20
# step_size=20
# retrieval_num=20
# prompt_mode=rank_GPT_reasoning

# for ((i=0;i<${#MODELS[@]};i++))
# do

# model_name=${MODELS[$i]}
# model_tag=${BASE_DIR_NAME[$i]}

# BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/output_data/${RUN_DATE}/${model_tag}
# EVAL_DIR=${BASE_DIR}/eval/bright
# LOG_DIR=${BASE_DIR}/log
# mkdir -p "${EVAL_DIR}" "${LOG_DIR}"

# log_file=${LOG_DIR}/log_bright.log

# echo "########################################" | tee -a "${log_file}"
# echo "Running model: ${model_name}" | tee -a "${log_file}"
# echo "########################################" | tee -a "${log_file}"

# for dataset in "${DATASETS[@]}"
# do

# echo "=======================================" | tee -a "${log_file}"
# echo "Running dataset: ${dataset}" | tee -a "${log_file}"
# echo "=======================================" | tee -a "${log_file}"

# output=${EVAL_DIR}/${dataset}.txt
# jsonl_output=${EVAL_DIR}/${dataset}.jsonl

# python run_rank_llm.py \
#     --retrieval_results_name reasonir_gpt4cot_top100.txt \
#     --model_path "${model_name}" \
#     --window_size ${window_size} \
#     --step_size ${step_size} \
#     --retrieval_num ${retrieval_num} \
#     --num_passes 1 \
#     --reasoning_maxlen 3072 \
#     --retrieval_method reasonir \
#     --use_gpt4cot_retrieval True \
#     --datasets "${dataset}" \
#     --shuffle_candidates False \
#     --prompt_mode ${prompt_mode} \
#     --context_size 32768 \
#     --vllm_batched True \
#     --batch_size 512 \
#     --output "${output}" \
#     --num_gpus ${num_gpus} \
#     --notes "" \
#     --jsonl_output ${jsonl_output} \
#     2>&1 | tee -a "${log_file}"

# done
# done

# echo "All models and datasets finished."

# ########################################################################################################################################################################################################################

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

# prompt_mode=rank_GPT_qwen3

# for ((i=0;i<${#MODELS[@]};i++))
# do

# model_name=${MODELS[$i]}
# model_tag=${BASE_DIR_NAME[$i]}

# BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/output_data/${RUN_DATE}/${model_tag}
# EVAL_DIR=${BASE_DIR}/eval/bright
# LOG_DIR=${BASE_DIR}/log
# mkdir -p "${EVAL_DIR}" "${LOG_DIR}"

# log_file=${LOG_DIR}/log_bright.log

# echo "########################################" | tee -a "${log_file}"
# echo "Running model: ${model_name}" | tee -a "${log_file}"
# echo "########################################" | tee -a "${log_file}"

# for dataset in "${DATASETS[@]}"
# do

# echo "=======================================" | tee -a "${log_file}"
# echo "Running dataset: ${dataset}" | tee -a "${log_file}"
# echo "=======================================" | tee -a "${log_file}"

# output=${EVAL_DIR}/${dataset}.txt
# jsonl_output=${EVAL_DIR}/${dataset}.jsonl

# python run_rank_llm.py \
#     --retrieval_results_name reasonir_gpt4cot_top100.txt \
#     --model_path "${model_name}" \
#     --window_size ${window_size} \
#     --step_size ${step_size} \
#     --retrieval_num ${retrieval_num} \
#     --num_passes 1 \
#     --reasoning_maxlen 3072 \
#     --retrieval_method reasonir \
#     --use_gpt4cot_retrieval True \
#     --datasets "${dataset}" \
#     --shuffle_candidates False \
#     --prompt_mode ${prompt_mode} \
#     --context_size 32768 \
#     --vllm_batched True \
#     --batch_size 512 \
#     --output "${output}" \
#     --num_gpus ${num_gpus} \
#     --notes "" \
#     --jsonl_output ${jsonl_output} \
#     2>&1 | tee -a "${log_file}"

# done
# done

# echo "All models and datasets finished."

# # 使用 popd 返回到脚本最初执行的目录
# echo "Returning to original directory."
# popd > /dev/null