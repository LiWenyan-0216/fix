#!/bin/bash

export CUDA_VISIBLE_DEVICES=4,5,6,7
export VLLM_WORKER_MULTIPROC_METHOD=spawn

workspace_dir=$(grep "WORKSPACE_DIR" config.py | cut -d "'" -f 2)

################ evaluate reasonrank-8B (Qwen3-8B based) using ReasonIR retrieval (set prompt_mode as rank_GPT_qwen3) #################
# BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260310_ZH
BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260316_ZH/Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927_RL
EVAL_DIR=${BASE_DIR}/eval
LOG_DIR=${BASE_DIR}/log
mkdir -p ${EVAL_DIR} ${LOG_DIR}
window_size=20
# model_name=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260310_ZH/checkpoint-840
model_name=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260316_ZH/Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927_RL/model/checkpoint-420

log_file=${LOG_DIR}/log_260316_for循环处理数据集.log
DATASETS=('economics' 'earth_science' 'robotics' 'biology' 'psychology' 'stackoverflow' 'sustainable_living' 'leetcode' 'pony' 'aops' 'theoremqa_questions' 'theoremqa_theorems')

for dataset in "${DATASETS[@]}"
do

echo "=======================================" | tee -a ${log_file}
echo "Running dataset: ${dataset}" | tee -a ${log_file}
echo "=======================================" | tee -a ${log_file}

output=${EVAL_DIR}/${dataset}.txt

python run_rank_llm.py \
    --model_path ${model_name} \
    --window_size ${window_size} \
    --step_size 10 \
    --retrieval_num 100 \
    --num_passes 1 \
    --reasoning_maxlen 3072 \
    --retrieval_method reasonir \
    --use_gpt4cot_retrieval True \
    --datasets ${dataset} \
    --shuffle_candidates False \
    --prompt_mode rank_GPT_qwen3 \
    --context_size 32768 \
    --vllm_batched True \
    --batch_size 512 \
    --output "${output}" \
    --num_gpus 4 \
    --notes "" \
    2>&1 | tee -a ${log_file}

done

echo "All datasets finished." | tee -a ${log_file}


# export CUDA_VISIBLE_DEVICES=0,1,2,3
# export VLLM_WORKER_MULTIPROC_METHOD=spawn
# workspace_dir=$(grep "WORKSPACE_DIR" config.py | cut -d "'" -f 2)


# ################ evaluate reasonrank-8B (Qwen3-8B based) using ReasonIR retrieval (set prompt_mode as rank_GPT_qwen3) #################
# window_size=20
# model_name=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260310_ZH/checkpoint-840
# output=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260310_ZH/eval/eval_保存输入输出.txt
# DATASETS=('economics' 'earth_science' 'robotics' 'biology' 'psychology' 'stackoverflow' 'sustainable_living' 'leetcode' 'pony' 'aops' 'theoremqa_questions' 'theoremqa_theorems')
# log_file=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260310_ZH/log/log_保存输入输出.log
# excel_output=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260310_ZH/eval/测试结果_保存输入输出.xlsx

# python run_rank_llm.py \
#     --model_path ${model_name} \
#     --window_size $window_size \
#     --step_size 10 \
#     --retrieval_num 100 \
#     --num_passes 1 \
#     --reasoning_maxlen 3072 \
#     --retrieval_method reasonir \
#     --use_gpt4cot_retrieval True \
#     --datasets ${DATASETS[@]} \
#     --shuffle_candidates False \
#     --prompt_mode rank_GPT_qwen3 \
#     --context_size 32768 \
#     --vllm_batched True \
#     --batch_size 512 \
#     --output "${output}" \
#     --num_gpus 4 \
#     --notes "" \
#     --excel_output ${excel_output} \
#     2>&1 | tee ${log_file}



