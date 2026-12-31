#!/bin/bash

export CUDA_VISIBLE_DEVICES=4,5,6,7
export VLLM_WORKER_MULTIPROC_METHOD=spawn
workspace_dir=$(grep "WORKSPACE_DIR" config.py | cut -d "'" -f 2)

BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260316_ZH/Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927_RL
EVAL_DIR=${BASE_DIR}/eval/bright
LOG_DIR=${BASE_DIR}/log
mkdir -p ${EVAL_DIR} ${LOG_DIR}
window_size=20
model_name=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260316_ZH/Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927_RL/model/checkpoint-420

log_file=${LOG_DIR}/log_260317_for循环处理数据集_bright.log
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
    --prompt_mode rank_GPT_reasoning \
    --context_size 32768 \
    --vllm_batched True \
    --batch_size 512 \
    --output "${output}" \
    --num_gpus 4 \
    --notes "" \
    2>&1 | tee -a ${log_file}

done

echo "All datasets finished." | tee -a ${log_file}













# # export CUDA_VISIBLE_DEVICES=1,2,3,7
# export CUDA_VISIBLE_DEVICES=2,3,4,5
# export VLLM_WORKER_MULTIPROC_METHOD=spawn
# workspace_dir=$(grep "WORKSPACE_DIR" config.py | cut -d "'" -f 2)

# # /opt/nas/p/liwenyan/0_ReasonRank
# # all datasets:
# # DATASETS=('dl19' 'dl20' 'covid' 'dbpedia' 'scifact' 'nfcorpus' 'signal' 'robust04' 'news')
# # DATASETS=('economics' 'earth_science' 'robotics' 'biology' 'psychology' 'stackoverflow' 'sustainable_living' 'leetcode' 'pony' 'aops' 'theoremqa_questions' 'theoremqa_theorems')
# # DATASETS=('r2med_Biology' 'r2med_Bioinformatics' 'r2med_Medical-Sciences' 'r2med_MedXpertQA-Exam' 'r2med_MedQA-Diag' 'r2med_PMC-Treatment' 'r2med_PMC-Clinical' 'r2med_IIYi-Clinical')
# ################ evaluate reasonrank-7B using ReasonIR retrieval #################
# window_size=20
# model_name="/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
# # model_name=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260307_ZH/Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927/model/checkpoint-106
# # output=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260307_ZH/Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927/eval/eval3.txt
# output=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260307_ZH/Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927/eval/eval_Qwen2.5-7B-Instruct_基模评估结果.txt
# DATASETS=('economics' 'earth_science' 'robotics' 'biology' 'psychology' 'stackoverflow' 'sustainable_living' 'leetcode' 'pony' 'aops' 'theoremqa_questions' 'theoremqa_theorems')
# # log_file=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260307_ZH/Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927/log/log3.log
# log_file=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260307_ZH/Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927/log/log_Qwen2.5-7B-Instruct_基模评估日志.log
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
#     --prompt_mode rank_GPT_reasoning \
#     --context_size 32768 \
#     --vllm_batched True \
#     --batch_size 512 \
#     --output "${output}" \
#     --num_gpus 4 \
#     --notes "" \
#     2>&1 | tee ${log_file}