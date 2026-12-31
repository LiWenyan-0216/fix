#!/bin/bash
export CUDA_VISIBLE_DEVICES=4,5,6,7
export VLLM_WORKER_MULTIPROC_METHOD=spawn
workspace_dir=$(grep "WORKSPACE_DIR" config.py | cut -d "'" -f 2)

DATASETS=('r2med_Biology' 'r2med_Bioinformatics' 'r2med_Medical-Sciences' 'r2med_MedXpertQA-Exam' 'r2med_MedQA-Diag' 'r2med_PMC-Treatment' 'r2med_PMC-Clinical' 'r2med_IIYi-Clinical')

MODELS=(
/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260316_ZH/Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927_RL/model/checkpoint-420
/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260307_ZH/Qwen2.5-7B-Instruct-reasonrank_sft-data-lwy_20260307_180927/model/checkpoint-106
/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
)

window_size=20
prompt_mode=rank_GPT_reasoning

for model_name in "${MODELS[@]}"
do

# 自动获取模型目录名
model_tag=$(basename $(dirname $(dirname ${model_name})))

BASE_DIR=/opt/nas/p/liwenyan/0_ReasonRank/output_data/260317/${model_tag}
EVAL_DIR=${BASE_DIR}/eval/r2med
LOG_DIR=${BASE_DIR}/log
mkdir -p ${EVAL_DIR} ${LOG_DIR}

log_file=${LOG_DIR}/log_r2med.log

echo "########################################" | tee -a ${log_file}
echo "Running model: ${model_name}" | tee -a ${log_file}
echo "########################################" | tee -a ${log_file}

for dataset in "${DATASETS[@]}"
do

echo "=======================================" | tee -a ${log_file}
echo "Running dataset: ${dataset}" | tee -a ${log_file}
echo "=======================================" | tee -a ${log_file}

output=${EVAL_DIR}/${dataset}.txt

    # --retrieval_method reasonir \
    # --use_gpt4cot_retrieval True \

python run_rank_llm.py \
    --model_path ${model_name} \
    --retrieval_results_name e5-mistral-7b-instruct_top100.txt \
    --window_size ${window_size} \
    --step_size 10 \
    --retrieval_num 100 \
    --num_passes 1 \
    --reasoning_maxlen 3072 \
    --datasets ${dataset} \
    --shuffle_candidates False \
    --prompt_mode ${prompt_mode} \
    --context_size 32768 \
    --vllm_batched True \
    --batch_size 256 \
    --output "${output}" \
    --num_gpus 4 \
    --notes "" \
    2>&1 | tee -a ${log_file}

done
done

echo "All models and datasets finished."
