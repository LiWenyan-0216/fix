# export CUDA_VISIBLE_DEVICES=4,5,6,7
export CUDA_VISIBLE_DEVICES=0,1,2,3
export VLLM_WORKER_MULTIPROC_METHOD=spawn
workspace_dir=$(grep "WORKSPACE_DIR" config.py | cut -d "'" -f 2)

################ evaluate reasonrank-8B (Qwen3-8B based) using ReasonIR retrieval (set prompt_mode as rank_GPT_qwen3) #################
window_size=20
model_name="/opt/nas/p/liwenyan_ToolGEN/0_lwy_models/Qwen3-8B-base"
# model_name=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260309_ZH/Qwen3-8B-base-reasonrank_sft-data-lwy_20260309_190144/model/checkpoint-212
# output=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260309_ZH/Qwen3-8B-base-reasonrank_sft-data-lwy_20260309_190144/eval/eval2.txt
output=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260309_ZH/Qwen3-8B-base-reasonrank_sft-data-lwy_20260309_190144/eval/eval_Qwen3-8B-base_基模评估结果.txt
DATASETS=('economics' 'earth_science' 'robotics' 'biology' 'psychology' 'stackoverflow' 'sustainable_living' 'leetcode' 'pony' 'aops' 'theoremqa_questions' 'theoremqa_theorems')
# log_file=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260309_ZH/Qwen3-8B-base-reasonrank_sft-data-lwy_20260309_190144/log/log2.log
log_file=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260309_ZH/Qwen3-8B-base-reasonrank_sft-data-lwy_20260309_190144/log/log_Qwen3-8B-base_基模评估日志.log
python run_rank_llm.py \
    --model_path ${model_name} \
    --window_size $window_size \
    --step_size 10 \
    --retrieval_num 100 \
    --num_passes 1 \
    --reasoning_maxlen 3072 \
    --retrieval_method reasonir \
    --use_gpt4cot_retrieval True \
    --datasets ${DATASETS[@]} \
    --shuffle_candidates False \
    --prompt_mode rank_GPT_qwen3 \
    --context_size 32768 \
    --vllm_batched True \
    --batch_size 512 \
    --output "${output}" \
    --num_gpus 4 \
    --notes "" \
    2>&1 | tee ${log_file}



