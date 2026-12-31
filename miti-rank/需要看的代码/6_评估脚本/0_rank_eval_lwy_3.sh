export VLLM_WORKER_MULTIPROC_METHOD=spawn
workspace_dir=$(grep "WORKSPACE_DIR" config.py | cut -d "'" -f 2)


#########改这里#########
ROOT_DIR=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260309_ZH/Qwen3-8B-base-reasonrank_sft_train_混淆20负例_260309_V1_step8_20260309_185813
MODEL_POST_NAME=/model/checkpoint-5787
EVAL_NAME=auto_eval
########参数设置########
window_size=20
DATASETS="/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260302/测试_0211日emb_混淆10个rerank_单正例_sys_listwise_20260302_095213_rerank测试数据.xlsx"
# DATASETS="/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260305/测试_分离后常规测试集_混淆15_20260305_133457_rerank测试数据.xlsx"
prompt_info_path=/opt/nas/p/liwenyan/0_ReasonRank/RensonRank/listwise_prompt_r1_lwy.toml
batch_size=128
tool_api_path=/opt/nas/p/liwenyan_Qwen3-Embedding/data/260210/embedding_retrieval_api_v7.xlsx
hit_not_found_value=0
prompt_mode=rank_GPT_LWY
########################


OUTPUT_DIR=${ROOT_DIR}/eval
LOG_DIR=${ROOT_DIR}/log
mkdir -p ${OUTPUT_DIR}
mkdir -p ${LOG_DIR}
TIME_STR=$(date +"%Y%m%d_%H%M%S")
model_name=${ROOT_DIR}${MODEL_POST_NAME}
output=${OUTPUT_DIR}/${EVAL_NAME}_${TIME_STR}.xlsx
log_file=${LOG_DIR}/${EVAL_NAME}_${TIME_STR}.log


# export MASTER_PORT=29601
# export CUDA_VISIBLE_DEVICES=4,5,6,7
export CUDA_VISIBLE_DEVICES=0,1,2,3
python 0_rank_eval_lwy.py \
    --model_path ${model_name} \
    --window_size ${window_size} \
    --step_size ${window_size} \
    --reasoning_maxlen 3072 \
    --datasets ${DATASETS} \
    --shuffle_candidates False \
    --prompt_mode ${prompt_mode} \
    --context_size 32768 \
    --vllm_batched True \
    --batch_size ${batch_size} \
    --output ${output} \
    --num_gpus 4 \
    --prompt_info_path ${prompt_info_path} \
    --notes "" \
    --tool_api_path ${tool_api_path} \
    --hit_not_found_value ${hit_not_found_value} \
    2>&1 | tee ${log_file}