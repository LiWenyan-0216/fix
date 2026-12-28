# 定义 liwenyan_Qwen3-Embedding 的根目录
LWY_QWEN3_EMB_BASE_DIR="/opt/nas/p/liwenyan_Qwen3-Embedding"
# 使用 pushd 切换到 liwenyan_Qwen3-Embedding 根目录
# pushd 会将当前目录保存到目录堆栈，并切换到指定目录
# > /dev/null 用于抑制 pushd 和 popd 的输出
echo "Changing directory to: ${LWY_QWEN3_EMB_BASE_DIR}"
pushd "${LWY_QWEN3_EMB_BASE_DIR}" > /dev/null || { echo "Failed to change directory to ${LWY_QWEN3_EMB_BASE_DIR}"; exit 1; }

LOG_ROOT=/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/logs
RUN_TAG=lwy_$(date +"%Y%m%d")_ZH_AgentVLM344tools_Skills60tools_V10
LOG_DIR=${LOG_ROOT}/${RUN_TAG}

MODEL_NAME=Qwen3-Embedding-4B-AgentVLM344tools_Skills60tools_V10
LOG_FILE=${LOG_DIR}/${MODEL_NAME}_$(date +"%Y%m%d_%H%M%S").log
OUTPUT_DIR=/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_model/${RUN_TAG}/${MODEL_NAME}_$(date +"%H%M%S")
DATA_SET=/opt/nas/p/liwenyan_Qwen3-Embedding/data/260728/emb_AgentVLM344工具_Skills60工具_训练集_260727_V10.jsonl
mkdir -p ${LOG_DIR}
mkdir -p ${OUTPUT_DIR}


# SAVE_STEPS=484
#     --save_steps ${SAVE_STEPS} \
EPOCHS=3
per_device_train_batch_size=4
max_length=2048
gradient_accumulation_steps=4
model_path=/opt/nas/p/liwenyan_Qwen3-Embedding/models/Qwen3-Embedding-4B

export MASTER_PORT=29603
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nproc_per_node=8
NPROC_PER_NODE=$nproc_per_node \
swift sft \
    --model ${model_path} \
    --task_type embedding \
    --model_type qwen3_emb \
    --train_type full \
    --dataset ${DATA_SET} \
    --split_dataset_ratio 0.05 \
    --eval_strategy steps \
    --output_dir ${OUTPUT_DIR} \
    --eval_steps 20 \
    --num_train_epochs ${EPOCHS} \
    --save_strategy epoch \
    --per_device_train_batch_size ${per_device_train_batch_size} \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps ${gradient_accumulation_steps} \
    --learning_rate 6e-6 \
    --loss_type infonce \
    --label_names labels \
    --dataloader_drop_last true \
    --deepspeed zero2 \
    --max_length  ${max_length} \
    2>&1 | tee ${LOG_FILE}


# 使用 popd 返回到脚本最初执行的目录
echo "Returning to original directory."
popd > /dev/null
