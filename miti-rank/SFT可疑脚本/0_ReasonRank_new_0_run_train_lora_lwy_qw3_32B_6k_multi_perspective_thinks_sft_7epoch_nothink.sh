#!/bin/bash
set -e

# export CUDA_HOME=/usr/local/cuda-12.2
# export PATH=/usr/local/cuda-12.2/bin:$PATH
# export LD_LIBRARY_PATH=/usr/local/cuda-12.2/lib64:$LD_LIBRARY_PATH

# export NCCL_P2P_DISABLE=1
# export NCCL_IB_DISABLE=1
# export NCCL_DEBUG=INFO

export DISABLE_VERSION_CHECK=1
# 定义 LLaMA-Factory 的根目录
LLAMA_FACTORY_BASE_DIR="/opt/nas/p/liwenyan/0_ReasonRank_new/ReasonRank/LLaMA-Factory"
# 使用 pushd 切换到 LLaMA-Factory 根目录
# pushd 会将当前目录保存到目录堆栈，并切换到指定目录
# > /dev/null 用于抑制 pushd 和 popd 的输出
echo "Changing directory to: ${LLAMA_FACTORY_BASE_DIR}"
pushd "${LLAMA_FACTORY_BASE_DIR}" > /dev/null || { echo "Failed to change directory to ${LLAMA_FACTORY_BASE_DIR}"; exit 1; }

ROOT_DIR=/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models
RUN_DATE=$(date +"%Y%m%d")
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RUN_TAG=lwy_${RUN_DATE}_new_ZH

MODEL_NAME="Qwen3-32B-lora-6k_multi_perspective_thinks_sft_7epoch_nothink_${TIMESTAMP}"

BASE_DIR=${ROOT_DIR}/${RUN_TAG}/${MODEL_NAME}
LOG_DIR=${BASE_DIR}/log
MODEL_DIR=${BASE_DIR}/model
EVAL_DIR=${BASE_DIR}/eval

mkdir -p ${LOG_DIR} ${MODEL_DIR} ${EVAL_DIR}

# 模型目录
LORA_DIR=${MODEL_DIR}/lora_${TIMESTAMP}
MERGE_DIR=${MODEL_DIR}/merge_${TIMESTAMP}
mkdir -p ${LORA_DIR} ${MERGE_DIR}

# 日志
LORA_LOG=${LOG_DIR}/train_lora_${TIMESTAMP}.log
MERGE_LOG=${LOG_DIR}/merge_lora_${TIMESTAMP}.log

# 基础模型
MODEL_PATH=/opt/nas/s/cloud-llm/mgr/Rearank-Exp/model/Qwen3-32B
DEEPSPEED=examples/deepspeed/ds_z3_config.json
# /opt/nas/p/liwenyan/0_ReasonRank/data/260413/output_data/reasonrank_sft_multi_perspective_thinks_260413.json
# /opt/nas/p/liwenyan/0_ReasonRank/data/260413/output_data/reasonrank_tfrank_sft_multi_perspective_thinks_260413.json
DATASET="reasonrank_sft_multi_perspective_thinks_260413"

# 训练参数
BATCH_SIZE=1
GRAD_ACC=8
LR=1e-4
EPOCHS=7
SAVE_STEPS=10000
SAVE_STRATEGY="epoch"
template=qwen3_nothink
export flash_attn=fa2

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
echo "GPU: ${CUDA_VISIBLE_DEVICES}"
echo "Run dir: ${BASE_DIR}"
echo "LoRA dir: ${LORA_DIR}"
echo "Merge dir: ${MERGE_DIR}"

################################
# LoRA Training
################################

llamafactory-cli train examples/train_lora/qwen_lora_sft_lwy.yaml \
  run_name=${MODEL_NAME} \
  output_dir=${LORA_DIR} \
  model_name_or_path=${MODEL_PATH} \
  deepspeed=${DEEPSPEED} \
  dataset=${DATASET} \
  per_device_train_batch_size=${BATCH_SIZE} \
  gradient_accumulation_steps=${GRAD_ACC} \
  learning_rate=${LR} \
  num_train_epochs=${EPOCHS} \
  save_steps=${SAVE_STEPS} \
  save_strategy=${SAVE_STRATEGY} \
  template=${template} \
  flash_attn=${flash_attn} \
  2>&1 | tee -a ${LORA_LOG}

################################
# Merge LoRA
################################

llamafactory-cli export examples/merge_lora/qwen_lora_sft_lwy.yaml \
  model_name_or_path=${MODEL_PATH} \
  adapter_name_or_path=${LORA_DIR}/checkpoint-742 \
  export_dir=${MERGE_DIR} \
  template=${template} \
  2>&1 | tee -a ${MERGE_LOG}

# 使用 popd 返回到脚本最初执行的目录
echo "Returning to original directory."
popd > /dev/null

sleep 5s