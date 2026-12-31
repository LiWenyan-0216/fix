#!/bin/bash
set -e

ROOT_DIR=/opt/nas/s/cloud-llm/lwy/reasonrank/trained_models
RUN_DATE=$(date +"%Y%m%d")
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RUN_TAG=lwy_${RUN_DATE}_ZH

MODEL_NAME="Qwen2.5-32B-Instruct-6k_multi_perspective_thinks_7epoch_${TIMESTAMP}"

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
MODEL_PATH=/opt/nas/p/liwenyan/model/Qwen2.5-32B-Instruct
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
template=qwen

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
