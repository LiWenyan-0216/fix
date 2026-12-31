#!/bin/bash
set -e
export DISABLE_VERSION_CHECK=1
################################
# Basic settings
################################
ROOT_DIR=/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models
RUN_DATE=$(date +"%Y%m%d")
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RUN_TAG=lwy_merged_${RUN_DATE}_ZH

MODEL_NAME="Qwen3-32B-lora-6k_multi_perspective_thinks_sft_7epoch_nothink_20260515_215824_merged_${TIMESTAMP}"

BASE_DIR=${ROOT_DIR}/${RUN_TAG}/${MODEL_NAME}
LOG_DIR=${BASE_DIR}/log
MODEL_DIR=${BASE_DIR}/model
EVAL_DIR=${BASE_DIR}/eval

mkdir -p ${LOG_DIR} ${MODEL_DIR} ${EVAL_DIR}

################################
# LoRA & model paths
################################
LORA_DIR=/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260515_new_ZH/Qwen3-32B-lora-6k_multi_perspective_thinks_sft_7epoch_nothink_20260515_215824/model/lora_20260515_215824
MODEL_PATH=/opt/nas/s/cloud-llm/mgr/Rearank-Exp/model/Qwen3-32B

MERGE_DIR=${MODEL_DIR}/merge_${TIMESTAMP}
template=qwen3_nothink

mkdir -p ${MERGE_DIR}

################################
# Log
################################

MERGE_LOG=${LOG_DIR}/merge_lora_${TIMESTAMP}.log

################################
# GPU (merge 用单卡更稳)
################################

export CUDA_VISIBLE_DEVICES=7
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "GPU: ${CUDA_VISIBLE_DEVICES}"
echo "Run dir: ${BASE_DIR}"
echo "LoRA dir: ${LORA_DIR}"
echo "Merge root dir: ${MERGE_DIR}"

################################
# Merge all LoRA checkpoints
################################

for CKPT_PATH in ${LORA_DIR}/checkpoint-*; do
    CKPT_NAME=$(basename "${CKPT_PATH}")        # checkpoint-742
    CKPT_ID=${CKPT_NAME#checkpoint-}            # 742
    EXPORT_DIR=${MERGE_DIR}/${MODEL_NAME}_ckpt${CKPT_ID}
    mkdir -p "${EXPORT_DIR}"
    echo "=======================================" | tee -a ${MERGE_LOG}
    echo "Merging ${CKPT_NAME}" | tee -a ${MERGE_LOG}
    echo "Output dir: ${EXPORT_DIR}" | tee -a ${MERGE_LOG}
    echo "=======================================" | tee -a ${MERGE_LOG}
    llamafactory-cli export examples/merge_lora/qwen_lora_sft_lwy.yaml \
        model_name_or_path=${MODEL_PATH} \
        adapter_name_or_path=${CKPT_PATH} \
        export_dir=${EXPORT_DIR} \
        template=${template} \
        2>&1 | tee -a ${MERGE_LOG}
done
echo "✅ All LoRA checkpoints merged successfully."



######################################################################################################################################

#!/bin/bash
set -e
################################
# Basic settings
################################

ROOT_DIR=/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models
RUN_DATE=$(date +"%Y%m%d")
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RUN_TAG=lwy_merged_${RUN_DATE}_ZH

MODEL_NAME="Qwen3-32B-lora-6k_multi_perspective_thinks_sft_7epoch_withthink_20260517_024514_merged_${TIMESTAMP}"

BASE_DIR=${ROOT_DIR}/${RUN_TAG}/${MODEL_NAME}
LOG_DIR=${BASE_DIR}/log
MODEL_DIR=${BASE_DIR}/model
EVAL_DIR=${BASE_DIR}/eval

mkdir -p ${LOG_DIR} ${MODEL_DIR} ${EVAL_DIR}

################################
# LoRA & model paths
################################
LORA_DIR=/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_20260517_new_ZH/Qwen3-32B-lora-6k_multi_perspective_thinks_sft_7epoch_withthink_20260517_024514/model/lora_20260517_024514
MODEL_PATH=/opt/nas/s/cloud-llm/mgr/Rearank-Exp/model/Qwen3-32B

MERGE_DIR=${MODEL_DIR}/merge_${TIMESTAMP}
template=qwen3

mkdir -p ${MERGE_DIR}

################################
# Log
################################

MERGE_LOG=${LOG_DIR}/merge_lora_${TIMESTAMP}.log

################################
# GPU (merge 用单卡更稳)
################################

export CUDA_VISIBLE_DEVICES=7
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "GPU: ${CUDA_VISIBLE_DEVICES}"
echo "Run dir: ${BASE_DIR}"
echo "LoRA dir: ${LORA_DIR}"
echo "Merge root dir: ${MERGE_DIR}"

################################
# Merge all LoRA checkpoints
################################

for CKPT_PATH in ${LORA_DIR}/checkpoint-*; do
    CKPT_NAME=$(basename "${CKPT_PATH}")        # checkpoint-742
    CKPT_ID=${CKPT_NAME#checkpoint-}            # 742
    EXPORT_DIR=${MERGE_DIR}/${MODEL_NAME}_ckpt${CKPT_ID}
    mkdir -p "${EXPORT_DIR}"
    echo "=======================================" | tee -a ${MERGE_LOG}
    echo "Merging ${CKPT_NAME}" | tee -a ${MERGE_LOG}
    echo "Output dir: ${EXPORT_DIR}" | tee -a ${MERGE_LOG}
    echo "=======================================" | tee -a ${MERGE_LOG}
    llamafactory-cli export examples/merge_lora/qwen_lora_sft_lwy.yaml \
        model_name_or_path=${MODEL_PATH} \
        adapter_name_or_path=${CKPT_PATH} \
        export_dir=${EXPORT_DIR} \
        template=${template} \
        2>&1 | tee -a ${MERGE_LOG}
done
echo "✅ All LoRA checkpoints merged successfully."