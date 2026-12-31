export CUDA_HOME=/usr/local/cuda-12.2
export PATH=/usr/local/cuda-12.2/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.2/lib64:$LD_LIBRARY_PATH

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

export MODEL_NAME="Qwen2.5-14B-Instruct-6k_multi_perspective_thinks_sft_5epoch_${TIMESTAMP}"
BASE_DIR="${ROOT_DIR}/${RUN_TAG}/${MODEL_NAME}"
LOG_DIR="${BASE_DIR}/log"
export OUTPUT_DIR="${BASE_DIR}/model"
mkdir -p "${LOG_DIR}"
mkdir -p "${OUTPUT_DIR}"
export LOG_FILE="${LOG_DIR}/${MODEL_NAME}.log"

export MODEL_PATH="/opt/nas/s/cloud-llm/lwy/models/Qwen2.5-14B-Instruct"
export DEEPSPEED="examples/deepspeed/ds_z3_offload_config.json"
# export DEEPSPEED="examples/deepspeed/ds_z3_config.json"
# /opt/nas/p/liwenyan/0_ReasonRank/data/260413/output_data/reasonrank_sft_multi_perspective_thinks_260413.json
# /opt/nas/p/liwenyan/0_ReasonRank/data/260413/output_data/reasonrank_tfrank_sft_multi_perspective_thinks_260413.json
export DATASET="reasonrank_sft_multi_perspective_thinks_260413"
export per_device_train_batch_size=1
export gradient_accumulation_steps=8
export learning_rate=5e-6
export num_train_epochs=5
export save_steps=10000
export save_strategy="epoch"
export template="qwen"
export flash_attn=fa2

export CUDA_VISIBLE_DEVICES=0,1,2,3
# ---------- for OOM ----------------
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_LAUNCH_BLOCKING=0
export TORCH_NCCL_BLOCKING_WAIT=0

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "LOG_FILE=${LOG_FILE}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"

#     save_steps=$save_steps \
FORCE_TORCHRUN=1 llamafactory-cli train examples/train_full/0_qwen_full_sft_lwy.yaml \
    run_name=$MODEL_NAME \
    output_dir=$OUTPUT_DIR \
    model_name_or_path=$MODEL_PATH \
    deepspeed=$DEEPSPEED \
    dataset=$DATASET \
    per_device_train_batch_size=$per_device_train_batch_size \
    gradient_accumulation_steps=$gradient_accumulation_steps \
    learning_rate=$learning_rate \
    num_train_epochs=$num_train_epochs \
    save_strategy=$save_strategy \
    template=$template \
    flash_attn=${flash_attn} \
    2>&1 | tee -a "${LOG_FILE}"

#     gradient_checkpointing=True \

# 使用 popd 返回到脚本最初执行的目录
echo "Returning to original directory."
popd > /dev/null