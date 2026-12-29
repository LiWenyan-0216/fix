#!/bin/bash
set -eo pipefail

########################################
# 防止 Ctrl+C 产生孤儿进程
########################################
cleanup() {
  echo
  echo "[CLEANUP] Killing child processes..."
  for pid in "${PIDS[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
}
trap cleanup INT TERM EXIT

########################################
# 工作目录
########################################
# 定义 liwenyan_Qwen3-Embedding 的根目录
LWY_QWEN3_EMB_BASE_DIR="/opt/nas/p/liwenyan_Qwen3-Embedding/z_rrf_eval"
# 使用 pushd 切换到 liwenyan_Qwen3-Embedding 根目录
# pushd 会将当前目录保存到目录堆栈，并切换到指定目录
# > /dev/null 用于抑制 pushd 和 popd 的输出
echo "Changing directory to: ${LWY_QWEN3_EMB_BASE_DIR}"
pushd "${LWY_QWEN3_EMB_BASE_DIR}" > /dev/null || { echo "Failed to change directory to ${LWY_QWEN3_EMB_BASE_DIR}"; exit 1; }

# sudo apt install -y openjdk-17-jdk
########################################
# 日志目录（全流程共用）
########################################
TIME_STR=$(date +"%Y%m%d_%H%M%S")
OUTPUT_PREFIX="rrf_eval_${TIME_STR}"
LOG_ROOT=/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/logs
RUN_TAG=lwy_$(date +"%Y%m%d")_ZH_rrf_eval
LOG_DIR=${LOG_ROOT}/${RUN_TAG}/${OUTPUT_PREFIX}
mkdir -p ${LOG_DIR}
LOG_FILE=${LOG_DIR}/${OUTPUT_PREFIX}.log
# stdout + stderr 写入总日志
exec > >(stdbuf -oL -eL tee -a "${LOG_FILE}") 2>&1
export PYTHONUNBUFFERED=1
echo "========================================"
echo "[START] Auto Eval Pipeline"
echo "Time: $(date)"
echo "Log: ${LOG_FILE}"
echo "========================================"

########################################
# 输出目录
########################################
OUTPUT_DIR=/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_data/${RUN_TAG}/${OUTPUT_PREFIX}
mkdir -p ${OUTPUT_DIR}

########################################
# ===== DB =====
########################################
DB_NAME="tool_knowledge_260112"

########################################
# ===== KB =====
########################################
BASE_KB_EXCEL_PATH="/opt/nas/p/liwenyan_Qwen3-Embedding/data/260623_RRF/Skills_api_0623_split_tool_en_name.xlsx"
FULL_SHEET_NAME="324_full__tools"
# KB_SHEET_NAME="end_side_tools|cloud_side_tools|full__tools"
# KB_COLUMNS="tool_en_name,tool_description,parameters|tool_en_name,tool_description"

########################################
# ===== Query Batch =====
########################################
BATCH_EXCEL_PATHS="/opt/nas/p/liwenyan_Qwen3-Embedding/data/260623_RRF/Skills_cloud_side_test_260624.xlsx,\
/opt/nas/p/liwenyan_Qwen3-Embedding/data/260623_RRF/Skills_end_side_test_260624.xlsx,\
/opt/nas/p/liwenyan_Qwen3-Embedding/data/260623_RRF/Skills_full_test_260624.xlsx"
BATCH_SHEET_NAME="Sheet1"
QUERY_COLUMN="user"
TOP_K=20
GT_TOOLS_COLUMN="tools"
HIT_POSITION_COLUMN="命中位置"
HIT_NOT_FOUND=0
PORT=29504
########################################
# ===== 模型配置 =====
########################################
# GPU_ID | MODEL_PATH | VECTOR_LEN | COLL_NAME | IS_REBUILD_DB | MODEL_NAME | KB_EXCEL_PATH | KB_SHEET_NAME | KB_COLUMNS | IS_CLOUD
# /opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_model/lwy_20260626_ZH_Skills40tools/Qwen3-Reranker-4B-Skills40tools_154331/v0-20260626-154405/checkpoint-195
# /opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_model/lwy_20260626_ZH_Skills40tools/Qwen3-Embedding-4B-Skills40tools_153825/v0-20260626-153905/checkpoint-96
# /opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_model/lwy_20260626_ZH_Skills40tools/Qwen3-Embedding-0p6B-Skills40tools_153458/v0-20260626-153543/checkpoint-96
MODEL_CONFIGS=(
"4|/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_model/lwy_20260626_ZH_Skills40tools/Qwen3-Embedding-4B-Skills40tools_153825/v0-20260626-153905/checkpoint-96|2560|tool_docs_260629_1|True|Qwen3-Embedding-4B-Skills40tools_153825-96|${BASE_KB_EXCEL_PATH}|324_cloud_side_tools|tool_en_name,tool_description|True"
"5|/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_model/lwy_20260626_ZH_Skills40tools/Qwen3-Embedding-0p6B-Skills40tools_153458/v0-20260626-153543/checkpoint-96|1024|tool_docs_260629_2|True|Qwen3-Embedding-0p6B-Skills40tools_153458-96|${BASE_KB_EXCEL_PATH}|324_full__tools|tool_en_name,tool_description|False"
)
########################################
# 记录 PID 和结果文件
########################################
PIDS=()
EDGE_EMB_RESULT_FILES=()
CLOUD_EMB_RESULT_FILES=()
########################################
# ========== Stage 1: Embedding 检索 ==========
########################################
for cfg in "${MODEL_CONFIGS[@]}"
do
IFS="|" read -r GPU_ID EMB_MODEL_PATH VECTOR_LEN COLL_NAME IS_REBUILD_DB MODEL_NAME KB_EXCEL_PATH KB_SHEET_NAME KB_COLUMNS IS_CLOUD <<< "$cfg"
EMB_OUTPUT_PREFIX="${MODEL_NAME}_emb测试结果_${TIME_STR}"
MODEL_LOG=${LOG_DIR}/${MODEL_NAME}_emb测试结果_${TIME_STR}.log
# 记录结果路径
RESULT_FILE="${OUTPUT_DIR}/${EMB_OUTPUT_PREFIX}.xlsx"
if [[ "${IS_CLOUD}" == "True" ]]; then
    CLOUD_EMB_RESULT_FILES+=("${RESULT_FILE}")
else
    EDGE_EMB_RESULT_FILES+=("${RESULT_FILE}")
fi
echo
echo "========================================"
echo "[STAGE 1] Embedding Retrieval (${MODEL_NAME} | GPU ${GPU_ID})"
echo "Model: ${EMB_MODEL_PATH}"
echo "GPU: ${GPU_ID}"
echo "Vector Len: ${VECTOR_LEN}"
echo "Collection: ${COLL_NAME}"
echo "Rebuild DB: ${IS_REBUILD_DB}"
echo "Log: ${MODEL_LOG}"
echo "Cloud Model: ${IS_CLOUD}"
echo "========================================"
python tools_search_v2.py \
  --is_rebuild_db "${IS_REBUILD_DB}" \
  --model_path "${EMB_MODEL_PATH}" \
  --db_name "${DB_NAME}" \
  --coll_name "${COLL_NAME}" \
  --kb_excel_path "${KB_EXCEL_PATH}" \
  --kb_sheet_name "${KB_SHEET_NAME}" \
  --kb_columns "${KB_COLUMNS}" \
  --batch_excel_paths "${BATCH_EXCEL_PATHS}" \
  --batch_sheet_name "${BATCH_SHEET_NAME}" \
  --query_column "${QUERY_COLUMN}" \
  --top_k "${TOP_K}" \
  --gt_tools_column "${GT_TOOLS_COLUMN}" \
  --hit_position_column "${HIT_POSITION_COLUMN}" \
  --hit_not_found "${HIT_NOT_FOUND}" \
  --output_dir "${OUTPUT_DIR}" \
  --output_prefix "${EMB_OUTPUT_PREFIX}" \
  --gpu_id "${GPU_ID}" \
  --vector_len "${VECTOR_LEN}" \
  > "${MODEL_LOG}" 2>&1 &

# 记录 PID
PIDS+=($!)
echo "[STARTED] ${MODEL_NAME} on GPU ${GPU_ID}"
done

########################################
# 等待全部任务结束（只等 python 任务）
########################################
for pid in "${PIDS[@]}"; do
  wait $pid || {
    echo "[ERROR] Embedding failed"
    cleanup
    exit 1
  }
done
echo
echo "========================================"
echo "[ALL MODELS EVAL DONE]"
echo "Finish Time: $(date)"
echo "========================================"

########################################
# 输出所有 embedding 结果路径
########################################
echo
echo "[STAGE1 SUMMARY]"
echo "Edge models: ${#EDGE_EMB_RESULT_FILES[@]}"
echo "Cloud models: ${#CLOUD_EMB_RESULT_FILES[@]}"
echo
echo "Edge Embedding result files:"
for f in "${EDGE_EMB_RESULT_FILES[@]}"; do
  echo "$f"
done

echo
echo "Cloud Embedding result files:"
for f in "${CLOUD_EMB_RESULT_FILES[@]}"; do
  echo "$f"
done

echo
echo "========================================"
echo "[STAGE 2] Build Cloud Rerank Test Data"
echo "========================================"
CLOUD_RERANK_DATA_RESULT_FILES=()
for CLOUD_EMB_RESULT_FILE in "${CLOUD_EMB_RESULT_FILES[@]}"; do
  CLOUD_BASE_NAME=$(basename "${CLOUD_EMB_RESULT_FILE}" .xlsx)
  CLOUD_RERANK_DATA_OUTPUT_PATH="${OUTPUT_DIR}/${CLOUD_BASE_NAME}_rerank测试数据.xlsx"
  python get_rerank_test_data_v2.py \
    --emb_test_output_path "${CLOUD_EMB_RESULT_FILE}" \
    --tool_api_path "${BASE_KB_EXCEL_PATH}" \
    --tool_api_sheet_name "${FULL_SHEET_NAME}" \
    --output_path "${CLOUD_RERANK_DATA_OUTPUT_PATH}"
  CLOUD_RERANK_DATA_RESULT_FILES+=("${CLOUD_RERANK_DATA_OUTPUT_PATH}")
done

# GPU 配置（全局）
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
echo "[INFO] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
RERANK_INSTRUCTION="Given the user request and the tool’s functional description, determine whether the tool can accomplish the user’s request."
# ===== Reranker 模型 =====
RERANK_MODEL_PATH="/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_model/lwy_20260626_ZH_Skills40tools/Qwen3-Reranker-4B-Skills40tools_154331/v0-20260626-154405/checkpoint-195"
# ===== Rerank 参数 =====
RERANK_BATCH_SIZE=64
RERANK_MAX_LENGTH=2048
CLOUD_RERANK_RESULT_FILES=()
for CLOUD_RERANK_DATA_RESULT_FILE in "${CLOUD_RERANK_DATA_RESULT_FILES[@]}"; do
  CLOUD_BASE_NAME=$(basename "${CLOUD_RERANK_DATA_RESULT_FILE}" .xlsx)
  CLOUD_RERANK_OUTPUT_PATH="${OUTPUT_DIR}/${CLOUD_BASE_NAME}_rerank测试结果.xlsx"
  torchrun --nproc_per_node=8 --master_port ${PORT} tools_rerank_v2.py \
    --model_path "${RERANK_MODEL_PATH}" \
    --input_excel "${CLOUD_RERANK_DATA_RESULT_FILE}" \
    --output_excel "${CLOUD_RERANK_OUTPUT_PATH}" \
    --batch_size "${RERANK_BATCH_SIZE}" \
    --max_length "${RERANK_MAX_LENGTH}" \
    --instruction "${RERANK_INSTRUCTION}" \
    --top_k "${TOP_K}" \
    --hit_not_found_value "${HIT_NOT_FOUND}"
  CLOUD_RERANK_RESULT_FILES+=("${CLOUD_RERANK_OUTPUT_PATH}")
done
echo "[STAGE 2] DONE"



echo
echo "========================================"
echo "[STAGE 3] RRF Fusion"
echo "========================================"
# 拼接 端侧emb 和 云侧rerank 结果路径
INPUT_EXCELS=$(IFS=,; echo "${EDGE_EMB_RESULT_FILES[*]},${CLOUD_RERANK_RESULT_FILES[*]}")
RRF_OUTPUT_PATH="${OUTPUT_DIR}/${OUTPUT_PREFIX}_RRF结果.xlsx"
echo "Input excels:"
echo "${INPUT_EXCELS}"
echo "Output:"
echo "${RRF_OUTPUT_PATH}"

python rrf_fusion_v2.py \
  --input_excels "${INPUT_EXCELS}" \
  --output_path "${RRF_OUTPUT_PATH}" \
  --top_k "${TOP_K}" \
  --hit_not_found "${HIT_NOT_FOUND}"

echo
echo "========================================"
echo "[STAGE 3] RRF DONE"
echo "Output: ${RRF_OUTPUT_PATH}"
echo "Finish Time: $(date)"
echo "========================================"