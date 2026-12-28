#!/bin/bash
set -eo pipefail
# 定义 liwenyan_Qwen3-Embedding 的根目录
LWY_QWEN3_EMB_BASE_DIR="/opt/nas/p/liwenyan_Qwen3-Embedding/z_eval_auto"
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
KB_EXCEL_PATH="/opt/nas/p/liwenyan_Qwen3-Embedding/data/260623_RRF/Skills_api_0623_split_tool_en_name.xlsx"
# end_side_tools|cloud_side_tools|full__tools
KB_SHEET_NAME="full__tools"
# KB_COLUMNS="tool_en_name,tool_description,parameters"
KB_COLUMNS="tool_en_name,tool_description"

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
PORT=29505
########################################
# ===== 模型配置 =====
########################################
# GPU_ID | MODEL_PATH | VECTOR_LEN | COLL_NAME | IS_REBUILD_DB | MODEL_NAME
MODEL_CONFIGS=(
"6|/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_model/lwy_20260623_ZH_AgentVLM324tools_Skills40tools/Qwen3-Embedding-4B-AgentVLM324tools_Skills40tools_215637/v0-20260623-215707/checkpoint-1452|2560|tool_docs_260112|True|Qwen3-Embedding-4B-AgentVLM324tools_Skills40tools_215637"
"7|/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_model/lwy_20260623_ZH_AgentVLM324tools_Skills40tools/Qwen3-Embedding-0p6B-AgentVLM324tools_Skills40tools_215643/v0-20260623-215732/checkpoint-1452|1024|tool_docs_260112_0p6b|True|Qwen3-Embedding-0p6B-AgentVLM324tools_Skills40tools_215643"
)
########################################
# 记录 PID 和结果文件
########################################
PIDS=()
EMB_RESULT_FILES=()
########################################
# ========== Stage 1: Embedding 检索 ==========
########################################
for cfg in "${MODEL_CONFIGS[@]}"
do
IFS="|" read -r GPU_ID EMB_MODEL_PATH VECTOR_LEN COLL_NAME IS_REBUILD_DB MODEL_NAME <<< "$cfg"
EMB_OUTPUT_PREFIX="${MODEL_NAME}_emb测试结果"
MODEL_LOG=${LOG_DIR}/${MODEL_NAME}_emb_eval_${TIME_STR}.log
# 记录结果路径
RESULT_FILE="${OUTPUT_DIR}/${EMB_OUTPUT_PREFIX}.xlsx"
EMB_RESULT_FILES+=("${RESULT_FILE}")
echo
echo "========================================"
echo "[STAGE 1] Embedding Retrieval"
echo "Model: ${EMB_MODEL_PATH}"
echo "GPU: ${GPU_ID}"
echo "Vector Len: ${VECTOR_LEN}"
echo "Collection: ${COLL_NAME}"
echo "Rebuild DB: ${IS_REBUILD_DB}"
echo "Log: ${MODEL_LOG}"
echo "========================================"
python tools_search_v1_lwy_3.py \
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
  wait $pid
done
echo
echo "========================================"
echo "[ALL MODELS EVAL DONE]"
echo "Finish Time: $(date)"
echo "========================================"

########################################
# 输出所有 embedding 结果路径
########################################
echo "Embedding result files:"
for f in "${EMB_RESULT_FILES[@]}"; do
  echo "$f"
done
########################################
# ========== Stage 2: RRF Fusion ==========
########################################
echo
echo "========================================"
echo "[STAGE 2] RRF Fusion"
echo "========================================"
# 拼接 embedding 结果路径
INPUT_EXCELS=$(IFS=,; echo "${EMB_RESULT_FILES[*]}")
RRF_OUTPUT_PATH="${OUTPUT_DIR}/${OUTPUT_PREFIX}_RRF结果.xlsx"
echo "Input excels:"
echo "${INPUT_EXCELS}"
echo "Output:"
echo "${RRF_OUTPUT_PATH}"

python rrf_fusion.py \
  --input_excels "${INPUT_EXCELS}" \
  --output_path "${RRF_OUTPUT_PATH}" \
  --top_k "${TOP_K}" \
  --hit_not_found "${HIT_NOT_FOUND}"

echo
echo "========================================"
echo "[RRF DONE]"
echo "Output: ${RRF_OUTPUT_PATH}"
echo "Finish Time: $(date)"
echo "========================================"

echo
echo "========================================"
echo "[STAGE 3] Build Rerank Test Data"
echo "========================================"
RERANK_OUTPUT_PATH="${OUTPUT_DIR}/${OUTPUT_PREFIX}_rerank测试数据.xlsx"
optional_cols="rrf_emb_score"
topk_tools_col="rrf_tool"
hit_col="rrf_命中位置"
topk_tools_scores_col="rrf_score"

python get_rerank_test_data.py \
  --emb_test_output_path "${RRF_OUTPUT_PATH}" \
  --tool_api_path "${KB_EXCEL_PATH}" \
  --tool_api_sheet_name "${KB_SHEET_NAME}" \
  --output_path "${RERANK_OUTPUT_PATH}" \
  --optional_cols "${optional_cols}" \
  --topk_tools_col "${topk_tools_col}" \
  --hit_col "${hit_col}" \
  --topk_tools_scores_col "${topk_tools_scores_col}"

echo "[STAGE 3] DONE"


echo
echo "========================================"
echo "[STAGE 4] Reranker DDP Evaluation"
echo "========================================"
# GPU 配置（全局）
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
echo "[INFO] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
# ===== Reranker 模型 =====
RERANK_MODEL_PATH="/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_model/lwy_20260623_ZH_AgentVLM324tools_Skills40tools/Qwen3-Reranker-4B-AgentVLM324tools_Skills40tools_221126/v0-20260623-221220/checkpoint-2907"
# ===== Rerank 参数 =====
RERANK_BATCH_SIZE=16
RERANK_MAX_LENGTH=2048
RERANK_INSTRUCTION="Given the user request and the tool’s functional description, determine whether the tool can accomplish the user’s request."
RERANK_INPUT_EXCEL="${RERANK_OUTPUT_PATH}"
RERANK_OUTPUT_EXCEL="${OUTPUT_DIR}/${OUTPUT_PREFIX}_rerank测试结果.xlsx"
torchrun --nproc_per_node=8 --master_port ${PORT} tools_rerank_v1_lwy.py \
  --model_path "${RERANK_MODEL_PATH}" \
  --input_excel "${RERANK_INPUT_EXCEL}" \
  --output_excel "${RERANK_OUTPUT_EXCEL}" \
  --batch_size "${RERANK_BATCH_SIZE}" \
  --max_length "${RERANK_MAX_LENGTH}" \
  --instruction "${RERANK_INSTRUCTION}" \
  --top_k "${TOP_K}" \
  --hit_not_found_value "${HIT_NOT_FOUND}"
echo "[STAGE 4] DONE"


echo
echo "========================================"
echo "[STAGE 5] Fusion Embedding + Rerank"
echo "========================================"
FUSION_INPUT_EXCEL="${RERANK_OUTPUT_EXCEL}"
FUSION_OUTPUT_EXCEL="${OUTPUT_DIR}/${OUTPUT_PREFIX}_fusion测试结果.xlsx"
FUSION_WEIGHT_RERANK=0.6
FUSION_WEIGHT_EMBED=0.4
python fusion_emb_rerank.py \
  --input_excel "${FUSION_INPUT_EXCEL}" \
  --output_excel "${FUSION_OUTPUT_EXCEL}" \
  --top_k "${TOP_K}" \
  --hit_not_found_value "${HIT_NOT_FOUND}" \
  --fusion_weight_rerank "${FUSION_WEIGHT_RERANK}" \
  --fusion_weight_embed "${FUSION_WEIGHT_EMBED}"
echo "[STAGE 5] DONE"


########################################
# 返回原目录
########################################
echo "Returning to original directory."
popd > /dev/null
