#!/bin/bash
set -e
########################################
# 日志目录（全流程共用）
########################################
LOG_ROOT=/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/logs
RUN_TAG=lwy_$(date +"%Y%m%d")_ZH_eval
LOG_DIR=${LOG_ROOT}/${RUN_TAG}
mkdir -p ${LOG_DIR}
TIME_STR=$(date +"%Y%m%d_%H%M%S")
LOG_FILE=${LOG_DIR}/auto_eval_emb_reranker_v10_${TIME_STR}.log
# stdout + stderr 全部写入日志
exec > >(stdbuf -oL -eL tee -a "${LOG_FILE}") 2>&1
export PYTHONUNBUFFERED=1
echo "========================================"
echo "[START] Auto Eval Pipeline"
echo "Time: $(date)"
echo "Log: ${LOG_FILE}"
echo "========================================"

OUTPUT_DIR=/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_data/${RUN_TAG}
mkdir -p ${OUTPUT_DIR}


OUTPUT_PREFIX="4B_emb_reranker_${TIME_STR}"

########################################
# ========== Stage 1: Embedding 检索 ==========
########################################
# ===== Embedding 模型 =====
EMB_MODEL_PATH=""

# ===== DB =====
# 是否重建知识库
IS_REBUILD_DB="True"
# 只有工具描述
DB_NAME="tool_knowledge_260112"
COLL_NAME="tool_docs_260112"
# ===== KB =====
# 工具定义表
KB_EXCEL_PATH="/opt/nas/p/liwenyan_Qwen3-Embedding/data/260728_badcase/工具定义/67月全量工具_工具定义_V3_260706_新加两工具_tool_en_name.xlsx"
KB_SHEET_NAME="Sheet1"
KB_COLUMNS="tool_en_name,tool_description,parameters"


# ===== Batch Query =====
# 可逗号分割
BATCH_EXCEL_PATHS="/opt/nas/p/liwenyan_Qwen3-Embedding/data/260707_新增两工具/emb_单轮测试集_344工具_260707_V4_新增operateGimbal和76工具测试数据_工具替换后.xlsx, \
/opt/nas/p/liwenyan_Qwen3-Embedding/data/260707_新增两工具/emb_多轮测试集_344工具_260707_V4_工具替换后.xlsx, \
/opt/nas/p/liwenyan_Qwen3-Embedding/data/260707_新增两工具/emb_多任务测试集_344工具_260707_V4_新增operateGimbal和76工具测试数据_工具替换后.xlsx"

BATCH_SHEET_NAME="Sheet1"
QUERY_COLUMN="user"
TOP_K=20
GT_TOOLS_COLUMN="tools"
HIT_POSITION_COLUMN="命中位置"
HIT_NOT_FOUND=0
PORT=29504
gpu_id=7
# ===== Embedding 输出 =====
EMB_OUTPUT_PREFIX="${OUTPUT_PREFIX}_emb测试结果"

echo
echo "========================================"
echo "[STAGE 1] Embedding Retrieval"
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
  --gpu_id "${gpu_id}"

echo "[STAGE 1] DONE"


########################################
# ========== Stage 2: 构造 Rerank 测试数据 ==========
########################################
echo
echo "========================================"
echo "[STAGE 2] Build Rerank Test Data"
echo "========================================"


RERANK_DATA_PATH="${OUTPUT_DIR}/${EMB_OUTPUT_PREFIX}.xlsx"
RERANK_OUTPUT_PATH="${OUTPUT_DIR}/${OUTPUT_PREFIX}_rerank测试数据.xlsx"
TOOL_API_PATH="${KB_EXCEL_PATH}"

python get_rerank_test_data.py \
  --emb_test_output_path "${RERANK_DATA_PATH}" \
  --tool_api_path "${TOOL_API_PATH}" \
  --output_path "${RERANK_OUTPUT_PATH}"

echo "[STAGE 2] DONE"


########################################
# ========== Stage 3: Reranker DDP ==========
########################################
# GPU 配置（全局）
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
echo "[INFO] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

# ===== Reranker 模型 =====
RERANK_MODEL_PATH=""
# ===== Rerank 参数 =====
RERANK_BATCH_SIZE=16
RERANK_MAX_LENGTH=2048
RERANK_INSTRUCTION="Given the user request and the tool’s functional description, determine whether the tool can accomplish the user’s request."
RERANK_INPUT_EXCEL="${RERANK_OUTPUT_PATH}"
RERANK_OUTPUT_EXCEL="${OUTPUT_DIR}/${OUTPUT_PREFIX}_rerank测试结果.xlsx"

echo
echo "========================================"
echo "[STAGE 3] Reranker DDP Evaluation"
echo "========================================"

torchrun --nproc_per_node=8 --master_port ${PORT} tools_rerank_v1_lwy.py \
  --model_path "${RERANK_MODEL_PATH}" \
  --input_excel "${RERANK_INPUT_EXCEL}" \
  --output_excel "${RERANK_OUTPUT_EXCEL}" \
  --batch_size "${RERANK_BATCH_SIZE}" \
  --max_length "${RERANK_MAX_LENGTH}" \
  --instruction "${RERANK_INSTRUCTION}" \
  --top_k "${TOP_K}" \
  --hit_not_found_value "${HIT_NOT_FOUND}"

echo "[STAGE 3] DONE"



########################################
# ========== Stage 4: Fusion Emb + Rerank ==========
########################################
echo
echo "========================================"
echo "[STAGE 4] Fusion Embedding + Rerank"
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

echo "[STAGE 4] DONE"



########################################
# Pipeline End
########################################
echo
echo "========================================"
echo "[END] Auto Eval Pipeline Finished"
echo "========================================"


