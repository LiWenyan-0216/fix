#!/bin/bash

# =========================
# GPU 配置
# =========================
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# =========================
# 路径参数
# =========================
# MODEL_PATH=/opt/nas/p/liwenyan_Qwen3-Embedding/models/Qwen3-Reranker-4B
# OUTPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260120/基座rerank_test_result_2.xlsx
# INPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260120/rerank_test_v1.xlsx

# MODEL_PATH=/opt/nas/p/liwenyan_Qwen3-Embedding/output_model/lwy_20260120_ZH/Qwen3-Reranker-4B_lr6e-6_ep1_140122/v0-20260120-140157/checkpoint-190
# INPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260121/训练rerank_test_v2.xlsx
# OUTPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260121/基座rerank_test_result_2.xlsx

MODEL_PATH=/opt/nas/p/liwenyan_Qwen3-Embedding/output_model/lwy_20260121_ZH/Qwen3-Reranker-4B_lr6e-6_ep1_8垂域多任务多轮_223958/v0-20260121-224027/checkpoint-461
# INPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练rerank_8垂域_20260122_105449_训练集.xlsx
# OUTPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练rerank_8垂域_20260122_105449_测试结果.xlsx
# LOG_END=8垂域

# INPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练rerank_多任务_20260122_110520_训练集.xlsx
# OUTPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练rerank_多任务_20260122_110520_测试结果.xlsx
# LOG_END=多任务

# INPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练rerank_多轮_20260122_110258_训练集.xlsx
# OUTPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122/训练rerank_多轮_20260122_110258_测试结果.xlsx
# LOG_END=多轮


# INPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练rerank_8垂域_V2_20260122_123749_测试集.xlsx
# OUTPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练rerank_8垂域_V2_20260122_123749_测试结果.xlsx
# LOG_END=8垂域_V2

# INPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练rerank_多轮_V2_20260122_122948_测试集.xlsx
# OUTPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练rerank_多轮_V2_20260122_122948_测试结果.xlsx
# LOG_END==多轮_V2

# INPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练rerank_多任务_V2_20260122_122139_测试集.xlsx
# OUTPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V2/训练rerank_多任务_V2_20260122_122139_测试结果.xlsx
# LOG_END=多任务_V2


# INPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V3_扩充测试集_top20/训练rerank_8垂域_V3_20260122_164137_测试集.xlsx
# OUTPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V3_扩充测试集_top20/训练rerank_8垂域_V3_20260122_164137_测试结果.xlsx
# LOG_END=8垂域_V3

# INPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V3_扩充测试集_top20/训练rerank_多轮_V3_20260122_163408_测试集.xlsx
# OUTPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V3_扩充测试集_top20/训练rerank_多轮_V3_20260122_163408_测试结果.xlsx
# LOG_END=多轮_V3

# INPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V3_扩充测试集_top20/训练rerank_多任务_V3_20260122_162442_测试集.xlsx
# OUTPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V3_扩充测试集_top20/训练rerank_多任务_V3_20260122_162442_测试结果.xlsx
# LOG_END=多任务_V3

# INPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V4_扩充测试集_top20/训练rerank_8垂域_V3_20260122_164137_测试集_2.xlsx
# OUTPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V4_扩充测试集_top20/训练rerank_8垂域_V3_20260122_164137_测试结果_2.xlsx
# LOG_END=8垂域_V4

# INPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V4_扩充测试集_top20/训练rerank_多轮_V3_20260122_163408_测试集_2.xlsx
# OUTPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V4_扩充测试集_top20/训练rerank_多轮_V3_20260122_163408_测试结果_2.xlsx
# LOG_END=多轮_V4



INPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V4_扩充测试集_top20/训练rerank_多任务_V3_20260122_162442_测试集_2.xlsx
OUTPUT_EXCEL=/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/260122_V4_扩充测试集_top20/训练rerank_多任务_V3_20260122_162442_测试结果_2.xlsx
LOG_END=多任务_V4

# =========================
# 推理参数
# =========================
BATCH_SIZE=16
MAX_LENGTH=2048
INSTRUCTION="Given the user query, retrieval the relevant passages"

# =========================
# 日志目录
# =========================
LOG_ROOT=/opt/nas/p/liwenyan_Qwen3-Embedding/logs
RUN_TAG=lwy_$(date +"%Y%m%d")_ZH
LOG_DIR=${LOG_ROOT}/${RUN_TAG}
mkdir -p ${LOG_DIR}



# =========================
# 日志文件名（带时间戳）
# =========================
TIME_STR=$(date +"%Y%m%d_%H%M%S")
LOG_FILE=${LOG_DIR}/eval_rerank_${TIME_STR}_${LOG_END}.log

# =========================
# 运行 DDP
# =========================
torchrun --nproc_per_node=8 tools_rerank_v1_lwy.py \
  --model_path ${MODEL_PATH} \
  --input_excel ${INPUT_EXCEL} \
  --output_excel ${OUTPUT_EXCEL} \
  --batch_size ${BATCH_SIZE} \
  --max_length ${MAX_LENGTH} \
  --instruction "${INSTRUCTION}" \
  2>&1 | tee ${LOG_FILE}

echo "Log saved to ${LOG_FILE}"



