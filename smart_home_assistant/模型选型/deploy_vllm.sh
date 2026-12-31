#!/bin/bash

# ==================== VLLM 部署本地模型脚本 ====================

# 配置区域
MODEL_PATH="/opt/nas/p/decision/docker-env/agent_data/open_model/Qwen3.6-35B-A3B"
HOST="0.0.0.0"
PORT=8000
GPU_ID=0,1,2,3,4,5,6,7
TENSOR_PARALLEL_SIZE=8  # 如果使用多GPU，可以设置为更大的值
MAX_MODEL_LEN=16384
MAX_NUM_SEQS=256

# 日志配置
LOG_DIR="/opt/nas/p/liwenyan/0_HA_测试_260717/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/vllm_deploy_$(date +%Y%m%d_%H%M%S).log"

echo "========================================"
echo "[START] VLLM 模型部署"
echo "Time: $(date)"
echo "Model: ${MODEL_PATH}"
echo "Log: ${LOG_FILE}"
echo "========================================"

# 检查模型路径是否存在
if [ ! -d "${MODEL_PATH}" ]; then
    echo "[ERROR] 模型路径不存在: ${MODEL_PATH}"
    exit 1
fi

# 检查 vllm 是否安装
if ! command -v vllm &> /dev/null; then
    echo "[ERROR] vllm 未安装，请先运行: pip install vllm"
    exit 1
fi

# 启动 VLLM 服务
echo "[INFO] 启动 VLLM 服务..."
echo "[INFO] 模型路径: ${MODEL_PATH}"
echo "[INFO] 监听地址: ${HOST}:${PORT}"
echo "[INFO] GPU ID: ${GPU_ID}"
echo "[INFO] Tensor Parallel Size: ${TENSOR_PARALLEL_SIZE}"
echo "[INFO] Max Model Length: ${MAX_MODEL_LEN}"
echo "[INFO] Max Num Sequences: ${MAX_NUM_SEQS}"

CUDA_VISIBLE_DEVICES=${GPU_ID} nohup vllm serve \
    "${MODEL_PATH}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --max-num-seqs "${MAX_NUM_SEQS}" \
    --gpu-memory-utilization 0.7 \
    --dtype auto \
    --served-model-name "qwen3-35b-a3b" \
    --enforce-eager \
    > "${LOG_FILE}" 2>&1 &

SERVER_PID=$!
echo "[INFO] VLLM 服务已启动，PID: ${SERVER_PID}"
echo "[INFO] 日志文件: ${LOG_FILE}"
echo "[INFO] 等待服务就绪..."

# 等待服务就绪
MAX_WAIT=12000000
WAITED=0
while [ ${WAITED} -lt ${MAX_WAIT} ]; do
    if curl -s "http://${HOST}:${PORT}/health" > /dev/null 2>&1; then
        echo "[INFO] VLLM 服务已就绪！"
        echo ""
        echo "========================================"
        echo "[SUCCESS] 部署完成"
        echo "========================================"
        echo ""
        echo "API 端点:"
        echo "  健康检查: http://${HOST}:${PORT}/health"
        echo "  聊天接口: http://${HOST}:${PORT}/v1/chat/completions"
        echo "  补全接口: http://${HOST}:${PORT}/v1/completions"
        echo ""
        echo "测试命令:"
        echo "  curl -X POST http://${HOST}:${PORT}/v1/chat/completions \\"
        echo "    -H \"Content-Type: application/json\" \\"
        echo "    -d '{\"model\": \"qwen3-35b-a3b\", \"messages\": [{\"role\": \"user\", \"content\": \"你好\"}]}'"
        echo ""
        echo "停止服务:"
        echo "  kill ${SERVER_PID}"
        echo ""
        echo "查看日志:"
        echo "  tail -f ${LOG_FILE}"
        echo "========================================"
        exit 0
    fi
    sleep 2
    WAITED=$((WAITED + 2))
    echo -n "."
done

echo ""
echo "[ERROR] 服务启动超时（${MAX_WAIT}秒）"
echo "[INFO] 请检查日志: ${LOG_FILE}"
echo "[INFO] 进程 PID: ${SERVER_PID}"
exit 1
