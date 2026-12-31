#!/bin/bash

# ==================== VLLM 服务检查脚本 ====================

HOST="0.0.0.0"
PORT=8000
MODEL_NAME="qwen3-35b-a3b"

echo "========================================"
echo "[START] VLLM 服务检查"
echo "========================================"

# 检查服务是否就绪
echo -n "[INFO] 检查服务健康状态..."
if curl -s "http://${HOST}:${PORT}/health" > /dev/null 2>&1; then
    echo " OK"
else
    echo " FAILED"
    echo "[ERROR] 服务未运行或不可访问"
    echo "[INFO] 请先启动服务: ./deploy_vllm.sh"
    exit 1
fi

# 获取模型信息
echo ""
echo "[INFO] 可用模型列表:"
curl -s "http://${HOST}:${PORT}/v1/models" | python3 -m json.tool 2>/dev/null || echo "  [无法解析模型信息]"

echo ""
echo "========================================"
echo "开始对话测试（输入 'quit' 或 'exit' 退出）"
echo "========================================"

while true; do
    echo ""
    echo "--- 新对话 ---"

    # 读取用户输入
    read -rp "请输入你的问题: " USER_INPUT

    if [ "${USER_INPUT}" = "quit" ] || [ "${USER_INPUT}" = "exit" ]; then
        echo "[INFO] 再见！"
        break
    fi

    if [ -z "${USER_INPUT}" ]; then
        echo "[WARN] 输入为空，请重新输入"
        continue
    fi

    # 发送请求
    echo -n "[INFO] 正在请求... "
    RESPONSE=$(curl -s -X POST "http://${HOST}:${PORT}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{
            \"model\": \"${MODEL_NAME}\",
            \"messages\": [
                {\"role\": \"user\", \"content\": \"${USER_INPUT}\"}
            ],
            \"temperature\": 0.7,
            \"max_tokens\": 512
        }")

    if [ $? -ne 0 ]; then
        echo "FAILED"
        echo "[ERROR] 请求失败"
        continue
    fi

    echo "OK"

    # 解析并显示回复
    echo ""
    echo "[ASSISTANT]:"
    echo "${RESPONSE}" | python3 -c "
import sys, json
try:
    data = json.load(sys.stdin)
    content = data['choices'][0]['message']['content']
    print(content)
except:
    print('[ERROR] 解析回复失败')
    print('原始响应:', data if 'data' in dir() else 'N/A')
" 2>/dev/null || echo "[ERROR] 解析回复失败，原始响应: ${RESPONSE}"

    echo ""
    echo "--- 对话结束 ---"
done

echo ""
echo "========================================"
echo "[END] 检查完成"
echo "========================================"
