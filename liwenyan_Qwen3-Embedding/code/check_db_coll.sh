#!/bin/bash

# 日志目录
LOG_DIR="/opt/nas/p/liwenyan_Qwen3-Embedding/logs/lwy_20260228_ZH"
mkdir -p "$LOG_DIR"

# 日志文件（按时间区分）
LOG_FILE="$LOG_DIR/vector_check_$(date +%Y%m%d_%H%M%S).log"

# 执行 Python 脚本，并记录所有输出
python check_db_collection.py > "$LOG_FILE" 2>&1

echo "✅ 执行完成，日志已保存到: $LOG_FILE"
