#!/bin/bash

SCRIPT_PATH="/opt/nas/p/liwenyan/0_smart_home_assistant/sft-qwen3.5-35b-a3b-full-260807-smart_home_V4.sh"
INTERVAL=10000  # 2小时 = 7200秒

while true; do
    echo "$(date '+%Y-%m-%d %H:%M:%S') - 开始执行训练脚本..."
    bash ${SCRIPT_PATH}
    EXIT_CODE=$?
    echo "$(date '+%Y-%m-%d %H:%M:%S') - 训练脚本执行完成，退出码: ${EXIT_CODE}"
    echo "$(date '+%Y-%m-%d %H:%M:%S') - 等待 ${INTERVAL} 秒后重新执行..."
    sleep ${INTERVAL}
done


#   使用方法：
#   # 前台运行（可以看到日志输出）
#   /opt/nas/p/liwenyan/0_smart_home_assistant/run_training_every_2h.sh
#   # 后台运行
#   nohup /opt/nas/p/liwenyan/0_smart_home_assistant/run_training_every_2h.sh > /opt/nas/p/liwenyan/0_smart_home_assistant/run_training_every_2h.log 2>&1 &
#   # 查看后台进程
#   ps -ef | grep run_training_every_2h.sh
#   # 停止脚本
#   kill -9 <PID>
#   脚本会每2小时执行一次训练脚本，并记录执行时间和退出码。