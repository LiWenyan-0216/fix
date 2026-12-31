#!/bin/bash

while true; do
    PID=$(ps -ef | grep gpu_burn.py | grep -v grep | awk '{print $2}')
    if [ -n "$PID" ]; then
        echo "$(date '+%Y-%m-%d %H:%M:%S') - 发现 gpu_burn.py 进程，PID: ${PID}，正在杀死..."
        kill -9 ${PID}
        echo "$(date '+%Y-%m-%d %H:%M:%S') - 已杀死进程 ${PID}"
    else
        echo "$(date '+%Y-%m-%d %H:%M:%S') - 未发现 gpu_burn.py 进程"
    fi
    sleep 30
done


#   使用方法：
#   # 前台运行（可以看到日志输出）
#   /opt/nas/p/liwenyan/0_smart_home_assistant/kill_gpu_burn.sh
#   # 后台运行
#   nohup /opt/nas/p/liwenyan/0_smart_home_assistant/kill_gpu_burn.sh > /opt/nas/p/liwenyan/0_smart_home_assistant/kill_gpu_burn1.log 2>&1 &
#   nohup /opt/nas/p/liwenyan/0_smart_home_assistant/kill_gpu_burn.sh > /opt/nas/p/liwenyan/0_smart_home_assistant/kill_gpu_burn2.log 2>&1 &
#   # 查看后台进程
#   ps -ef | grep kill_gpu_burn.sh
#   # 停止脚本
#   kill -9 <PID>
#   脚本会每30秒检查一次，如果发现 gpu_burn.py 进程就自动杀死，并记录时间戳日志。