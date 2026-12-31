#!/bin/bash

# 设置CUDA环境
export CUDA_PATH=/opt/nas/s/clk/cuda-12.2

# 配置参数
MODEL_BASE_DIR="/opt/nas/s/cloud-llm/lwy/0_smart_home_assistant/260731/smart_home_assistant_agent_V2_260731"
PREPARED_FILE="/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260729_inference/inference_data_False.json"
OUTPUT_DIR="/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803_inference_auto_2/output"
PYTHON_SCRIPT="/opt/nas/p/liwenyan/0_smart_home_assistant/batch_infer_smart_home_qwen3_5_260803_对齐提示词.py"
DEVICES="0,1,2,3,4,5,6,7"

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 收集所有 v* 目录下的 checkpoint
all_checkpoints=()
version_dirs=($(ls -d "$MODEL_BASE_DIR"/v* 2>/dev/null | sort))

if [ ${#version_dirs[@]} -eq 0 ]; then
    echo "错误: 在 $MODEL_BASE_DIR 下未找到任何 v* 目录"
    exit 1
fi

echo "=========================================="
echo "找到 ${#version_dirs[@]} 个版本目录:"
for vdir in "${version_dirs[@]}"; do
    vname=$(basename "$vdir")
    ckpt_count=$(ls -d "$vdir"/checkpoint-* 2>/dev/null | wc -l)
    echo "  $vname ($ckpt_count 个checkpoint)"
done
echo "=========================================="
echo ""

# 按版本分组,每个版本内的checkpoint按编号排序
for vdir in "${version_dirs[@]}"; do
    vname=$(basename "$vdir")
    checkpoints=($(ls -d "$vdir"/checkpoint-* 2>/dev/null | sort -t'-' -k2 -n))
    all_checkpoints+=("${checkpoints[@]}")
done

# 遍历所有checkpoint
total=${#all_checkpoints[@]}
current=0

for checkpoint_path in "${all_checkpoints[@]}"; do
    current=$((current + 1))
    checkpoint_name=$(basename "$checkpoint_path")
    version_name=$(basename "$(dirname "$checkpoint_path")")
    checkpoint_num=${checkpoint_name#checkpoint-}

    echo "=========================================="
    echo "[$current/$total] 正在处理: $version_name / $checkpoint_name"
    echo "模型路径: $checkpoint_path"
    echo "=========================================="

    # 生成tag: 包含版本号和checkpoint编号
    tag="smart_home_qwen3_5_260803_${version_name}_${checkpoint_num}_对齐提示词"

    # 运行推理
    python "$PYTHON_SCRIPT" \
        --prepared_file "$PREPARED_FILE" \
        --output_dir "$OUTPUT_DIR" \
        --tag "$tag" \
        --MODEL_PATH "$checkpoint_path" \
        --DEVICES "$DEVICES"

    if [ $? -eq 0 ]; then
        echo "✓ $checkpoint_name 处理成功"
        echo "输出文件: $OUTPUT_DIR/$tag.xlsx"
    else
        echo "✗ $checkpoint_name 处理失败"
    fi

    echo ""
    echo "等待5秒后继续下一个checkpoint..."
    sleep 5
    echo ""
done

echo "=========================================="
echo "所有checkpoint处理完成!"
echo "输出目录: $OUTPUT_DIR"
echo "生成的Excel文件:"
ls -lh "$OUTPUT_DIR"/*.xlsx 2>/dev/null || echo "未找到Excel文件"
echo "=========================================="
