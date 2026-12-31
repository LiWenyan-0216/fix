#!/usr/bin/env python3
"""
模糊语义-模糊定义文件生成

基于 Qwen3-Embedding-4B 模型，对工具定义中的每个 service 做向量化，
计算两两相似度，为每个 service 找出 top5 相似的 service。

输出格式：
{
    "key1": {"相似key1": 分数, "相似key2": 分数, ...},  # top5 相似
    "key2": {"相似key1": 分数, ...},
    ...
}

key = function.name + "." + parameters.properties.xxx_service
"""

import json
import os
import re
import sys
import time
import argparse
from datetime import datetime

import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoTokenizer, AutoModel


# ==================== 参数 ====================

def parse_args():
    parser = argparse.ArgumentParser(description="模糊语义-模糊定义文件生成")
    parser.add_argument("--model_path", type=str,
                        default="/opt/nas/p/liwenyan_Qwen3-Embedding/models/Qwen3-Embedding-4B",
                        help="Qwen3-Embedding 模型路径")
    parser.add_argument("--input_path", type=str,
                        default="/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260824/模糊语义类数据/smart_home_tool_api_merged_260809_split.jsonl",
                        help="工具定义文件路径")
    parser.add_argument("--device_list_path", type=str,
                        default="/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260821_设备生成/yoyo-smart-home-devices-list.json",
                        help="实体信息文件路径（yoyo-smart-home-devices-list.json）")
    parser.add_argument("--output_path", type=str,
                        default=None,
                        help="输出 JSON 文件路径，默认为输入同目录下")
    parser.add_argument("--top_k", type=int, default=5, help="每个 key 找 topK 相似")
    parser.add_argument("--gpu_id", type=int, default=5, help="GPU ID")
    parser.add_argument("--vector_len", type=int, default=2560, help="向量维度（Qwen3-Embedding-4B 为 2560）")
    return parser.parse_args()


# ==================== 设备选择 ====================

def get_device(gpu_id):
    if torch.cuda.is_available():
        num_gpu = torch.cuda.device_count()
        if gpu_id < 0 or gpu_id >= num_gpu:
            print(f"[警告] GPU_ID={gpu_id} 超出可用 GPU 数量 {num_gpu}，切换到 CPU")
            return torch.device("cpu")
        device = torch.device(f"cuda:{gpu_id}")
        print(f"使用设备: {device}（总 GPU 数量: {num_gpu}）")
        return device
    else:
        print("[警告] 未检测到可用 GPU，切换到 CPU")
        return torch.device("cpu")


# ==================== Embedding ====================

def last_token_pool(last_hidden_states, attention_mask):
    """Qwen 官方推荐的 last_token_pool"""
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[
            torch.arange(batch_size, device=last_hidden_states.device),
            sequence_lengths
        ]


def build_embed_text(tokenizer, model, device):
    """构建 embedding 函数"""
    def embed_text(texts):
        if isinstance(texts, str):
            texts = [texts]
        inputs = tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=2048
        ).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            last_hidden_state = outputs.last_hidden_state
            emb = last_token_pool(last_hidden_state, inputs["attention_mask"])
            emb = F.normalize(emb, p=2, dim=-1)
        return emb.detach().cpu().numpy()
    return embed_text


# ==================== 数据解析 ====================

def truncate_func_desc(func_desc):
    """
    从 func_desc 中提取关键语义字段，去掉技术细节

    func_desc 用 \\n 分割后结构规整（8个固定字段 + 可选字段）：
        第0行: 设备功能：{'功能概括': '海信冰箱 冷藏室温度设置'}
        第1行: 状态：5.0
        第2行: 单位：°C
        第3行: 领域：number
        第4行: 位置：厨房
        第5行: 制造商：Hisense
        第6行: 设备类型：无
        第7行: 参考属性：{...}
        可选: 预设模式/可选项/范围

    只保留：功能概括 + 位置 + 制造商（关键语义）
    去掉：状态、单位、领域、设备类型、范围、参考属性（技术细节）
    """
    parts = func_desc.split('\n')

    # 第0行：设备功能，提取功能概括
    summary_line = parts[0] if len(parts) > 0 else ""
    if '功能概括' in summary_line:
        # 从 '功能概括': 'xxx' 中提取 xxx
        summary_match = re.search(r"'功能概括': '([^']+)'", summary_line)
        summary = summary_match.group(1) if summary_match else ""
    else:
        summary = summary_line.split('：', 1)[1] if '：' in summary_line else summary_line

    # 第4行：位置，用 split 取冒号后的完整值（避免 \S+ 被空格截断）
    location_line = parts[4] if len(parts) > 4 else ""
    location = location_line.split('：', 1)[1] if '：' in location_line else ""
    # 归一化位置空格（"客 厅"→"客厅"）
    location = location.replace(' ', '')

    # 第5行：制造商，用 split 取冒号后的完整值
    manufacturer_line = parts[5] if len(parts) > 5 else ""
    manufacturer = manufacturer_line.split('：', 1)[1] if '：' in manufacturer_line else ""

    return f"实体功能: {summary} ; 位置: {location} ; 品牌{manufacturer}"


def load_device_mapping(device_list_path):
    """
    读取实体信息文件，建立 entityId → deviceName 映射

    Args:
        device_list_path: yoyo-smart-home-devices-list.json 文件路径

    Returns:
        entity_to_device: {entityId: deviceName}
    """
    with open(device_list_path, "r", encoding="utf-8") as f:
        device_list = json.load(f)

    entity_to_device = {}
    for item in device_list:
        entity_to_device[item["entityId"]] = item.get("deviceName", "")

    return entity_to_device


def load_tool_definitions(input_path, entity_to_device):
    """
    读取工具定义文件，提取每个 service 的 key、embedding 文本、设备名

    function.name = entityId，通过 entity_to_device 映射到 deviceName

    Returns:
        keys: key 列表
        texts: embedding 文本列表
        device_names: 每个 key 对应的 deviceName 列表
    """
    keys = []
    texts = []
    device_names = []

    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            func = data.get("function", {})
            func_name = func.get("name", "")
            func_desc = func.get("description", "")
            properties = func.get("parameters", {}).get("properties", {})

            # 通过 function.name（= entityId）映射 deviceName
            device_name = entity_to_device.get(func_name, "")

            for service_key, service_def in properties.items():
                # 构建唯一 key
                key = f"{func_name}.{service_key}"

                # 构建 embedding 文本：截断的 func_desc + service_key + service 完整 JSON
                # 结合 V1（截断设备信息）和 V2/V3（service 功能语义）
                truncated = truncate_func_desc(func_desc)
                text = f"{truncated}\n{service_key}: {json.dumps(service_def, ensure_ascii=False)}"

                keys.append(key)
                texts.append(text)
                device_names.append(device_name)

    return keys, texts, device_names


# ==================== 相似度计算 ====================

def compute_similarity_matrix(embeddings):
    """
    计算两两相似度矩阵（cosine）

    Args:
        embeddings: [N, hidden_dim] 的向量矩阵

    Returns:
        similarity_matrix: [N, N] 的相似度矩阵
    """
    # embeddings 已经 L2 归一化，直接点积就是 cosine 相似度
    similarity_matrix = embeddings @ embeddings.T
    return similarity_matrix


def find_top_k_similar(similarity_matrix, keys, device_names, top_k):
    """
    对每个 key 找出 top_k 相似的 key（排除自己 + 排除同设备），并附带相似度分数

    Args:
        similarity_matrix: [N, N] 相似度矩阵
        keys: key 列表
        device_names: 每个 key 对应的 deviceName 列表
        top_k: 找 top_k 相似

    Returns:
        result_dict: {key: {相似key: 分数}}
    """
    result_dict = {}
    n = len(keys)

    for i in range(n):
        # 取第 i 行，排除自己 + 排除同设备
        scores = similarity_matrix[i].copy()
        scores[i] = -np.inf  # 排除自己

        # 排除同 deviceName 的 key（只找不同设备的相似 service）
        for j in range(n):
            if device_names[j] == device_names[i]:
                scores[j] = -np.inf

        # 找 top_k 相似的索引
        top_indices = np.argsort(scores)[::-1][:top_k]

        # 构建 {相似key: 分数} 字典
        similar_dict = {}
        for idx in top_indices:
            similar_key = keys[idx]
            similar_score = float(scores[idx])
            similar_dict[similar_key] = round(similar_score, 6)

        result_dict[keys[i]] = similar_dict

    return result_dict


# ==================== 主函数 ====================

def main():
    args = parse_args()

    # 1. 设备 & 模型
    device = get_device(args.gpu_id)
    print(f"正在加载 Qwen3-Embedding-4B 模型: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        local_files_only=True,
        padding_side="left"
    )
    model = AutoModel.from_pretrained(
        args.model_path,
        local_files_only=True,
    )
    model.to(device)
    model.eval()
    print("模型加载完成")

    embed_text = build_embed_text(tokenizer, model, device)

    # 2. 读取设备映射
    print(f"\n读取实体信息: {args.device_list_path}")
    entity_to_device = load_device_mapping(args.device_list_path)
    print(f"共 {len(entity_to_device)} 个实体")

    # 3. 读取工具定义
    print(f"\n读取工具定义: {args.input_path}")
    keys, texts, device_names = load_tool_definitions(args.input_path, entity_to_device)
    print(f"共提取 {len(keys)} 个 service key")

    # 4. 批量 embedding
    print(f"\n开始 embedding，共 {len(texts)} 条文本...")
    batch_size = 64
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        batch_emb = embed_text(batch_texts)
        all_embeddings.append(batch_emb)
        print(f"  已处理 {min(i+batch_size, len(texts))}/{len(texts)}")

    embeddings = np.vstack(all_embeddings)
    print(f"embedding 完成，向量维度: {embeddings.shape}")

    # 5. 计算相似度矩阵
    print(f"\n计算相似度矩阵...")
    similarity_matrix = compute_similarity_matrix(embeddings)

    # 6. 找 top_k 相似（排除同设备）
    print(f"查找 top{args.top_k} 相似（排除同设备）...")
    result_dict = find_top_k_similar(similarity_matrix, keys, device_names, args.top_k)

    # 6. 输出
    if args.output_path is None:
        input_dir = os.path.dirname(args.input_path)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_path = os.path.join(
            input_dir, f"similar_services_top{args.top_k}_{timestamp}.json"
        )

    output_dir = os.path.dirname(args.output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存到: {args.output_path}")
    print(f"共 {len(result_dict)} 个 key")

    # 打印几个示例
    print(f"\n示例（前3个 key）:")
    for i, (key, similar) in enumerate(result_dict.items()):
        if i >= 3:
            break
        print(f"\n  {key}")
        for j, (sim_key, sim_score) in enumerate(similar.items(), 1):
            print(f"    {j}. {sim_key} ({sim_score:.6f})")


if __name__ == "__main__":
    main()
