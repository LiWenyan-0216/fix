"""
将 JSONL 格式的 embedding + rerank 结果转换为 Excel
"""

import json
import pandas as pd
import os


def convert_jsonl_to_excel(input_jsonl_path, output_excel_path):
    """
    将 JSONL 文件转换为 Excel，格式如下：
    - user: 原始 query
    - embedding_results: ['tool1', 'tool2', ...]
    - embedding_scores: [score1, score2, ...]
    - reranked_results: ['tool1', 'tool2', ...]
    - reranked_scores: [score1, score2, ...]

    Args:
        input_jsonl_path: 输入 JSONL 文件路径
        output_excel_path: 输出 Excel 文件路径
    """
    print(f"读取 JSONL 文件: {input_jsonl_path}")

    records = []
    with open(input_jsonl_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                data = json.loads(line)

                # 提取 query
                query = data.get("query", "")

                # 提取 embedding_results
                embedding_results = data.get("embedding_results", [])
                emb_tool_names = [r["tool_en_name"] for r in embedding_results]
                emb_scores = [float(r["score"]) for r in embedding_results]

                # 提取 reranked_results
                reranked_results = data.get("reranked_results", [])
                rerank_tool_names = [r["tool_en_name"] for r in reranked_results]
                rerank_scores = [float(r["rerank_score"]) for r in reranked_results]

                records.append({
                    "user": query,
                    "embedding_results": emb_tool_names,
                    "embedding_scores": emb_scores,
                    "reranked_results": rerank_tool_names,
                    "reranked_scores": rerank_scores
                })

            except (json.JSONDecodeError, KeyError) as e:
                print(f"第 {line_num} 行解析失败: {e}")
                continue

    print(f"共解析 {len(records)} 条记录")

    # 创建 DataFrame
    df = pd.DataFrame(records)

    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_excel_path), exist_ok=True)

    # 写入 Excel
    print(f"写入 Excel: {output_excel_path}")
    df.to_excel(output_excel_path, index=False)

    print("转换完成！")
    return output_excel_path


if __name__ == "__main__":
    input_jsonl = "/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_model/lwy_20260728_ZH_AgentVLM344tools_Skills60tools_V10/Qwen3-Embedding-4B-AgentVLM344tools_Skills60tools_V10_001229/v0-20260728-001332/人工测试结果_260729_emb_rerank.jsonl"
    output_excel = "/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_model/lwy_20260728_ZH_AgentVLM344tools_Skills60tools_V10/Qwen3-Embedding-4B-AgentVLM344tools_Skills60tools_V10_001229/v0-20260728-001332/人工测试结果_260729_emb_rerank.xlsx"

    convert_jsonl_to_excel(input_jsonl, output_excel)
