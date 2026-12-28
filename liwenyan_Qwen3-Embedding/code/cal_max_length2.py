import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
import os
# from collections import defaultdict # 在此方法中不再需要 defaultdict

# Requires transformers>=4.51.0
def format_instruction(instruction, query, doc):
    if instruction is None:
        instruction = 'Given a web search query, retrieve relevant passages that answer the query'
    output = "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(instruction=instruction, query=query, doc=doc)
    return output

# 请确保这里的路径是正确的，并且模型已经下载到本地
tokenizer = AutoTokenizer.from_pretrained("/opt/nas/p/liwenyan_Qwen3-Embedding/models/Qwen3-Embedding-4B", padding_side='left')

# The prefix for the model's input format
prefix = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
# The suffix for the model's input format, adjusted to remove specific elements
suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

# Note: prefix_tokens and suffix_tokens are no longer needed if we tokenize the full string
task = 'Given a web search query, retrieve relevant passages that answer the query'

def calculate_dataset_stats_concatenated_per_entry(jsonl_file_paths: list[str]) -> tuple[int, float, list[tuple[int, str]]]:
    """
    计算给定 JSONL 数据集文件列表的推荐 max_length 和平均长度。
    此方法将每个 entry 中的所有 doc (来自 positive_messages 和 negative_messages)
    各自与 instruction 和 query 组合成 full_model_input_string，然后将这些字符串全部拼接起来，
    最后对这个拼接后的超长字符串进行分词并计算其长度。

    Args:
      jsonl_file_paths (list[str]): JSONL 数据集文件路径的列表。

    Returns:
      tuple[int, float, list[tuple[int, str]]]: 包含 (所有 entry 拼接文本的最大长度,
                                             所有 entry 拼接文本的平均长度,
                                             一个包含 (长度, user_query) 的列表，用于后续排序和打印)。
    """
    max_total_length = 0
    sum_of_lengths = 0
    total_entries_processed = 0 # 统计处理的 JSONL entry 数量
    entry_lengths = [] # 用于存储每个 entry 的 (长度, user_query)

    for file_path in jsonl_file_paths:
        print(f"正在处理文件: {file_path}")
        if not os.path.exists(file_path):
            print(f"警告: 文件不存在，跳过: {file_path}")
            continue

        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                entry = json.loads(line)
                user_query = entry["messages"][0]["content"]

                all_full_model_input_strings_for_entry = []

                docs_found_in_entry = False

                # 收集所有 positive_messages 的 content 并构建 full_model_input_string
                for pos_msg_list in entry.get("positive_messages", []):
                    if pos_msg_list and isinstance(pos_msg_list, list) and pos_msg_list[0].get("content"):
                        doc = pos_msg_list[0]["content"]
                        formatted_text_core = format_instruction(task, user_query, doc)
                        all_full_model_input_strings_for_entry.append(prefix + formatted_text_core + suffix)
                        docs_found_in_entry = True

                # 收集所有 negative_messages 的 content 并构建 full_model_input_string
                for neg_msg_list in entry.get("negative_messages", []):
                    if neg_msg_list and isinstance(neg_msg_list, list) and neg_msg_list[0].get("content"):
                        doc = neg_msg_list[0]["content"]
                        formatted_text_core = format_instruction(task, user_query, doc)
                        all_full_model_input_strings_for_entry.append(prefix + formatted_text_core + suffix)
                        docs_found_in_entry = True

                # 如果当前 entry 没有任何文档，则跳过此 entry 的长度计算
                if not docs_found_in_entry:
                    continue

                # 将所有为当前 entry 生成的 full_model_input_string 拼接起来
                concatenated_string_for_entry = "".join(all_full_model_input_strings_for_entry)
                
                # 对这个拼接后的超长字符串进行一次性分词
                tokens_list = tokenizer(concatenated_string_for_entry, add_special_tokens=False)['input_ids']
                current_total_length = len(tokens_list)

                sum_of_lengths += current_total_length
                total_entries_processed += 1 # 每处理一个 JSONL entry 计数加一

                if current_total_length > max_total_length:
                    max_total_length = current_total_length
                
                entry_lengths.append((current_total_length, user_query)) # 记录当前 entry 的长度和 query

    # 计算平均长度
    average_length = sum_of_lengths / total_entries_processed if total_entries_processed > 0 else 0

    return max_total_length, average_length, entry_lengths

# 您的文件路径
temp_file_name = ["/opt/nas/p/liwenyan_Qwen3-Embedding/data/260128/8垂域_多伦多任务_rerank_train_260128.jsonl"]

# 调用修改后的函数
recommended_max_length, average_length, all_entry_lengths = calculate_dataset_stats_concatenated_per_entry(
    temp_file_name
)

print(f"\n根据数据集中每个 entry 拼接所有文档后计算出的推荐 max_length: {recommended_max_length}")
print(f"所有 entry 拼接文档后的**平均长度**: {average_length:.2f}")

# 排序并打印最长的10条
if all_entry_lengths:
    # 按照长度降序排序
    all_entry_lengths.sort(key=lambda x: x[0], reverse=True)
    print("\n长度最长的10个 entry (长度, user_query):")
    for i, (length, query) in enumerate(all_entry_lengths[:10]):
        # print(f"  {i+1}. 长度: {length}, Query: \"{query}\"")
        print(f"  {i+1}. 长度: {length}")
else:
    print("\n没有处理任何 entry，无法打印最长的10条。")
