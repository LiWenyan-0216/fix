import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
import os
from collections import defaultdict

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

def calculate_dataset_stats_batched(jsonl_file_paths: list[str], batch_size: int = 128, length_buckets: list[int] = None) -> tuple[int, dict[str, tuple[float, int]], float]:
    """
    计算给定 JSONL 数据集文件列表所需的推荐 max_length，并使用批量分词。
    同时统计不同长度区间的文本比例和数量，并计算平均长度。

    Args:
      jsonl_file_paths (list[str]): JSONL 数据集文件路径的列表。
      batch_size (int): 每次进行批量分词的文本数量。
      length_buckets (list[int], optional): 用于统计长度分布的桶的上限列表。
                                         例如 [2048, 4096, 6144] 会创建 (0, 2048], (2048, 4096], (4096, 6144], (>6144) 四个区间。
                                         如果为 None 或空列表，则只计算 max_length。

    Returns:
      tuple[int, dict[str, tuple[float, int]], float]: 包含 (推荐的 max_length, 长度分布统计字典, 平均长度)。
                                             长度分布字典的键是长度区间字符串，值是 (该区间内的文本比例, 该区间内的文本数量)。
    """
    max_total_length = 0
    sum_of_lengths = 0  # 新增：用于累积所有文本的长度
    current_batch_strings = []
    total_texts_processed = 0

    if length_buckets is None:
        length_buckets = []
    else:
        # 确保桶的定义是唯一的且已排序，以便正确计算区间
        length_buckets = sorted(list(set(length_buckets)))

    # 初始化桶计数
    # 键是范围的字符串表示，值是计数
    bucket_counts = defaultdict(int)

    # 辅助函数，用于处理一批编码
    def process_encodings(encodings_input_ids):
        nonlocal max_total_length, total_texts_processed, sum_of_lengths  # 声明为 nonlocal 以修改外部作用域变量
        for tokens_list in encodings_input_ids:
            current_total_length = len(tokens_list)
            sum_of_lengths += current_total_length  # 累加当前文本的长度
            total_texts_processed += 1
            if current_total_length > max_total_length:
                max_total_length = current_total_length

            # 如果定义了长度桶，则进行计数
            if length_buckets:
                found_bucket = False
                for i, upper_bound in enumerate(length_buckets):
                    if current_total_length <= upper_bound:
                        if i == 0:  # 第一个桶从 0 开始
                            bucket_range_str = f"(0, {upper_bound}]"
                        else:  # 后续桶从前一个上限开始
                            bucket_range_str = f"({length_buckets[i - 1]}, {upper_bound}]"
                        bucket_counts[bucket_range_str] += 1
                        found_bucket = True
                        break
                if not found_bucket:  # 如果长度大于所有定义的上限
                    bucket_range_str = f"(>{length_buckets[-1]})"
                    bucket_counts[bucket_range_str] += 1

    for file_path in jsonl_file_paths:
        print(f"正在处理文件: {file_path}")
        if not os.path.exists(file_path):
            print(f"警告: 文件不存在，跳过: {file_path}")
            continue

        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                entry = json.loads(line)
                user_query = entry["messages"][0]["content"]
                docs_to_check = []
                for pos_msg_list in entry.get("positive_messages", []):
                    if pos_msg_list and isinstance(pos_msg_list, list) and pos_msg_list[0].get("content"):
                        docs_to_check.append(pos_msg_list[0]["content"])
                for neg_msg_list in entry.get("negative_messages", []):
                    if neg_msg_list and isinstance(neg_msg_list, list) and neg_msg_list[0].get("content"):
                        docs_to_check.append(neg_msg_list[0]["content"])

                if not docs_to_check:
                    continue

                for doc in docs_to_check:
                    formatted_text_core = format_instruction(task, user_query, doc)
                    full_model_input_string = prefix + formatted_text_core + suffix
                    current_batch_strings.append(full_model_input_string)

                    if len(current_batch_strings) >= batch_size:
                        batched_encodings = tokenizer(current_batch_strings, add_special_tokens=False)['input_ids']
                        process_encodings(batched_encodings)
                        current_batch_strings = []

    # 处理循环结束后可能剩余的批次
    if current_batch_strings:
        batched_encodings = tokenizer(current_batch_strings, add_special_tokens=False)['input_ids']
        process_encodings(batched_encodings)

    # 计算比例并存储 (比例, 数量)
    length_stats = {}
    if total_texts_processed > 0:
        # 确保所有定义的桶都被表示，即使计数为 0
        prev_bound = 0
        for upper_bound in length_buckets:
            bucket_range_str = f"({prev_bound}, {upper_bound}]"
            count = bucket_counts.get(bucket_range_str, 0)
            length_stats[bucket_range_str] = (count / total_texts_processed, count)
            prev_bound = upper_bound
        # 处理 "大于" 的桶
        if length_buckets:  # 只有当实际有桶时才添加 ">" 桶
            bucket_range_str = f"(>{length_buckets[-1]})"
            count = bucket_counts.get(bucket_range_str, 0)
            length_stats[bucket_range_str] = (count / total_texts_processed, count)
        elif not length_buckets and total_texts_processed > 0:  # 如果没有定义桶，但处理了文本，则所有文本都在一个隐式桶中
            length_stats["(all)"] = (1.0, total_texts_processed)
    elif length_buckets:  # 如果没有处理文本，但定义了桶，则初始化比例和数量为 0
        prev_bound = 0
        for upper_bound in length_buckets:
            bucket_range_str = f"({prev_bound}, {upper_bound}]"
            length_stats[bucket_range_str] = (0.0, 0)
            prev_bound = upper_bound
        if length_buckets:  # 只有当实际有桶时才添加 ">" 桶
            length_stats[f"(>{length_buckets[-1]})"] = (0.0, 0)

    # 计算平均长度
    average_length = sum_of_lengths / total_texts_processed if total_texts_processed > 0 else 0

    return max_total_length, length_stats, average_length


# 您的文件路径
temp_file_name = ["/opt/nas/p/liwenyan_Qwen3-Embedding/data/260128/8垂域_多伦多任务_rerank_train_260128.jsonl"]

# 定义长度桶，您可以根据需要配置这些值
# 例如，您可以设置为 [2048, 4096, 6144, 8192, 10240, ...]
my_length_buckets = [1024, 2048, 4096, 6144, 8192, 10240]

# 调用修改后的函数
recommended_max_length, length_stats, average_length = calculate_dataset_stats_batched(
    temp_file_name,
    batch_size=64,  # 您可以根据内存和数据量调整这个值
    length_buckets=my_length_buckets
)

print(f"\n根据数据集计算出的推荐 max_length: {recommended_max_length}")
print(f"所有文本的**平均长度**: {average_length:.2f}")  # 打印平均长度

if length_stats:
    print("\n文本长度分布比例和数量:")
    # 用于正确排序长度区间字符串的辅助函数
    def sort_key_for_ranges(range_str):
        if range_str.startswith('(>'):
            return float('inf')  # 将 ">" 区间放在最后
        if range_str == "(all)":
            return -1  # 将 "(all)" 区间放在最前面
        # 提取区间的下限进行排序
        try:
            # 尝试从字符串中解析数字作为排序依据
            # 例如 "(0, 2048]" -> 0, "(2048, 4096]" -> 2048
            parts = range_str.replace('(', '').replace(']', '').split(',')
            if len(parts) > 1:
                return int(parts[0].strip())
            else:  # 如果只有一个数字，例如 "(>10240)"，则取这个数字
                return int(parts[0].strip().replace('>', ''))
        except ValueError:
            return 0  # 默认值，以防解析失败


    sorted_distribution_keys = sorted(length_stats.keys(), key=sort_key_for_ranges)

    for bucket_range in sorted_distribution_keys:
        proportion, count = length_stats[bucket_range]
        print(f"  {bucket_range.ljust(15)}: 比例 {proportion:.4f}, 数量 {count} ")

