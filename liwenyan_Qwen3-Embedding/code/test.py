# from transformers import AutoTokenizer
# import json

# MODEL_PATH = "/opt/nas/p/liwenyan_Qwen3-Embedding/models/Qwen3-Embedding-4B"

# tokenizer = AutoTokenizer.from_pretrained(
#     MODEL_PATH,
#     use_fast=True,
#     trust_remote_code=True
# )

# with open("/opt/nas/p/liwenyan_Qwen3-Embedding/output_data/tool_embedding_data_ZH/output_train_20260112_105921.json", "r", encoding="utf-8") as f:
#     text = f.read()

# tokens = tokenizer(
#     text,
#     add_special_tokens=False
# )["input_ids"]

# print("token 数量:", len(tokens))



# import json
# from transformers import AutoTokenizer
# from tqdm import tqdm

# # ===== 配置 =====
# # MODEL_PATH = "/opt/nas/p/liwenyan_Qwen3-Embedding/models/Qwen3-Reranker-4B"
# # DATA_PATH = "/opt/nas/p/liwenyan_Qwen3-Embedding/data/260126/8垂域_多伦多任务_rerank_train_260126.jsonl"
# # DATA_PATH = "/opt/nas/p/liwenyan_Qwen3-Embedding/data/260126/8垂域_多伦多任务_rerank_train_260126_所有参数.jsonl"
# # DATA_PATH = "/opt/nas/p/liwenyan_Qwen3-Embedding/data/260126/8垂域_多伦多任务_rerank_train_260126_必选参数.jsonl"


# MODEL_PATH = "/opt/nas/p/liwenyan_Qwen3-Embedding/models/Qwen3-Embedding-4B"
# # DATA_PATH = "/opt/nas/p/liwenyan_Qwen3-Embedding/data/260126/8垂域_多伦多任务_emb_train_260126.jsonl"
# # DATA_PATH = "/opt/nas/p/liwenyan_Qwen3-Embedding/data/260126/8垂域_多伦多任务_emb_train_260126_所有参数.jsonl"
# DATA_PATH = "/opt/nas/p/liwenyan_Qwen3-Embedding/data/260126/8垂域_多伦多任务_emb_train_260126_必选参数.jsonl"



# LENGTH_THRESHOLD = 2048   # 你关心的阈值
# # OUTPUT_LONG_JSONL = "/opt/nas/p/liwenyan_Qwen3-Embedding/data/260126/long_samples_over_2048_rerank_必选参数.jsonl"
# OUTPUT_LONG_JSONL = "/opt/nas/p/liwenyan_Qwen3-Embedding/data/260126/long_samples_over_2048_emb_必选参数.jsonl"

# # ===== 加载 tokenizer =====
# tokenizer = AutoTokenizer.from_pretrained(
#     MODEL_PATH,
#     trust_remote_code=True
# )

# def count_tokens_from_messages(messages):
#     """
#     和 Swift / Qwen3 template 行为一致的 token 统计
#     """
#     text = tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True
#     )
#     return len(tokenizer(text).input_ids)

# long_samples = []

# with open(DATA_PATH, "r", encoding="utf-8") as f:
#     for idx, line in tqdm(enumerate(f), desc="Scanning jsonl"):
#         data = json.loads(line)

#         # ✅ 这里用 messages（Swift 实际训练用的字段）
#         messages = data.get("messages")
#         if not messages:
#             continue

#         token_len = count_tokens_from_messages(messages)

#         if token_len > LENGTH_THRESHOLD:
#             data["_token_length"] = token_len
#             data["_line_id"] = idx
#             long_samples.append(data)

# # ===== 输出结果 =====
# with open(OUTPUT_LONG_JSONL, "w", encoding="utf-8") as f:
#     for x in long_samples:
#         f.write(json.dumps(x, ensure_ascii=False) + "\n")

# print(f"✅ 总样本数: {idx + 1}")
# print(f"🚨 超过 {LENGTH_THRESHOLD} token 的样本数: {len(long_samples)}")
# print(f"📄 已保存到: {OUTPUT_LONG_JSONL}")



import json
from transformers import AutoTokenizer
from tqdm import tqdm
from pathlib import Path

# ===== 配置 =====
# MODEL_PATH = "/opt/nas/p/liwenyan_Qwen3-Embedding/models/Qwen3-Embedding-4B"
MODEL_PATH = "/opt/nas/p/liwenyan_Qwen3-Embedding/models/Qwen3-Reranker-4B"

# DATA_PATHS = [
#     "/opt/nas/p/liwenyan_Qwen3-Embedding/data/260126/8垂域_多伦多任务_emb_train_260126.jsonl",
#     "/opt/nas/p/liwenyan_Qwen3-Embedding/data/260126/8垂域_多伦多任务_emb_train_260126_所有参数.jsonl",
#     "/opt/nas/p/liwenyan_Qwen3-Embedding/data/260126/8垂域_多伦多任务_emb_train_260126_必选参数.jsonl",
#     # ... 十多个文件继续往里加
# ]

DATA_PATHS = [
    "/opt/nas/p/liwenyan_Qwen3-Embedding/data/260126/8垂域_多伦多任务_rerank_train_260126.jsonl",
    "/opt/nas/p/liwenyan_Qwen3-Embedding/data/260126/8垂域_多伦多任务_rerank_train_260126_所有参数.jsonl",
    "/opt/nas/p/liwenyan_Qwen3-Embedding/data/260126/8垂域_多伦多任务_rerank_train_260126_必选参数.jsonl",
]

LENGTH_THRESHOLD = 2048
# OUTPUT_DIR = "/opt/nas/p/liwenyan_Qwen3-Embedding/data/260126/emb测试max_length结果"
OUTPUT_DIR = "/opt/nas/p/liwenyan_Qwen3-Embedding/data/260126/rerank测试max_length结果"

# ===== 初始化 =====
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True
)

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

def count_tokens_precise(messages):
    """
    ✅ Embedding / Reranker 专用 token 统计（准口径）
    """
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )
    return len(tokenizer(text).input_ids)

# ===== 主流程：一个文件 → 一个结果 =====
for data_path in DATA_PATHS:
    data_path = Path(data_path)
    long_samples = []
    total = 0

    with open(data_path, "r", encoding="utf-8") as f:
        for idx, line in tqdm(
            enumerate(f),
            desc=f"Scanning {data_path.name}"
        ):
            total += 1
            data = json.loads(line)

            messages = data.get("messages")
            if not messages:
                continue

            token_len = count_tokens_precise(messages)

            if token_len > LENGTH_THRESHOLD:
                data["_token_length"] = token_len
                data["_line_id"] = idx
                long_samples.append(data)

    # ===== 每个文件单独输出 =====
    output_file = Path(OUTPUT_DIR) / f"{data_path.stem}_over_{LENGTH_THRESHOLD}.jsonl"
    with open(output_file, "w", encoding="utf-8") as f:
        for x in long_samples:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    # ===== 每个文件单独打印结果 =====
    print("\n----------------------------")
    print(f"📄 文件: {data_path.name}")
    print(f"✅ 总样本数: {total}")
    print(f"🚨 超过 {LENGTH_THRESHOLD} token 的样本数: {len(long_samples)}")
    print(f"💾 输出文件: {output_file}")
    print("----------------------------")













