import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import tcvectordb
import torch
import torch.nn.functional as F
from tcvectordb.model.document import Document, HNSWSearchParams
from tcvectordb.model.enum import FieldType, IndexType, MetricType, ReadConsistency
from tcvectordb.model.index import Index, VectorIndex, FilterIndex, HNSWParams
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

tcvectordb.debug.DebugEnable = False


# ==================== 配置区域 ====================
# 向量数据库配置
VDB_URL = "http://10.71.132.40"
VDB_USER = "root"
VDB_KEY = "jNFMJYbYNtka34FU1RgOHvG9vohSxv8WDVME4RdZ"
# GPU ID (如果使用CPU则设为-1)
# GPU_ID = 6
GPU_ID = 0
# Top K
# TOP_K = 20
TOP_K = 20
# 数据库和集合名称
DB_NAME="tool_knowledge_260626"
COLL_NAME = "tool_knowledge_coll_humantest_4B_2"


# Embedding 模型路径
# EMB_MODEL_PATH = r"/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_model/lwy_20260728_ZH_AgentVLM344tools_Skills60tools_V10/Qwen3-Embedding-4B-AgentVLM344tools_Skills60tools_V10_001229/v0-20260728-001332/checkpoint-1734"
EMB_MODEL_PATH = r"/opt/nas/s/cloud-llm/lwy/models/models/Qwen3-Embedding-0.6B"
# Reranker 模型路径
# RERANK_MODEL_PATH = "/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_model/lwy_20260728_ZH_AgentVLM344tools_Skills60tools_V10/Qwen3-Reranker-4B-AgentVLM344tools_Skills60tools_V10_001247/v0-20260728-001330/checkpoint-3465"
RERANK_MODEL_PATH = r"/opt/nas/s/cloud-llm/lwy/models/models/Qwen3-Reranker-0.6B"

# 知识库配置（用于重建/确认数据已存在）
# KB_EXCEL_PATH = "/opt/nas/p/liwenyan_Qwen3-Embedding/data/260707_新增两工具/67月全量工具_工具定义_V3_260706_新加两工具_tool_en_name.xlsx"
KB_EXCEL_PATH = "/opt/nas/s/cloud-llm/lwy/0_treegrpo/data/260909/emb_rerank/67月全量工具_工具定义_V3_260706_新加两工具_tool_en_name_前20.xlsx"
KB_SHEET_NAME = "Sheet1"
KB_COLUMNS = "tool_en_name,tool_description,parameters"
# 输出 JSONL 路径
# OUTPUT_JSONL_PATH = "/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_model/lwy_20260728_ZH_AgentVLM344tools_Skills60tools_V10/Qwen3-Embedding-4B-AgentVLM344tools_Skills60tools_V10_001229/v0-20260728-001332/人工测试结果_260729_emb_rerank.jsonl"
OUTPUT_JSONL_PATH = "/opt/nas/s/cloud-llm/lwy/0_treegrpo/data/260909/emb_rerank/人工测试结果_260909_emb_rerank_20doc_batch1.jsonl"
# 向量维度
# VECTOR_LEN = 2560
VECTOR_LEN = 1024

# 日志配置
LOG_DIR = "/opt/nas/s/cloud-llm/lwy/0_treegrpo/data/260909/emb_rerank/20doc_batch1/"

# Reranker 配置
# RERANK_BATCH_SIZE = 16
RERANK_BATCH_SIZE = 1
RERANK_MAX_LENGTH = 2048
RERANK_INSTRUCTION = "Given the user request and the tool's functional description, determine whether the tool can accomplish the user's request."

# 全局 KB 缓存（tool_en_name -> tool_description）
KB_CACHE = {}

def setup_logging():
    """配置日志系统"""
    os.makedirs(LOG_DIR, exist_ok=True)
    log_filename = os.path.join(LOG_DIR, f"search_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # 文件处理器
    file_handler = logging.FileHandler(log_filename, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(message)s')
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    return logger


def get_device(use_gpu, gpu_id):
    if use_gpu and torch.cuda.is_available():
        num_gpu = torch.cuda.device_count()
        if gpu_id < 0 or gpu_id >= num_gpu:
            print(f"[警告] 指定的 GPU_ID={gpu_id} 超出当前可用 GPU 数量 {num_gpu}，自动切换到 CPU。")
            return torch.device("cpu")
        device = torch.device(f"cuda:{gpu_id}")
        print(f"使用设备: {device}（总 GPU 数量: {num_gpu}）")
        return device
    else:
        if use_gpu and not torch.cuda.is_available():
            print("[警告] 设置了 USE_GPU_ON=True，但未检测到可用 GPU，自动切换到 CPU。")
        device = torch.device("cpu")
        print(f"使用设备: {device}")
        return device


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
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
    def embed_text(text: str):
        if not isinstance(text, str):
            text = str(text)
        texts = [text]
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
        embedding = emb[0].detach().cpu().numpy().tolist()
        return embedding
    return embed_text


def create_fresh_collection(vdb_client, db_name, coll_name, logger):
    """每次启动都删除旧 Collection 并重建，确保干净状态"""
    logger.info(f"正在连接数据库 {db_name}...")
    try:
        db = vdb_client.database(db_name)
        logger.info("数据库连接成功")
    except Exception:
        logger.info(f"数据库 {db_name} 不存在，正在创建...")
        db = vdb_client.create_database(db_name)
        logger.info("数据库创建成功")

    # 删除旧的 Collection（如果存在）
    try:
        db.drop_collection(coll_name)
        logger.info(f"已删除旧的 Collection: {coll_name}")
    except Exception:
        logger.info(f"Collection {coll_name} 不存在，跳过删除")

    # 创建新的 Collection
    logger.info(f"正在创建 Collection {coll_name}...")
    index = Index()
    index.add(
        VectorIndex(
            'vector',
            VECTOR_LEN,
            IndexType.FLAT,
            MetricType.COSINE,
            HNSWParams(m=16, efconstruction=200)
        )
    )
    index.add(FilterIndex('id', FieldType.String, IndexType.PRIMARY_KEY))
    index.add(FilterIndex('tool_en_name', FieldType.String, IndexType.FILTER))
    index.add(FilterIndex('query_text', FieldType.String, IndexType.FILTER))

    db.create_collection(
        name=coll_name,
        shard=3,
        replicas=2,
        description='工具知识库',
        index=index,
        embedding=None,
        timeout=20
    )
    logger.info("Collection 创建成功")

    coll = db.collection(coll_name)
    logger.info("等待 Collection Leader 就绪（10秒）...")
    time.sleep(10)
    return coll


def load_kb_to_vdb(vdb_client, db_name, coll_name, kb_excel_path, kb_sheet_name, kb_columns, embed_text, logger):
    """从Excel加载知识库数据到向量数据库"""
    logger.info(f"从 Excel 读取知识库数据：{kb_excel_path}，sheet={kb_sheet_name}")
    df = pd.read_excel(kb_excel_path, sheet_name=kb_sheet_name)

    columns = [c.strip() for c in kb_columns.split(",")]
    check_cols = columns[:3]
    missing = [col for col in check_cols if col not in df.columns]
    if missing:
        raise ValueError(f"在 sheet '{kb_sheet_name}' 中找不到列 {missing}，实际列名为：{list(df.columns)}")

    df = df[columns]
    df = df.fillna("").astype(str)

    col_tool = columns[0]
    col_desc = columns[1] if len(columns) >= 2 else None
    col_params = columns[2] if len(columns) >= 3 else None

    records = []
    for _, row in df.iterrows():
        records.append({
            "tool_en_name": row[col_tool],
            "tool_description": row[col_desc] if col_desc else "",
            "parameters": row[col_params] if col_params else "",
        })

    logger.info(f"共读取到 {len(records)} 条待写入知识库的数据")

    # 写入向量数据库
    db = vdb_client.database(db_name)
    coll = db.collection(coll_name)

    docs_batch = []
    total = 0
    batch_size = 100

    for i, row in enumerate(records, start=1):
        query_text = row.get("tool_description", "") or ""
        vec = embed_text(query_text)
        doc = Document(
            id=str(i),
            vector=vec,
            tool_en_name=row.get("tool_en_name", ""),
            tool_description=row.get("tool_description", ""),
            parameters=row.get("parameters", ""),
            query_text=query_text,
            created_at=datetime.now(timezone.utc).isoformat()
        )
        docs_batch.append(doc)
        total += 1

        if len(docs_batch) >= batch_size:
            coll.upsert(documents=docs_batch)
            logger.info(f"已写入 {total} 条...")
            docs_batch = []

    if docs_batch:
        coll.upsert(documents=docs_batch)
        logger.info(f"已写入 {total} 条...")

    logger.info(f"知识库构建完成，共写入 {total} 条数据。")


def search_query(embed_text, coll, query_text, top_k=10, ef=200, logger=None):
    """执行单次查询"""
    if logger:
        logger.info(f"\n===== 检索查询: {query_text} =====")
    else:
        print(f"\n===== 检索查询: {query_text} =====")

    # Embedding
    t_embed_start = time.time()
    q_vec = embed_text(query_text)
    t_embed_end = time.time()
    embed_latency = t_embed_end - t_embed_start

    # 向量搜索
    t_search_start = time.time()
    res = coll.search(
        vectors=[q_vec],
        params=HNSWSearchParams(ef=ef),
        limit=top_k,
        retrieve_vector=False
    )
    t_search_end = time.time()
    search_latency = t_search_end - t_search_start

    total_latency = embed_latency + search_latency

    hits = res[0] if res and len(res) > 0 else []
    results = []

    if not hits:
        msg = "未检索到结果。"
        if logger:
            logger.info(msg)
        else:
            print(msg)
    else:
        # 从 hits 中提取结果（保留 tool_description 用于 rerank）
        for hit in hits:
            src = hit
            results.append({
                "tool_en_name": src.get("tool_en_name", ""),
                "tool_description": src.get("tool_description", ""),
                "score": src.get("score", 0.0)
            })

        msg = "Embedding 检索结果："
        if logger:
            logger.info(msg)
        else:
            print(msg)
        for i, r in enumerate(results, 1):
            msg = f"  {i}. {r['tool_en_name']} (score: {r['score']})"
            if logger:
                logger.info(msg)
            else:
                print(msg)

    msg = f"Embedding 时延: {embed_latency:.6f} 秒"
    if logger:
        logger.info(msg)
    else:
        print(msg)
    msg = f"搜索时延: {search_latency:.6f} 秒"
    if logger:
        logger.info(msg)
    else:
        print(msg)
    msg = f"总时延: {total_latency:.6f} 秒"
    if logger:
        logger.info(msg)
    else:
        print(msg)
    msg = "===== 检索结束 =====\n"
    if logger:
        logger.info(msg)
    else:
        print(msg)

    return results


def save_result_to_jsonl(query, embed_results, rerank_results, output_path, logger=None):
    """增量保存结果到 JSONL 文件（embedding 和 rerank 分开保存，各自降序排序）"""
    # embedding 结果按 score 降序排序，去掉 tool_description
    sorted_embed = []
    for r in sorted(embed_results, key=lambda x: x["score"], reverse=True):
        sorted_embed.append({
            "tool_en_name": r["tool_en_name"],
            "score": r["score"]
        })

    # rerank 结果按 rerank_score 降序排序
    sorted_rerank = sorted(rerank_results, key=lambda x: x["rerank_score"], reverse=True)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query": query,
        "embedding_results": sorted_embed,
        "reranked_results": sorted_rerank
    }

    # 确保目录存在
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    with open(output_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    if logger:
        logger.info(f"结果已保存到: {output_path}")
    else:
        print(f"结果已保存到: {output_path}")


# ======================================================
# Qwen3 Reranker（单条版本，去掉分布式）
# ======================================================
class Qwen3Reranker:
    def __init__(
        self,
        model_name_or_path: str,
        max_length: int = 2048,
        instruction=None,
        device=None,
    ) -> None:
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True, padding_side='left')

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        self.lm = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            attn_implementation="flash_attention_2"
        ).to(self.device).eval()

        # yes / no 对应的 token id
        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")

        # system + user prompt 前缀
        self.prefix = (
            "<|im_start|>system\n"
            "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
            "Note that the answer can only be \"yes\" or \"no\"."
            "<|im_end|>\n<|im_start|>user\n"
        )
        # assistant prompt 后缀
        self.suffix = (
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<think>\n\n</think>\n\n"
        )

        # 编码 prefix 和 suffix
        self.prefix_tokens = self.tokenizer.encode(self.prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(self.suffix, add_special_tokens=False)

        # instruction 设置
        self.instruction = instruction
        if self.instruction is None:
            self.instruction = "Given the user query, retrieval the relevant passages"

    def format_instruction(self, instruction, query, doc):
        if instruction is None:
            instruction = self.instruction
        output = "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(
            instruction=instruction, query=query, doc=doc
        )
        return output

    def process_inputs(self, pairs):
        out = self.tokenizer(
            pairs, padding=False, truncation='longest_first',
            return_attention_mask=False, max_length=self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        )
        for i, ele in enumerate(out['input_ids']):
            out['input_ids'][i] = self.prefix_tokens + ele + self.suffix_tokens
        out = self.tokenizer.pad(out, padding=True, return_tensors="pt", max_length=self.max_length)
        for key in out:
            out[key] = out[key].to(self.lm.device)
        return out

    @torch.no_grad()
    def compute_logits(self, inputs, **kwargs):
        batch_scores = self.lm(**inputs).logits[:, -1, :]
        true_vector = batch_scores[:, self.token_true_id]
        false_vector = batch_scores[:, self.token_false_id]
        batch_scores = torch.stack([false_vector, true_vector], dim=1)
        batch_scores = torch.nn.functional.log_softmax(batch_scores, dim=1)
        scores = batch_scores[:, 1].exp().tolist()
        return scores

    def compute_scores(self, pairs, instruction=None, **kwargs):
        pairs = [self.format_instruction(instruction, query, doc) for query, doc in pairs]
        inputs = self.process_inputs(pairs)
        scores = self.compute_logits(inputs)
        return scores


def do_rerank(reranker, query, embed_results, top_k=10, instruction=None, logger=None):
    """对 embedding 检索结果进行 rerank

    Args:
        reranker: Qwen3Reranker 实例
        query: 查询文本
        embed_results: embedding 检索结果列表，每个元素包含 tool_en_name, tool_description, score
        top_k: 返回前 top_k 个结果
        instruction: reranker 使用的 instruction
        logger: 日志记录器

    Returns:
        rerank 后的结果列表
    """
    if not embed_results:
        return embed_results

    # 构造 reranker 输入: (query, tool_description) pairs
    pairs = [(query, r.get("tool_description", "")) for r in embed_results]

    # 批量计算分数
    scores = []
    for i in range(0, len(pairs), RERANK_BATCH_SIZE):
        scores.extend(reranker.compute_scores(pairs[i:i + RERANK_BATCH_SIZE], instruction))

    # 构造 rerank 结果列表（只保留 name 和 rerank_score）
    rerank_list = []
    for r, s in zip(embed_results, scores):
        rerank_list.append({
            "tool_en_name": r.get("tool_en_name", ""),
            "rerank_score": float(s)
        })

    # 根据 rerank 分数降序排序
    ranked = sorted(rerank_list, key=lambda x: x["rerank_score"], reverse=True)

    # 取 top_k
    ranked = ranked[:top_k]

    if logger:
        logger.info("Rerank 结果：")
        for i, r in enumerate(ranked, 1):
            logger.info(f"  {i}. {r['tool_en_name']} (rerank_score: {r['rerank_score']})")
    else:
        print("Rerank 结果：")
        for i, r in enumerate(ranked, 1):
            print(f"  {i}. {r['tool_en_name']} (rerank_score: {r['rerank_score']})")

    return ranked


def main():
    # 初始化日志
    logger = setup_logging()

    # 初始化设备
    USE_GPU_ON = True
    device = get_device(USE_GPU_ON, GPU_ID)

    # ========== 加载 Embedding 模型 ==========
    logger.info("正在加载 Qwen3-Embedding 模型，请稍候...")
    emb_tokenizer = AutoTokenizer.from_pretrained(
        EMB_MODEL_PATH,
        local_files_only=True,
        padding_side="left"
    )
    emb_model = AutoModel.from_pretrained(
        EMB_MODEL_PATH,
        local_files_only=True,
    )
    emb_model.to(device)
    emb_model.eval()
    logger.info(f"Embedding 模型加载完成，已放置在设备：{device}")

    embed_text = build_embed_text(emb_tokenizer, emb_model, device)

    # ========== 加载 Reranker 模型 ==========
    logger.info("正在加载 Qwen3-Reranker 模型，请稍候...")
    reranker = Qwen3Reranker(
        model_name_or_path=RERANK_MODEL_PATH,
        max_length=RERANK_MAX_LENGTH,
        instruction=RERANK_INSTRUCTION,
        device=device,
    )
    logger.info(f"Reranker 模型加载完成")

    # 初始化向量数据库客户端
    client = tcvectordb.VectorDBClient(
        url=VDB_URL,
        username=VDB_USER,
        key=VDB_KEY,
        read_consistency=ReadConsistency.EVENTUAL_CONSISTENCY,
        timeout=30
    )

    # 每次启动都重建 Collection，确保干净状态
    coll = create_fresh_collection(client, DB_NAME, COLL_NAME, logger)

    # 从 Excel 加载知识库数据
    logger.info("正在从 Excel 加载知识库数据...")
    load_kb_to_vdb(client, DB_NAME, COLL_NAME, KB_EXCEL_PATH, KB_SHEET_NAME, KB_COLUMNS, embed_text, logger)
    logger.info("等待数据同步（10秒）...")
    time.sleep(10)

    # 手动输入查询循环
    logger.info("\n" + "=" * 60)
    logger.info("欢迎使用工具知识检索系统（Embedding + Rerank）！")
    logger.info("输入查询语句后按回车进行搜索，输入 'quit' 或 'exit' 退出")
    logger.info("=" * 60)

    while True:
        try:
            query = input("\n请输入查询: ").strip()
            if not query:
                continue
            if query.lower() in ['quit', 'exit']:
                logger.info("再见！")
                break

            # Step 1: Embedding 检索
            embed_results = search_query(embed_text, coll, query, TOP_K, logger=logger)

            # Step 2: Rerank
            if embed_results:
                rerank_results = do_rerank(reranker, query, embed_results, TOP_K, RERANK_INSTRUCTION, logger=logger)
            else:
                rerank_results = []

            # 保存结果到 JSONL
            save_result_to_jsonl(query, embed_results, rerank_results, OUTPUT_JSONL_PATH, logger=logger)

        except KeyboardInterrupt:
            logger.info("\n\n检测到中断信号，退出程序。")
            break
        except EOFError:
            logger.info("\n\n输入流结束，退出程序。")
            break
        except Exception as e:
            logger.error(f"发生错误: {e}")

    # 退出时删除 Collection，保留数据库
    try:
        logger.info(f"正在删除 Collection: {COLL_NAME}...")
        db = client.database(DB_NAME)
        db.drop_collection(COLL_NAME)
        logger.info(f"Collection {COLL_NAME} 已删除")
    except Exception as e:
        logger.error(f"删除 Collection 失败: {e}")

    # 关闭连接
    client.close()
    logger.info("数据库连接已关闭。")


if __name__ == "__main__":
    main()
