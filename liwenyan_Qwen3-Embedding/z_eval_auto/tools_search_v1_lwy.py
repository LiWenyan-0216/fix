import ast
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List
import argparse
import pandas as pd
import tcvectordb
import torch
import torch.nn.functional as F
from tcvectordb.model.document import Document, HNSWSearchParams
from tcvectordb.model.enum import FieldType, IndexType, MetricType, ReadConsistency
from tcvectordb.model.index import Index, VectorIndex, FilterIndex, HNSWParams
from transformers import AutoTokenizer, AutoModel
from embedding_top_k import calculate_topk_accuracy_from_hit_df
# from collections import defaultdict
tcvectordb.debug.DebugEnable = False


def parse_args():
    parser = argparse.ArgumentParser(description="Tool Knowledge VDB Batch Runner")
    # ===== 设备 & 模型 =====
    parser.add_argument("--model_path", type=str, required=True)
    # ===== DB =====
    parser.add_argument("--is_rebuild_db", type=str, help="是否重建知识库", default="False")
    parser.add_argument("--db_name", type=str, required=True)
    parser.add_argument("--coll_name", type=str, required=True)

    # ===== KB =====
    parser.add_argument("--kb_excel_path", type=str, required=True)
    parser.add_argument("--kb_sheet_name", type=str, default="Sheet1")
    parser.add_argument("--kb_columns", type=str, required=True,
                        help="逗号分隔，如: tool_en_name,tool_description,parameters")

    # ===== Batch =====
    parser.add_argument("--batch_excel_paths", type=str, required=True,
                        help="逗号分隔的多个 Excel 路径")
    parser.add_argument("--batch_sheet_name", type=str, default="Sheet1")
    parser.add_argument("--query_column", type=str, default="user")
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--gt_tools_column", type=str, default="tools")
    parser.add_argument("--hit_position_column", type=str, default="命中位置")
    parser.add_argument("--hit_not_found", type=int, default=0)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--output_prefix", type=str, required=True)

    return parser.parse_args()


# ========= 设备选择（支持指定 GPU） =========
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


def build_embed_text(tokenizer, model, device):
    def embed_text(text: str):
        """
        使用 Qwen3-Embedding 模型生成文本向量（单条文本）：
        tokenizer（左侧 padding） -> model -> last_token_pool -> L2 归一化
        """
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
            last_hidden_state = outputs.last_hidden_state  # [1, seq_len, hidden]
            emb = last_token_pool(last_hidden_state, inputs["attention_mask"])  # [1, hidden]
            emb = F.normalize(emb, p=2, dim=-1)  # L2 归一化，配合 COSINE

        embedding = emb[0].detach().cpu().numpy().tolist()
        return embedding

    return embed_text


def last_token_pool(last_hidden_states: torch.Tensor,
                    attention_mask: torch.Tensor) -> torch.Tensor:
    """
    Qwen 官方推荐的 last_token_pool：
    - 如果是左 padding：直接取最后一个位置的 hidden_state
    - 否则根据 attention_mask 计算每个样本的实际长度，再取最后一个非 padding token
    """
    # 判断是否为左侧 padding：如果所有样本的 attention_mask 最后一位都是 1，则认为是左侧 padding
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        # 每个样本中真实 token 的数量
        sequence_lengths = attention_mask.sum(dim=1) - 1
        # 取 batch 大小，用于后面的索引
        batch_size = last_hidden_states.shape[0]
        # 对 每个样本 取它自己最后一个 非 padding token 的 hidden_state
        # [batch_size, hidden_dim]
        return last_hidden_states[
            torch.arange(batch_size, device=last_hidden_states.device),
            sequence_lengths
        ]


@dataclass
class VDBConnectionConfig:
    vdb_url: str
    vdb_user: str
    vdb_key: str


@dataclass
class DBConfig:
    db_name: str
    coll_name: str


@dataclass
class KBConfig:
    excel_path: str
    sheet_name: str
    columns: List[str]


@dataclass
class BatchConfig:
    excel_paths: list[str]  # ✅ 多个 Excel
    sheet_name: str
    query_column: str
    top_k: int
    gt_tools_column: str
    hit_position_column: str
    hit_not_found: int
    output_dir: str
    output_filename_prefix: str


class ToolKnowledgeVDB:
    def __init__(self, conn_config, db_config, kb_config, batch_config, embed_text):
        self.conn_config = conn_config
        self.db_config = db_config
        self.kb_config = kb_config
        self.batch_config = batch_config
        self.embed_text = embed_text

        self._client = tcvectordb.VectorDBClient(
            url=conn_config.vdb_url,
            username=conn_config.vdb_user,
            key=conn_config.vdb_key,
            read_consistency=ReadConsistency.EVENTUAL_CONSISTENCY,
            timeout=30
        )

    # ========= 一、构建知识库 =========
    def clear(self):
        """
        删除旧数据库（如果存在）
        """
        db_name = self.db_config.db_name

        print(f"尝试删除数据库: {db_name} (如果存在)...")
        try:
            db = self._client.database(db_name)
            if db:
                db.drop_database(db_name)
                print(f"数据库 {db_name} 已成功删除。")
        except Exception as e:
            print(f"数据库 {db_name} 不存在或删除失败，跳过。详情: {e}")

    def create_db_and_collection(self):
        """创建数据库 + collection，索引结构"""
        db_name = self.db_config.db_name
        coll_name = self.db_config.coll_name

        print(f"正在创建数据库 {db_name}...")
        db = self._client.create_database(db_name)
        print("数据库创建成功")

        print(f"正在创建 Collection {coll_name}...")
        index = Index()

        # 向量索引：维度 2560，COSINE
        index.add(
            VectorIndex(
                'vector',
                2560,
                # 1024,
                IndexType.FLAT,
                MetricType.COSINE,
                HNSWParams(m=16, efconstruction=200)
            )
        )

        # 主键 + 过滤字段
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
        print("Collection 创建成功")

    def create_collection(self):
        """创建数据库 + collection，索引结构"""
        db_name = self.db_config.db_name
        coll_name = self.db_config.coll_name

        print(f"正在连接数据库 {db_name}...")
        db = self._client.database(db_name)
        print("数据库连接成功")
        
        print(f"正在创建 Collection {coll_name}...")
        index = Index()

        # 向量索引：维度 2560，COSINE
        index.add(
            VectorIndex(
                'vector',
                2560,
                # 1024,
                IndexType.FLAT,
                MetricType.COSINE,
                HNSWParams(m=16, efconstruction=200)
            )
        )

        # 主键 + 过滤字段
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
        print("Collection 创建成功")

    def load_kb_excel(self):
        """
        从“知识库数据”表读取工具信息
        """
        cfg = self.kb_config

        print(f"从 Excel 读取知识库数据：{cfg.excel_path}，sheet={cfg.sheet_name}")
        df = pd.read_excel(cfg.excel_path, sheet_name=cfg.sheet_name)

        if len(cfg.columns) < 3:
            raise ValueError(
                f"cfg.columns 至少需要 3 列，当前为：{cfg.columns}"
            )

        missing = [col for col in cfg.columns[:3] if col not in df.columns]
        if missing:
            raise ValueError(
                f"在 sheet '{cfg.sheet_name}' 中找不到列 {missing}，"
                f"实际列名为：{list(df.columns)}"
            )

        df = df[cfg.columns[:3]]
        df = df.fillna("").astype(str)

        col_tool, col_desc, col_params = cfg.columns[:3]

        records = []
        for _, row in df.iterrows():
            records.append({
                "tool_en_name": row[col_tool],
                "tool_description": row[col_desc],
                "parameters": row[col_params],
            })

        print(f"共读取到 {len(records)} 条待写入知识库的数据")
        return records

    def upsert_kb_records(self, records, batch_size: int = 100):
        """
        写入工具知识库：
        - 使用 tool_description 作为 query_text
        - 对 query_text 做 embedding
        - 写入向量 + 各字段
        """
        db = self._client.database(self.db_config.db_name)
        coll = db.collection(self.db_config.coll_name)

        docs_batch = []
        total = 0

        for i, row in enumerate(records, start=1):
            query_text = row.get("tool_description", "") or ""

            vec = self.embed_text(query_text)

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
                print(f"已写入 {total} 条...")
                docs_batch = []

        if docs_batch:
            coll.upsert(documents=docs_batch)
            print(f"已写入 {total} 条...")

        print(f"知识库构建完成，共写入 {total} 条数据。")

    # ========= 二、单条检索 =========
    def search_one(self, query_text: str, top_k: int = 10, ef: int = 200):
        """
        单条检索：输入自然语言问题，返回 topK 工具（这里保持原始逻辑，不追加固定工具）
        """
        db = self._client.database(self.db_config.db_name)
        coll = db.collection(self.db_config.coll_name)

        print(f"\n===== 单条检索：{query_text} =====")

        # 1. embedding
        t_embed_start = time.time()
        q_vec = self.embed_text(query_text)
        t_embed_end = time.time()
        embed_latency = t_embed_end - t_embed_start

        # 2. 向量搜索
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
            print("未检索到结果。")
        else:
            for hit in hits:
                src = hit
                results.append({
                    "tool_en_name": src.get("tool_en_name", ""),
                    "score": src.get("score", 0.0)
                })

            print("检索结果：")
            print(json.dumps(results, ensure_ascii=False, indent=2))

        print(f"embedding 时延: {embed_latency:.6f} 秒")
        print(f"搜索时延: {search_latency:.6f} 秒")
        print(f"总时延: {total_latency:.6f} 秒")
        print("===== 单条检索结束 =====\n")

        return results

    # ========= 三、批量检索（按你需要的 top8+2 固定工具逻辑） =========
    def batch_search_from_excel(self):
        """
        - 读取测试 Excel（BATCH_EXCEL_PATH, BATCH_SHEET_NAME）
        - 以 BATCH_QUERY_COLUMN 作为查询列
        - 对每行做向量检索，先召回 TOP_K=8 条工具
        - 在每行结果后追加 ['control_app', 'not_supported'] 组成最终 top10
        - 输出两列：
            1) top10_tool_en_names：工具名列表字符串
            2) top10_tool_scores：与工具顺序对应的分数列表字符串
        """
        db = self._client.database(self.db_config.db_name)
        coll = db.collection(self.db_config.coll_name)

        cfg = self.batch_config

        os.makedirs(cfg.output_dir, exist_ok=True)
        output_filename = f"{cfg.output_filename_prefix}.xlsx"
        output_path = os.path.join(cfg.output_dir, output_filename)

        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:

            # ===== ✅ 仅新增这一层循环 =====
            for excel_path in cfg.excel_paths:

                print(f"从 Excel 读取测试数据：{excel_path}，sheet={cfg.sheet_name}")
                df = pd.read_excel(excel_path, sheet_name=cfg.sheet_name)

                if cfg.query_column not in df.columns:
                    raise ValueError(
                        f"在 sheet '{cfg.sheet_name}' 中找不到列 '{cfg.query_column}'，"
                        f"实际列名为：{list(df.columns)}"
                    )

                df_result = df.copy()

                # 新增两列：top10 工具名 + 对应分数
                COL_TOOLS = "top10_tool_en_names"
                COL_SCORES = "top10_tool_scores"
                df_result[COL_TOOLS] = ""
                df_result[COL_SCORES] = ""

                # 命中位置：列表
                df_result[cfg.hit_position_column] = ""

                print(
                    f"开始批量检索，使用列 '{cfg.query_column}' 作为查询文本，"
                    f"召回 TOP_K={cfg.top_k} ..."
                )

                for idx, row in df_result.iterrows():
                    query_text = str(row[cfg.query_column]).strip()
                    if not query_text or query_text.lower() == "nan":
                        # 该行查询为空则跳过
                        continue

                    # 读取 Excel 中真实工具列
                    gt_tools_raw = row.get(cfg.gt_tools_column, "")
                    try:
                        gt_tools = ast.literal_eval(gt_tools_raw) if isinstance(gt_tools_raw, str) else []
                    except Exception:
                        gt_tools = []

                    if not isinstance(gt_tools, list):
                        gt_tools = []

                    # 对 query 做 embedding
                    q_vec = self.embed_text(query_text)
                    res = coll.search(
                        vectors=[q_vec],
                        params=HNSWSearchParams(ef=200),
                        limit=cfg.top_k,
                        retrieve_vector=False
                    )

                    hits = res[0] if res and len(res) > 0 else []
                    if not hits:
                        continue

                    # 取前 TOP_K 个工具名 & 分数
                    names = []
                    scores = []
                    for hit in hits:
                        name = hit.get("tool_en_name", "").strip()
                        if not name:
                            continue
                        names.append(name)
                        scores.append(hit.get("score", 0.0))

                    if not names:
                        continue

                    names = names[:cfg.top_k]
                    scores = scores[:cfg.top_k]

                    # # # 在工具名列表末尾追加两个固定工具
                    # # names.extend(["control_app", "not_supported"])
                    # names.extend(["gui_task_create", "gui_task_terminate", "gui_task_pause", "qa_task", "memory_fast_search"])
                    # # # 对应分数追加两个固定值（你也可以改成别的值）
                    # # scores.extend([0.0, 0.0])
                    # scores.extend([0.0, 0.0, 0.0, 0.0, 0.0])

                    # ===== 计算命中位置 =====
                    hit_positions = []
                    all_hit = True
                    for tool in gt_tools:
                        if tool in names:
                            hit_positions.append(names.index(tool) + 1)
                        else:
                            all_hit = False
                            break

                    # 只有在所有 GT 工具都命中时，才取最大的命中位置
                    if all_hit and hit_positions:
                        max_hit_position = max(hit_positions)
                    else:
                        max_hit_position = cfg.hit_not_found

                    # 写结果
                    df_result.at[idx, COL_TOOLS] = "['" + "', '".join(names) + "']"
                    df_result.at[idx, COL_SCORES] = "[" + ", ".join(f"{s:.6f}" for s in scores) + "]"
                    df_result.at[idx, cfg.hit_position_column] = max_hit_position

                    if (idx + 1) % 50 == 0:
                        print(f"已处理 {idx + 1} 行 ...")

                top_k_df = calculate_topk_accuracy_from_hit_df(
                    df_result,
                    cfg.hit_position_column,
                    # cfg.top_k + 5,
                    cfg.top_k,
                    cfg.hit_not_found
                )

                # ===== ✅ 每个 Excel 写一个 sheet =====
                sheet_name = Path(excel_path).stem[:31]
                # 左侧写 df_result
                df_result.to_excel(writer, sheet_name=sheet_name, index=False, startrow=0, startcol=0)
                # 右侧写 top_k_df
                start_col = len(df_result.columns) + 2  # 中间空 2 列，好看
                top_k_df.to_excel(writer, sheet_name=sheet_name, index=False, startrow=0, startcol=start_col)


        print(f"检索完成，写入结果到：{output_path}")
        print("批量检索完成。")

    def close(self):
        self._client.close()
        print("数据库连接已关闭。")


if __name__ == "__main__":
    args = parse_args()
    # ========= 0. 设备 & 模型 =========
    USE_GPU_ON = True
    GPU_ID = 5
    # GPU_ID = 4
    device = get_device(USE_GPU_ON, GPU_ID)

    MODEL_PATH = args.model_path
    # print(MODEL_PATH)
    # print(device)
    print("正在加载 Qwen3-Embedding-4B 模型，请稍候...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        padding_side="left"
    )
    # print(tokenizer)
    # print(MODEL_PATH)
    model = AutoModel.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
    )
    # print(model)
    # print(MODEL_PATH)
    # print(device)
    model.to(device)
    model.eval()
    print(f"模型加载完成，已放置在设备：{device}")

    embed_text = build_embed_text(tokenizer, model, device)

    # ========= 1. 配置 =========
    conn_config = VDBConnectionConfig(
        vdb_url="http://10.71.132.40",
        vdb_user="root",
        vdb_key="jNFMJYbYNtka34FU1RgOHvG9vohSxv8WDVME4RdZ"
    )

    db_config = DBConfig(
        db_name=args.db_name,
        coll_name=args.coll_name
    )

    kb_config = KBConfig(
        excel_path=args.kb_excel_path,
        sheet_name=args.kb_sheet_name,
        columns=[c.strip() for c in args.kb_columns.split(",")]
    )

    batch_config = BatchConfig(
        excel_paths=[p.strip() for p in args.batch_excel_paths.split(",")],
        sheet_name=args.batch_sheet_name,
        query_column=args.query_column,
        top_k=args.top_k,
        gt_tools_column=args.gt_tools_column,
        hit_position_column=args.hit_position_column,
        hit_not_found=args.hit_not_found,
        output_dir=args.output_dir,
        output_filename_prefix=args.output_prefix
    )

    # ========= 2. 初始化 VDB =========
    vdb = ToolKnowledgeVDB(
        conn_config=conn_config,
        db_config=db_config,
        kb_config=kb_config,
        batch_config=batch_config,
        embed_text=embed_text
    )

    try:
        # ===== 1. 构建知识库（首次或需要重建时打开） =====
        if args.is_rebuild_db.strip() == "True":
            vdb.clear()
            vdb.create_db_and_collection()
            kb_records = vdb.load_kb_excel()
            vdb.upsert_kb_records(kb_records)

        # ===== 2. 单条检索示例（这里仍然可以取 top10 原始结果） =====
        vdb.search_one("把连续对话关掉1", top_k=10)

        # ===== 3. 批量检索（top8 + control_app/not_supported => top10） =====
        vdb.batch_search_from_excel()

    finally:
        vdb.close()


# import ast
# import json
# import os
# import time
# from dataclasses import dataclass
# from datetime import datetime, timezone
# from pathlib import Path
# from typing import List
# import argparse
# import pandas as pd
# import tcvectordb
# import torch
# import torch.nn.functional as F
# from tcvectordb.model.document import Document, HNSWSearchParams
# from tcvectordb.model.enum import FieldType, IndexType, MetricType, ReadConsistency
# from tcvectordb.model.index import Index, VectorIndex, FilterIndex, HNSWParams
# from transformers import AutoTokenizer, AutoModel
# from embedding_top_k import calculate_topk_accuracy_from_hit_df
# # from collections import defaultdict
# tcvectordb.debug.DebugEnable = False
# import requests
# import json
# import time


# def parse_args():
#     parser = argparse.ArgumentParser(description="Tool Knowledge VDB Batch Runner")
#     # ===== 设备 & 模型 =====
#     parser.add_argument("--model_path", type=str, required=True)
#     # ===== DB =====
#     parser.add_argument("--is_rebuild_db", type=str, help="是否重建知识库", default="False")
#     parser.add_argument("--db_name", type=str, required=True)
#     parser.add_argument("--coll_name", type=str, required=True)

#     # ===== KB =====
#     parser.add_argument("--kb_excel_path", type=str, required=True)
#     parser.add_argument("--kb_sheet_name", type=str, default="Sheet1")
#     parser.add_argument("--kb_columns", type=str, required=True,
#                         help="逗号分隔，如: tool_en_name,tool_description,parameters")

#     # ===== Batch =====
#     parser.add_argument("--batch_excel_paths", type=str, required=True,
#                         help="逗号分隔的多个 Excel 路径")
#     parser.add_argument("--batch_sheet_name", type=str, default="Sheet1")
#     parser.add_argument("--query_column", type=str, default="user")
#     parser.add_argument("--top_k", type=int, default=10)
#     parser.add_argument("--gt_tools_column", type=str, default="tools")
#     parser.add_argument("--hit_position_column", type=str, default="命中位置")
#     parser.add_argument("--hit_not_found", type=int, default=0)
#     parser.add_argument("--output_dir", type=str, required=True)
#     parser.add_argument("--output_prefix", type=str, required=True)

#     return parser.parse_args()


# # ========= 设备选择（支持指定 GPU） =========
# def get_device(use_gpu, gpu_id):
#     if use_gpu and torch.cuda.is_available():
#         num_gpu = torch.cuda.device_count()
#         if gpu_id < 0 or gpu_id >= num_gpu:
#             print(f"[警告] 指定的 GPU_ID={gpu_id} 超出当前可用 GPU 数量 {num_gpu}，自动切换到 CPU。")
#             return torch.device("cpu")
#         device = torch.device(f"cuda:{gpu_id}")
#         print(f"使用设备: {device}（总 GPU 数量: {num_gpu}）")
#         return device
#     else:
#         if use_gpu and not torch.cuda.is_available():
#             print("[警告] 设置了 USE_GPU_ON=True，但未检测到可用 GPU，自动切换到 CPU。")
#         device = torch.device("cpu")
#         print(f"使用设备: {device}")
#         return device


# def build_embed_text(tokenizer, model, device):
#     def embed_text(text: str):
#         # """
#         # 使用 Qwen3-Embedding 模型生成文本向量（单条文本）：
#         # tokenizer（左侧 padding） -> model -> last_token_pool -> L2 归一化
#         # """
#         # if not isinstance(text, str):
#         #     text = str(text)

#         # texts = [text]

#         # inputs = tokenizer(
#         #     texts,
#         #     return_tensors="pt",
#         #     truncation=True,
#         #     padding=True,
#         #     max_length=2048
#         # ).to(device)

#         # with torch.no_grad():
#         #     outputs = model(**inputs)
#         #     last_hidden_state = outputs.last_hidden_state  # [1, seq_len, hidden]
#         #     emb = last_token_pool(last_hidden_state, inputs["attention_mask"])  # [1, hidden]
#         #     emb = F.normalize(emb, p=2, dim=-1)  # L2 归一化，配合 COSINE

#         # embedding = emb[0].detach().cpu().numpy().tolist()
#         # return embedding
#         """
#         调用 qwen3-embedding 接口，获取文本向量
#         """

#         url = "http://mlplatform-model-access.test.hihonor.com/qwen3-embedding-ah/v1/embeddings"

#         headers = {
#             "Content-Type": "application/json",
#             "accessKey": "407B51A40C1468EB",
#             "ts": "1772179447564",
#             "sign": "QjE5OENEMUMyQTJFMkM5QjA2Q0ZDRUVDRDA5NUI0QUVGMTM2NEE2OERGQzI2MDc1NDk1RjJCRDk2NjU5NTYyOA=="
#         }

#         payload = {
#             "model": "qwen3-embedding",
#             "input": [text]
#         }

#         response = requests.post(
#             url=url,
#             headers=headers,
#             data=json.dumps(payload),
#             timeout=30
#         )

#         response.raise_for_status()
#         response_json = response.json()

#         embedding = response_json["data"][0]["embedding"]

#         return embedding


#     return embed_text


# def last_token_pool(last_hidden_states: torch.Tensor,
#                     attention_mask: torch.Tensor) -> torch.Tensor:
#     """
#     Qwen 官方推荐的 last_token_pool：
#     - 如果是左 padding：直接取最后一个位置的 hidden_state
#     - 否则根据 attention_mask 计算每个样本的实际长度，再取最后一个非 padding token
#     """
#     # 判断是否为左侧 padding：如果所有样本的 attention_mask 最后一位都是 1，则认为是左侧 padding
#     left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
#     if left_padding:
#         return last_hidden_states[:, -1]
#     else:
#         # 每个样本中真实 token 的数量
#         sequence_lengths = attention_mask.sum(dim=1) - 1
#         # 取 batch 大小，用于后面的索引
#         batch_size = last_hidden_states.shape[0]
#         # 对 每个样本 取它自己最后一个 非 padding token 的 hidden_state
#         # [batch_size, hidden_dim]
#         return last_hidden_states[
#             torch.arange(batch_size, device=last_hidden_states.device),
#             sequence_lengths
#         ]



# @dataclass
# class VDBConnectionConfig:
#     vdb_url: str
#     vdb_user: str
#     vdb_key: str


# @dataclass
# class DBConfig:
#     db_name: str
#     coll_name: str


# @dataclass
# class KBConfig:
#     excel_path: str
#     sheet_name: str
#     columns: List[str]


# @dataclass
# class BatchConfig:
#     excel_paths: list[str]  # ✅ 多个 Excel
#     sheet_name: str
#     query_column: str
#     top_k: int
#     gt_tools_column: str
#     hit_position_column: str
#     hit_not_found: int
#     output_dir: str
#     output_filename_prefix: str


# class ToolKnowledgeVDB:
#     def __init__(self, conn_config, db_config, kb_config, batch_config, embed_text):
#         self.conn_config = conn_config
#         self.db_config = db_config
#         self.kb_config = kb_config
#         self.batch_config = batch_config
#         self.embed_text = embed_text

#         self._client = tcvectordb.VectorDBClient(
#             url=conn_config.vdb_url,
#             username=conn_config.vdb_user,
#             key=conn_config.vdb_key,
#             read_consistency=ReadConsistency.EVENTUAL_CONSISTENCY,
#             timeout=30
#         )

#     # ========= 一、构建知识库 =========
#     def clear(self):
#         """
#         删除旧数据库（如果存在）
#         """
#         db_name = self.db_config.db_name

#         print(f"尝试删除数据库: {db_name} (如果存在)...")
#         try:
#             db = self._client.database(db_name)
#             if db:
#                 db.drop_database(db_name)
#                 print(f"数据库 {db_name} 已成功删除。")
#         except Exception as e:
#             print(f"数据库 {db_name} 不存在或删除失败，跳过。详情: {e}")

#     def create_db_and_collection(self):
#         """创建数据库 + collection，索引结构"""
#         db_name = self.db_config.db_name
#         coll_name = self.db_config.coll_name

#         print(f"正在创建数据库 {db_name}...")
#         db = self._client.create_database(db_name)
#         print("数据库创建成功")

#         print(f"正在创建 Collection {coll_name}...")
#         index = Index()

#         # 向量索引：维度 2560，COSINE
#         index.add(
#             VectorIndex(
#                 'vector',
#                 2560,
#                 IndexType.FLAT,
#                 MetricType.COSINE,
#                 HNSWParams(m=16, efconstruction=200)
#             )
#         )

#         # 主键 + 过滤字段
#         index.add(FilterIndex('id', FieldType.String, IndexType.PRIMARY_KEY))
#         index.add(FilterIndex('tool_en_name', FieldType.String, IndexType.FILTER))
#         index.add(FilterIndex('query_text', FieldType.String, IndexType.FILTER))

#         db.create_collection(
#             name=coll_name,
#             shard=3,
#             replicas=2,
#             description='工具知识库',
#             index=index,
#             embedding=None,
#             timeout=20
#         )
#         print("Collection 创建成功")

#     def create_collection(self):
#         """创建数据库 + collection，索引结构"""
#         db_name = self.db_config.db_name
#         coll_name = self.db_config.coll_name

#         print(f"正在连接数据库 {db_name}...")
#         db = self._client.database(db_name)
#         print("数据库连接成功")
        
#         print(f"正在创建 Collection {coll_name}...")
#         index = Index()

#         # 向量索引：维度 2560，COSINE
#         index.add(
#             VectorIndex(
#                 'vector',
#                 2560,
#                 IndexType.FLAT,
#                 MetricType.COSINE,
#                 HNSWParams(m=16, efconstruction=200)
#             )
#         )

#         # 主键 + 过滤字段
#         index.add(FilterIndex('id', FieldType.String, IndexType.PRIMARY_KEY))
#         index.add(FilterIndex('tool_en_name', FieldType.String, IndexType.FILTER))
#         index.add(FilterIndex('query_text', FieldType.String, IndexType.FILTER))

#         db.create_collection(
#             name=coll_name,
#             shard=3,
#             replicas=2,
#             description='工具知识库',
#             index=index,
#             embedding=None,
#             timeout=20
#         )
#         print("Collection 创建成功")

#     def load_kb_excel(self):
#         """
#         从“知识库数据”表读取工具信息
#         """
#         cfg = self.kb_config

#         print(f"从 Excel 读取知识库数据：{cfg.excel_path}，sheet={cfg.sheet_name}")
#         df = pd.read_excel(cfg.excel_path, sheet_name=cfg.sheet_name)

#         if len(cfg.columns) < 3:
#             raise ValueError(
#                 f"cfg.columns 至少需要 3 列，当前为：{cfg.columns}"
#             )

#         missing = [col for col in cfg.columns[:3] if col not in df.columns]
#         if missing:
#             raise ValueError(
#                 f"在 sheet '{cfg.sheet_name}' 中找不到列 {missing}，"
#                 f"实际列名为：{list(df.columns)}"
#             )

#         df = df[cfg.columns[:3]]
#         df = df.fillna("").astype(str)

#         col_tool, col_desc, col_params = cfg.columns[:3]

#         records = []
#         for _, row in df.iterrows():
#             records.append({
#                 "tool_en_name": row[col_tool],
#                 "tool_description": row[col_desc],
#                 "parameters": row[col_params],
#             })

#         print(f"共读取到 {len(records)} 条待写入知识库的数据")
#         return records

#     def upsert_kb_records(self, records, batch_size: int = 100):
#         """
#         写入工具知识库：
#         - 使用 tool_description 作为 query_text
#         - 对 query_text 做 embedding
#         - 写入向量 + 各字段
#         """
#         db = self._client.database(self.db_config.db_name)
#         coll = db.collection(self.db_config.coll_name)

#         docs_batch = []
#         total = 0

#         for i, row in enumerate(records, start=1):
#             query_text = row.get("tool_description", "") or ""

#             vec = self.embed_text(query_text)

#             doc = Document(
#                 id=str(i),
#                 vector=vec,
#                 tool_en_name=row.get("tool_en_name", ""),
#                 tool_description=row.get("tool_description", ""),
#                 parameters=row.get("parameters", ""),
#                 query_text=query_text,
#                 created_at=datetime.now(timezone.utc).isoformat()
#             )

#             docs_batch.append(doc)
#             total += 1

#             if len(docs_batch) >= batch_size:
#                 coll.upsert(documents=docs_batch)
#                 print(f"已写入 {total} 条...")
#                 docs_batch = []

#         if docs_batch:
#             coll.upsert(documents=docs_batch)
#             print(f"已写入 {total} 条...")

#         print(f"知识库构建完成，共写入 {total} 条数据。")

#     # ========= 二、单条检索 =========
#     def search_one(self, query_text: str, top_k: int = 10, ef: int = 200):
#         """
#         单条检索：输入自然语言问题，返回 topK 工具（这里保持原始逻辑，不追加固定工具）
#         """
#         db = self._client.database(self.db_config.db_name)
#         coll = db.collection(self.db_config.coll_name)

#         print(f"\n===== 单条检索：{query_text} =====")

#         # 1. embedding
#         t_embed_start = time.time()
#         q_vec = self.embed_text(query_text)
#         t_embed_end = time.time()
#         embed_latency = t_embed_end - t_embed_start

#         # 2. 向量搜索
#         t_search_start = time.time()
#         res = coll.search(
#             vectors=[q_vec],
#             params=HNSWSearchParams(ef=ef),
#             limit=top_k,
#             retrieve_vector=False
#         )
#         t_search_end = time.time()
#         search_latency = t_search_end - t_search_start

#         total_latency = embed_latency + search_latency

#         hits = res[0] if res and len(res) > 0 else []
#         results = []

#         if not hits:
#             print("未检索到结果。")
#         else:
#             for hit in hits:
#                 src = hit
#                 results.append({
#                     "tool_en_name": src.get("tool_en_name", ""),
#                     "score": src.get("score", 0.0)
#                 })

#             print("检索结果：")
#             print(json.dumps(results, ensure_ascii=False, indent=2))

#         print(f"embedding 时延: {embed_latency:.6f} 秒")
#         print(f"搜索时延: {search_latency:.6f} 秒")
#         print(f"总时延: {total_latency:.6f} 秒")
#         print("===== 单条检索结束 =====\n")

#         return results

#     # ========= 三、批量检索（按你需要的 top8+2 固定工具逻辑） =========
#     def batch_search_from_excel(self):
#         """
#         - 读取测试 Excel（BATCH_EXCEL_PATH, BATCH_SHEET_NAME）
#         - 以 BATCH_QUERY_COLUMN 作为查询列
#         - 对每行做向量检索，先召回 TOP_K=8 条工具
#         - 在每行结果后追加 ['control_app', 'not_supported'] 组成最终 top10
#         - 输出两列：
#             1) top10_tool_en_names：工具名列表字符串
#             2) top10_tool_scores：与工具顺序对应的分数列表字符串
#         """
#         db = self._client.database(self.db_config.db_name)
#         coll = db.collection(self.db_config.coll_name)

#         cfg = self.batch_config

#         os.makedirs(cfg.output_dir, exist_ok=True)
#         output_filename = f"{cfg.output_filename_prefix}.xlsx"
#         output_path = os.path.join(cfg.output_dir, output_filename)

#         with pd.ExcelWriter(output_path, engine="openpyxl") as writer:

#             # ===== ✅ 仅新增这一层循环 =====
#             for excel_path in cfg.excel_paths:

#                 print(f"从 Excel 读取测试数据：{excel_path}，sheet={cfg.sheet_name}")
#                 df = pd.read_excel(excel_path, sheet_name=cfg.sheet_name)

#                 if cfg.query_column not in df.columns:
#                     raise ValueError(
#                         f"在 sheet '{cfg.sheet_name}' 中找不到列 '{cfg.query_column}'，"
#                         f"实际列名为：{list(df.columns)}"
#                     )

#                 df_result = df.copy()

#                 # 新增两列：top10 工具名 + 对应分数
#                 COL_TOOLS = "top10_tool_en_names"
#                 COL_SCORES = "top10_tool_scores"
#                 df_result[COL_TOOLS] = ""
#                 df_result[COL_SCORES] = ""

#                 # 命中位置：列表
#                 df_result[cfg.hit_position_column] = ""

#                 print(
#                     f"开始批量检索，使用列 '{cfg.query_column}' 作为查询文本，"
#                     f"召回 TOP_K={cfg.top_k} ..."
#                 )

#                 for idx, row in df_result.iterrows():
#                     query_text = str(row[cfg.query_column]).strip()
#                     if not query_text or query_text.lower() == "nan":
#                         # 该行查询为空则跳过
#                         continue

#                     # 读取 Excel 中真实工具列
#                     gt_tools_raw = row.get(cfg.gt_tools_column, "")
#                     try:
#                         gt_tools = ast.literal_eval(gt_tools_raw) if isinstance(gt_tools_raw, str) else []
#                     except Exception:
#                         gt_tools = []

#                     if not isinstance(gt_tools, list):
#                         gt_tools = []

#                     # 对 query 做 embedding
#                     q_vec = self.embed_text(query_text)
#                     res = coll.search(
#                         vectors=[q_vec],
#                         params=HNSWSearchParams(ef=200),
#                         limit=cfg.top_k,
#                         retrieve_vector=False
#                     )

#                     hits = res[0] if res and len(res) > 0 else []
#                     if not hits:
#                         continue

#                     # 取前 TOP_K 个工具名 & 分数
#                     names = []
#                     scores = []
#                     for hit in hits:
#                         name = hit.get("tool_en_name", "").strip()
#                         if not name:
#                             continue
#                         names.append(name)
#                         scores.append(hit.get("score", 0.0))

#                     if not names:
#                         continue

#                     names = names[:cfg.top_k]
#                     scores = scores[:cfg.top_k]

#                     # # # 在工具名列表末尾追加两个固定工具
#                     # # names.extend(["control_app", "not_supported"])
#                     # names.extend(["gui_task_create", "gui_task_terminate", "gui_task_pause", "qa_task", "memory_fast_search"])
#                     # # # 对应分数追加两个固定值（你也可以改成别的值）
#                     # # scores.extend([0.0, 0.0])
#                     # scores.extend([0.0, 0.0, 0.0, 0.0, 0.0])

#                     # ===== 计算命中位置 =====
#                     hit_positions = []
#                     all_hit = True
#                     for tool in gt_tools:
#                         if tool in names:
#                             hit_positions.append(names.index(tool) + 1)
#                         else:
#                             all_hit = False
#                             break

#                     # 只有在所有 GT 工具都命中时，才取最大的命中位置
#                     if all_hit and hit_positions:
#                         max_hit_position = max(hit_positions)
#                     else:
#                         max_hit_position = cfg.hit_not_found

#                     # 写结果
#                     df_result.at[idx, COL_TOOLS] = "['" + "', '".join(names) + "']"
#                     df_result.at[idx, COL_SCORES] = "[" + ", ".join(f"{s:.6f}" for s in scores) + "]"
#                     df_result.at[idx, cfg.hit_position_column] = max_hit_position

#                     if (idx + 1) % 50 == 0:
#                         print(f"已处理 {idx + 1} 行 ...")

#                 top_k_df = calculate_topk_accuracy_from_hit_df(
#                     df_result,
#                     cfg.hit_position_column,
#                     # cfg.top_k + 5,
#                     cfg.top_k,
#                     cfg.hit_not_found
#                 )

#                 # ===== ✅ 每个 Excel 写一个 sheet =====
#                 sheet_name = Path(excel_path).stem[:31]
#                 # 左侧写 df_result
#                 df_result.to_excel(writer, sheet_name=sheet_name, index=False, startrow=0, startcol=0)
#                 # 右侧写 top_k_df
#                 start_col = len(df_result.columns) + 2  # 中间空 2 列，好看
#                 top_k_df.to_excel(writer, sheet_name=sheet_name, index=False, startrow=0, startcol=start_col)


#         print(f"检索完成，写入结果到：{output_path}")
#         print("批量检索完成。")

#     def close(self):
#         self._client.close()
#         print("数据库连接已关闭。")


# if __name__ == "__main__":
#     args = parse_args()
#     # ========= 0. 设备 & 模型 =========
#     USE_GPU_ON = True
#     # GPU_ID = 5
#     GPU_ID = 4
#     device = get_device(USE_GPU_ON, GPU_ID)

#     MODEL_PATH = args.model_path
#     # print(MODEL_PATH)
#     # print(device)
#     print("正在加载 Qwen3-Embedding-4B 模型，请稍候...")
#     tokenizer = AutoTokenizer.from_pretrained(
#         MODEL_PATH,
#         local_files_only=True,
#         padding_side="left"
#     )
#     # print(tokenizer)
#     # print(MODEL_PATH)
#     model = AutoModel.from_pretrained(
#         MODEL_PATH,
#         local_files_only=True,
#     )
#     # print(model)
#     # print(MODEL_PATH)
#     # print(device)
#     model.to(device)
#     model.eval()
#     print(f"模型加载完成，已放置在设备：{device}")

#     embed_text = build_embed_text(tokenizer, model, device)

#     # ========= 1. 配置 =========
#     conn_config = VDBConnectionConfig(
#         vdb_url="http://10.71.132.40",
#         vdb_user="root",
#         vdb_key="jNFMJYbYNtka34FU1RgOHvG9vohSxv8WDVME4RdZ"
#     )

#     db_config = DBConfig(
#         db_name=args.db_name,
#         coll_name=args.coll_name
#     )

#     kb_config = KBConfig(
#         excel_path=args.kb_excel_path,
#         sheet_name=args.kb_sheet_name,
#         columns=[c.strip() for c in args.kb_columns.split(",")]
#     )

#     batch_config = BatchConfig(
#         excel_paths=[p.strip() for p in args.batch_excel_paths.split(",")],
#         sheet_name=args.batch_sheet_name,
#         query_column=args.query_column,
#         top_k=args.top_k,
#         gt_tools_column=args.gt_tools_column,
#         hit_position_column=args.hit_position_column,
#         hit_not_found=args.hit_not_found,
#         output_dir=args.output_dir,
#         output_filename_prefix=args.output_prefix
#     )

#     # ========= 2. 初始化 VDB =========
#     vdb = ToolKnowledgeVDB(
#         conn_config=conn_config,
#         db_config=db_config,
#         kb_config=kb_config,
#         batch_config=batch_config,
#         embed_text=embed_text
#     )

#     try:
#         # ===== 1. 构建知识库（首次或需要重建时打开） =====
#         if args.is_rebuild_db.strip() == "True":
#             vdb.clear()
#             vdb.create_db_and_collection()
#             kb_records = vdb.load_kb_excel()
#             vdb.upsert_kb_records(kb_records)

#         # ===== 2. 单条检索示例（这里仍然可以取 top10 原始结果） =====
#         vdb.search_one("把连续对话关掉1", top_k=10)

#         # ===== 3. 批量检索（top8 + control_app/not_supported => top10） =====
#         vdb.batch_search_from_excel()

#     finally:
#         vdb.close()
