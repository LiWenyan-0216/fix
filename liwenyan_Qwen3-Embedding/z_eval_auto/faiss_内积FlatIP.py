import json
import time
import os
from datetime import datetime, timezone
import pandas as pd
import torch
import torch.nn.functional as F
import faiss
import numpy as np
from transformers import AutoTokenizer, AutoModel
import ast
from collections import defaultdict

USE_GPU_ON = True
GPU_ID = 5


def get_device():
    if USE_GPU_ON and torch.cuda.is_available():
        num_gpu = torch.cuda.device_count()
        if GPU_ID < 0 or GPU_ID >= num_gpu:
            print(f"[警告] 指定的 GPU_ID={GPU_ID} 超出当前可用 GPU 数量 {num_gpu}，自动切换到 CPU。")
            return torch.device("cpu")
        device = torch.device(f"cuda:{GPU_ID}")
        print(f"使用设备: {device}（总 GPU 数量: {num_gpu}）")
        return device
    else:
        if USE_GPU_ON and not torch.cuda.is_available():
            print("[警告] 设置了 USE_GPU_ON=True，但未检测到可用 GPU，自动切换到 CPU。")
        device = torch.device("cpu")
        print(f"使用设备: {device}")
        return device


device = get_device()

# Embedding相关函数
def last_token_pool(last_hidden_states: torch.Tensor,
                    attention_mask: torch.Tensor) -> torch.Tensor:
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


def embed_text(text: str):
    if not isinstance(text, str):
        text = str(text)

    inputs = tokenizer(
        [text],
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        emb = last_token_pool(outputs.last_hidden_state, inputs["attention_mask"])
        emb = F.normalize(emb, p=2, dim=-1)

    return emb[0].cpu().numpy().astype("float32")


# FAISS工具知识库
class ToolKnowledgeFAISS:

    def __init__(self, dim=2560):
        self.dim = dim
        # 内积
        self.index = faiss.IndexFlatIP(dim)
        self.metadatas = []
        self.built = False

        # FAISS配置
        self.db_name = DB_NAME
        self.db_dir = FAISS_DB_DIR
        self.index_path = FAISS_INDEX_PATH
        self.meta_path = FAISS_META_PATH
        self.config_path = FAISS_CONFIG_PATH

    # 加载已有 FAISS 库 
    def load_if_exists(self):
        if not os.path.exists(self.index_path):
            return False

        print(f"加载已有 FAISS 库：{self.db_name}")

        self.index = faiss.read_index(self.index_path)

        with open(self.meta_path, "r", encoding="utf-8") as f:
            self.metadatas = json.load(f)

        with open(self.config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        assert cfg["dim"] == self.dim, "FAISS 向量维度不匹配"

        self.built = True
        print(f"✅ FAISS 库加载完成，共 {self.index.ntotal} 条")
        return True

    # ========= 构建知识库 =========
    def build_from_excel(self, excel_path, sheet_name, columns):
        print(f"从 Excel 构建 FAISS 知识库：{excel_path}")
        df = pd.read_excel(excel_path, sheet_name=sheet_name)

        df = df[columns].fillna("").astype(str)

        vectors = []
        for i, row in df.iterrows():
            vec = embed_text(row["tool_description"])
            vectors.append(vec)
            self.metadatas.append({
                "tool_en_name": row["tool_en_name"],
                "tool_description": row["tool_description"],
                "parameters": row.get("parameters", "")
            })

            if (i + 1) % 50 == 0:
                print(f"已处理 {i + 1} 条")

        xb = np.stack(vectors)
        self.index.add(xb)
        self.built = True
        print(f"FAISS 知识库构建完成，共 {self.index.ntotal} 条")

        os.makedirs(self.db_dir, exist_ok=True)

        faiss.write_index(self.index, self.index_path)

        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.metadatas, f, ensure_ascii=False, indent=2)

        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump({
                "dim": self.dim,
                "count": len(self.metadatas),
                "build_time": datetime.now().isoformat()
            }, f, indent=2)

    # ========= 单条检索 =========
    def search_one(self, query_text: str, top_k=10):
        assert self.built

        print(f"\n===== FAISS 单条检索：{query_text} =====")
        q = np.expand_dims(embed_text(query_text), axis=0)

        scores, ids = self.index.search(q, top_k)

        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:
                continue
            results.append({
                "tool_en_name": self.metadatas[idx]["tool_en_name"],
                "score": float(score)
            })

        print(json.dumps(results, ensure_ascii=False, indent=2))
        print("===== 检索结束 =====\n")
        return results

    # ========= 批量检索 =========
    def batch_search_from_excel(self):
        assert self.built

        df = pd.read_excel(BATCH_EXCEL_PATH, sheet_name=BATCH_SHEET_NAME)
        df_result = df.copy()

        df_result["top10_tool_en_names"] = ""
        df_result["top10_tool_scores"] = ""
        df_result[HIT_POSITION_COLUMN] = ""

        for idx, row in df_result.iterrows():
            query_text = str(row[BATCH_QUERY_COLUMN]).strip()
            if not query_text or query_text.lower() == "nan":
                continue

            try:
                gt_tools = ast.literal_eval(row.get(GT_TOOLS_COLUMN, "[]"))
            except Exception:
                gt_tools = []

            q = np.expand_dims(embed_text(query_text), axis=0)
            scores, ids = self.index.search(q, TOP_K)

            names, score_list = [], []
            for s, i in zip(scores[0], ids[0]):
                if i == -1:
                    continue
                names.append(self.metadatas[i]["tool_en_name"])
                score_list.append(float(s))

            hit_positions = []
            all_hit = True
            for tool in gt_tools:
                if tool in names:
                    hit_positions.append(names.index(tool) + 1)
                else:
                    all_hit = False
                    break

            max_hit = max(hit_positions) if all_hit and hit_positions else HIT_NOT_FOUND

            df_result.at[idx, "top10_tool_en_names"] = str(names)
            df_result.at[idx, "top10_tool_scores"] = str([round(s, 6) for s in score_list])
            df_result.at[idx, HIT_POSITION_COLUMN] = max_hit

            if (idx + 1) % 50 == 0:
                print(f"已处理 {idx + 1} 行")

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(
            OUTPUT_DIR,
            f"{OUTPUT_FILENAME_PREFIX}_faiss_{ts}.xlsx"
        )
        df_result.to_excel(out_path, index=False)
        print(f"FAISS 批量检索完成，输出：{out_path}")


###########################################
# ========= 模型加载 =========
###########################################
#MODEL_PATH = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_model/lwy_20260121_ZH/Qwen3-Embedding-4B_infonce_lr6e-6_ep5_8垂域多任务多轮_224221/v0-20260121-224307/checkpoint-1155"
MODEL_PATH = '/opt/nas/p/liwenyan_Qwen3-Embedding/output_model/lwy_20260125_ZH/Qwen3-Embedding-4B_infonce_lr6e-6_ep3_8垂域多任务多轮_175916/v0-20260125-175939/checkpoint-762'
print("正在加载 Qwen3-Embedding-4B 模型...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
    padding_side="left"
)
model = AutoModel.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)
model.to(device)
model.eval()
print("模型加载完成")

###########################################
# ========= 配置区域 =========
###########################################
KB_EXCEL_PATH = "/opt/nas/p/liwenyan_Qwen3-Embedding/data/260122/embedding_retrieval_api_v5.xlsx"
KB_SHEET_NAME = "Sheet1"
KB_COLUMNS = ["tool_en_name", "tool_description", "parameters"]

BATCH_EXCEL_PATH = "/opt/nas/p/wzl/工具召回/date/测试集v5-单轮.xlsx"
BATCH_SHEET_NAME = "Sheet1"
BATCH_QUERY_COLUMN = "user"
TOP_K = 20

GT_TOOLS_COLUMN = "tools"
HIT_POSITION_COLUMN = "命中位置"
HIT_NOT_FOUND = 0

OUTPUT_DIR = "/opt/nas/p/wzl/工具召回/date"
OUTPUT_FILENAME_PREFIX = "测试集v5-单轮_new模型"

###########################################
# ========= FAISS 可复用配置 =========
###########################################
DB_NAME = "tool_knowledge_260112_wzl"
FAISS_BASE_DIR = "/opt/nas/p/wzl/工具召回/faiss_db"
FAISS_DB_DIR = os.path.join(FAISS_BASE_DIR, DB_NAME)

FAISS_INDEX_PATH = os.path.join(FAISS_DB_DIR, "index.faiss")
FAISS_META_PATH = os.path.join(FAISS_DB_DIR, "metadata.json")
FAISS_CONFIG_PATH = os.path.join(FAISS_DB_DIR, "config.json")

###########################################
# ========= 主程序 =========
###########################################
if __name__ == "__main__":
    faiss_kb = ToolKnowledgeFAISS(dim=2560)

    if not faiss_kb.load_if_exists():
        faiss_kb.build_from_excel(
            KB_EXCEL_PATH,
            KB_SHEET_NAME,
            KB_COLUMNS
        )
    # 单条检索
    faiss_kb.search_one("把连续对话关掉1", top_k=10)

    # 批量检索
    faiss_kb.batch_search_from_excel()
