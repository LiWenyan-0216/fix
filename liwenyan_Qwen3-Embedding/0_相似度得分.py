import torch
import torch.nn.functional as F
import pandas as pd
from transformers import AutoTokenizer, AutoModel

GPU_ID = 0
INPUT_EXCEL = r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/260630/7月_6月_工具定义_差异.xlsx"
SHEET_NAME = "工具名相同描述不同"

# MODEL_PATH = r"/opt/nas/p/liwenyan_Qwen3-Embedding/models/Qwen3-Embedding-4B"
# OUTPUT_EXCEL = r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/260630/7月_6月_工具定义_差异_相似度_emb未训练.xlsx"
MODEL_PATH = r"/opt/nas/s/cloud-llm/lwy/Embedding_Reranker/output_model/lwy_20260626_ZH_AgentVLM324tools_Skills60tools_V4/Qwen3-Embedding-4B-AgentVLM324tools_Skills60tools_V4_220043/v0-20260626-220132/checkpoint-1527"
OUTPUT_EXCEL = r"/opt/nas/p/liwenyan_Qwen3-Embedding/data/260630/7月_6月_工具定义_差异_相似度_emb训练后.xlsx"


def get_query_similarity(query1, query2, tokenizer, model, device):
    """计算两个 Query 的 cosine 相似度"""
    inputs = tokenizer(
        [query1, query2],
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=2048,
    ).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        left_padding = (inputs["attention_mask"][:, -1].sum() == inputs["attention_mask"].shape[0])
        if left_padding:
            embs = outputs.last_hidden_state[:, -1]
        else:
            seq_lens = inputs["attention_mask"].sum(dim=1) - 1
            embs = outputs.last_hidden_state[torch.arange(2, device=device), seq_lens]
        embs = F.normalize(embs, p=2, dim=-1)
    return (embs[0] @ embs[1]).item()


if __name__ == "__main__":
    device = torch.device(f"cuda:{GPU_ID}" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, padding_side="left")
    model = AutoModel.from_pretrained(MODEL_PATH, local_files_only=True)
    model.to(device).eval()

    df = pd.read_excel(INPUT_EXCEL, sheet_name=SHEET_NAME)
    scores = []
    for idx, row in df.iterrows():
        v1 = str(row["value1"]) if pd.notna(row["value1"]) else ""
        v2 = str(row["value2"]) if pd.notna(row["value2"]) else ""
        if v1 and v2:
            score = get_query_similarity(v1, v2, tokenizer, model, device)
        else:
            score = None
        scores.append(score)
        print(f"[{idx+1}/{len(df)}] {row['key1']}: {score}")

    df["相似度"] = scores
    df.to_excel(OUTPUT_EXCEL, index=False)
    print(f"Done. Output: {OUTPUT_EXCEL}")
