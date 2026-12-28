import time
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
import numpy as np


def build_embed_text(tokenizer, model, device):
    """
    【原样复制 + 增加计时】
    """
    def embed_text(text: str):
        """
        使用 Qwen3-Embedding 模型生成文本向量（单条文本）：
        tokenizer（左侧 padding） -> model -> last_token_pool -> L2 归一化
        """
        if not isinstance(text, str):
            text = str(text)
        texts = [text]
        # ===== 开始计时 =====
        if device.type == "cuda":
            torch.cuda.synchronize()
        start_time = time.perf_counter()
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
        if device.type == "cuda":
            torch.cuda.synchronize()
        end_time = time.perf_counter()
        # ===== 结束计时 =====
        elapsed_ms = (end_time - start_time) * 1000
        print(f"text: {text}  Embedding time: {elapsed_ms:.2f} ms")
        embedding = emb[0].detach().cpu().numpy().tolist()
        return embedding, elapsed_ms
    return embed_text


def last_token_pool(last_hidden_states: torch.Tensor,
                    attention_mask: torch.Tensor) -> torch.Tensor:
    """
    【原样复制】
    Qwen 官方推荐的 last_token_pool：
    - 如果是左 padding：直接取最后一个位置的 hidden_state
    - 否则根据 attention_mask 计算每个样本的实际长度，再取最后一个非 padding token
    """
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


if __name__ == "__main__":
    # MODEL_PATH = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_model/lwy_20260211_ZH/Qwen3-Embedding-4B_infonce_lr6e-6_ep3_10混淆工具_V1_194325/v0-20260211-194415/checkpoint-843"
    MODEL_PATH = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_model/lwy_20260304_ZH/Qwen3-Embedding-0.6B_infonce_lr6e-6_ep3_10混淆工具_V1_121247/v0-20260304-121340/checkpoint-843"
    USE_GPU_ON = True
    GPU_ID = 5
    if USE_GPU_ON and torch.cuda.is_available():
        device = torch.device(f"cuda:{GPU_ID}")
    else:
        device = torch.device("cpu")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        padding_side="left"
    )

    model = AutoModel.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
    )

    model.to(device)
    model.eval()

    embed_text = build_embed_text(tokenizer, model, device)

    # ✅ 新增：记录所有时延
    latencies_ms = []

    texts = [
        "去西湖玩几天比较合适？",
        "帮我查一下我朋友预订的黄山门票",
        "我想改签我的航班到后天下午",
        "查看我的酒店订单",
        "饿了么上订一份肯德基的汉堡，送到家",
        "上海外滩附近的办事地点",
        "北京春天适合洗车吗？",
        "巴黎的环保限行措施是什么？",
        "高德地图，调低导航提示音",
        "练习口语的英语",
        "在夸克浏览器搜索诸葛亮，然后打开应用市场，最后去卸载和平精英",
        "打开一下QQ的应用分身，再打开抖音，然后和YOYO进行语音交流",
        "查一下我已签收的包裹中有没有SF1029384756，查一下我的淘宝订单",
        "记得使用微信时打开响铃模式和震动提示，来消息时要有声音提醒。",
        "在百度网盘中打开应用锁，文件更安全，存储权限也打开下吧",
        r"""用户：帮我启用指纹识别解锁建设银行app
回复：好的
用户：把WPS的应用分身关掉""",
        r"""用户：以今天阅兵为题写一篇观后感
回复：好的
用户：以今日九三阅兵为题写一篇观后感
回复：好的
用户：以今天的阅兵为题写一篇观后感""",
        r"""用户：回拨刚才的未接来电
回复：好的
用户：手动接听一下哥哥来电
回复：好的
用户：用电信卡打电话给13685249658
回复：好的
用户：顺便把这个电话保存下来，备注安安
回复：好的
用户：再把安安电话发给妈妈。""",
        r"""用户：帮我计算一下5天有多少小时
回复：好的
用户：那5厘米有多少毫米呢""",
        r"""用户：查询2025年的日历
回复：好的
用户：看看2025年10月1日是星期几
回复：好的
用户：查询芒种节气在2025年的具体日期"""
    ]
    for t in texts:
        _, elapsed_ms = embed_text(t)
        latencies_ms.append(elapsed_ms)
    latencies_ms = np.array(latencies_ms)

    print("\n========== Latency Summary ==========")
    print(f"Average latency: {latencies_ms.mean():.2f} ms")
    # print(f"P50 latency:     {np.percentile(latencies_ms, 50):.2f} ms")
    # print(f"P95 latency:     {np.percentile(latencies_ms, 95):.2f} ms")
