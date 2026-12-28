import logging

import json
import logging

from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from tqdm import tqdm
from typing import Union, List, Tuple, Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data._utils.worker import ManagerWatchdog

from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoModel, is_torch_npu_available
logger = logging.getLogger(__name__)
from vllm import LLM, SamplingParams
from vllm.distributed.parallel_state import destroy_model_parallel
import gc
import math
from sentence_transformers import CrossEncoder, SentenceTransformer
from vllm.inputs.data import TokensPrompt


class Qwen3Rerankervllm(CrossEncoder):
    def __init__(self, model_name_or_path, instruction="Given the user query, retrieval the relevant passages", **kwargs):
        number_of_gpu=torch.cuda.device_count()
        self.instruction = instruction
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.tokenizer.padding_side = "left"
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.suffix = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.max_length=kwargs.get('max_length', 8192)
        self.suffix_tokens = self.tokenizer.encode(self.suffix, add_special_tokens=False)
        self.true_token = self.tokenizer("yes", add_special_tokens=False).input_ids[0]
        self.false_token = self.tokenizer("no", add_special_tokens=False).input_ids[0]
        self.sampling_params = SamplingParams(temperature=0, 
            top_p=0.95, 
            max_tokens=1,
            logprobs=20, 
            allowed_token_ids=[self.true_token,self.false_token],
        )
        self.lm = LLM(model=model_name_or_path, tensor_parallel_size=number_of_gpu, max_model_len=10000, enable_prefix_caching=True, distributed_executor_backend='ray', gpu_memory_utilization=0.8)

        

    def format_instruction(self, instruction, query, doc):
        if isinstance(query, tuple):
            instruction = query[0]
            query = query[1]
        text = [
            {"role": "system", "content": "Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."},
            {"role": "user", "content": f"<Instruct>: {instruction}\n\n<Query>: {query}\n\n<Document>: {doc}"}
        ]
        return text

    def compute_scores(self, pairs, **kwargs):
        messages = [self.format_instruction(self.instruction, query, doc) for query, doc in pairs]
        messages =  self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False, enable_thinking=False
        )
        messages = [ele[:self.max_length] + self.suffix_tokens for ele in messages]
        messages = [TokensPrompt(prompt_token_ids=ele) for ele in messages]
        outputs = self.lm.generate(messages, self.sampling_params, use_tqdm=False)
        scores = []
        for i in range(len(outputs)):
            final_logits = outputs[i].outputs[0].logprobs[-1]
            token_count = len(outputs[i].outputs[0].token_ids)
            if self.true_token not in final_logits:
                true_logit = -10
            else:
                true_logit = final_logits[self.true_token].logprob
            if self.false_token not in final_logits:
                false_logit = -10
            else:
                false_logit = final_logits[self.false_token].logprob
            true_score = math.exp(true_logit)
            false_score = math.exp(false_logit)
            score = true_score / (true_score + false_score)
            scores.append(score)

        return scores

    def stop(self):
        destroy_model_parallel()


if __name__ == "__main__":
    reranker = Qwen3Rerankervllm(
        model_name_or_path="/opt/nas/p/liwenyan_Qwen3-Embedding/output_model/lwy_20260206_ZH/Qwen3-Reranker-4B_lr6e-6_ep3_原负例混淆组合_包括多任务_V1_122302/v0-20260206-122335/checkpoint-1452",
        max_length=2048,
        instruction="Given a web search query, retrieve relevant passages that answer the query",
    )
    query = "先查下NFC现在开没开，然后设个每周五下午四点开周会的提醒，接着把抖音的AI字幕打开，再把下一个待办工作关掉，最后在抖音里把飞行模式关了。"

    documents = [
        "该工具提供AI字幕功能的管理与控制功能。支持对AI字幕及通话字幕的开启与关闭、参数设置以及状态查询，并可结合指定应用进行操作。",
        "该工具提供对飞行模式功能的统一管理与控制能力。开启飞行模式后，设备将暂时停用蜂窝网络、无线数据连接等通信能力。该工具支持飞行模式的开启与关闭、参数设置以及当前状态查询，并可结合指定应用执行相关操作。",
        "用于关闭待办的工具。当用户意图涉及关闭待办事项、待办工作、待做的事情时，属于关闭待办。关闭待办业务上是关闭日历app页面。",
        "该工具提供对设备NFC功能的管理与控制能力。NFC 可用于支付、刷卡、门禁、交通出行、设备快速配对等多种日常操作。该工具支持对 NFC 功能进行开启与关闭、相关参数或使用策略的设置、当前使用状态的查询，并支持基于 NFC 执行刷卡类操作。",
        "用于创建待办的工具。当用户意图涉及创建待办事项、待办工作、待做的事情时，属于创建待办。", "用于关闭提醒的工具。",
        "用于关闭正计时的工具。用户query中有关闭秒表意图，调用此工具。此工具业务通过关闭时钟app页面闭环。",
        "用于关闭日程的工具。当用户意图涉及关闭日程、安排、计划、行程时，属于关闭日程。关闭日程业务上是关闭日历app页面。",
        "用于关闭笔记的工具。关闭笔记仅支持关闭本地笔记应用，不支持关闭具体笔记内容。",
        "本工具支持对辅助功能(旨在帮助有特殊需求或使用障碍的用户更方便地使用设备)进行操作，支持设置、查询、打开、关闭等操作。",
        "用于关闭闹钟的工具。当用户意图涉及关闭闹钟/闹铃时，属于关闭闹钟。关闭闹钟支持关闭单个/多个闹钟。",
        "该工具提供对系统多任务栏功能的管理与控制能力。多任务栏用于展示当前正在运行或可快速访问的应用窗口，支持不同任务间高效切换。该工具支持对多任务栏功能的开启与关闭、显示与使用方式的设置，以及当前状态的查询，并可结合指定应用对多任务栏的交互行为进行相关管理。",
        "用于创建日程的工具。当用户意图涉及创建日程、安排、计划、行程时，属于创建日程。", "用于打开提醒的工具。",
        "用于关闭倒计时的工具。用户query中含有关闭计时、关闭倒计时、关闭计时器的意图时，属于关闭倒计时",
        "提供飞机出行及机票相关的查询、购买、改签、值机、退票、安检预约、临时乘机和机票监控等业务服务，并返回相应的业务处理结果或信息。",
        "本工具用于管理设备的降噪模式，优化不同环境下的听音体验。通过音频处理技术，可降低背景噪音，提升音乐、通话等内容的清晰度。同时提供透传模式，便于感知环境声音；以及正常模式，关闭降噪与透传功能。支持对降噪模式的开关、参数设置和状态查询。",
        "用于创建提醒的工具。1.当用户意图涉及提醒我、叫我、喊我时，属于创建提醒。2.用户query中只有时间，没有动作，默认创建提醒。业务判断返回使用创建闹钟、创建日程、创建计时器这三个工具其中之一",
        "用于取消待办的工具。当用户意图涉及取消待办事项、待办工作、待做的事情时，属于取消待办。",
        "该工具用于管理与维护用户的通勤信息，支持记录、调整和查询日常通勤相关数据。用户可设置常用路线、时间及提醒策略，以获得个性化的出行服务。工具支持开启、关闭、参数设置及状态查询功能。"
    ]
    pairs = [(query, doc) for doc in documents]
    scores = reranker.compute_scores(pairs)
    for doc, score in sorted(zip(documents, scores), key=lambda x: x[1], reverse=True):
        print(score, doc)
    reranker.stop()
