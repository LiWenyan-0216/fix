import logging
from typing import Dict, Optional, List
import os

import json
import logging
import os
import queue
import sys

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


class Qwen3Reranker:
    def __init__(
        self,
        model_name_or_path: str,
        max_length: int = 4096,
        instruction=None,
        attn_type='causal',
    ) -> None:
        n_gpu = torch.cuda.device_count()
        self.max_length=max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True, padding_side='left')
        self.lm = AutoModelForCausalLM.from_pretrained(model_name_or_path, trust_remote_code=True, torch_dtype=torch.float16, attn_implementation="flash_attention_2").cuda().eval()
        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")

        self.prefix = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
        self.suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

        self.prefix_tokens = self.tokenizer.encode(self.prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(self.suffix, add_special_tokens=False)
        self.instruction = instruction
        if self.instruction is None:
            self.instruction = "Given the user query, retrieval the relevant passages"

    def format_instruction(self, instruction, query, doc):
        if instruction is None:
            instruction = self.instruction
        output = "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(instruction=instruction,query=query, doc=doc)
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

    def compute_scores(
        self,
        pairs,
        instruction=None,
        **kwargs
    ):
        pairs = [self.format_instruction(instruction, query, doc) for query, doc in pairs]
        inputs = self.process_inputs(pairs)
        scores = self.compute_logits(inputs)
        return scores

if __name__ == '__main__':
    model = Qwen3Reranker(model_name_or_path='/opt/nas/p/liwenyan_Qwen3-Embedding/output_model/lwy_20260206_ZH/Qwen3-Reranker-4B_lr6e-6_ep3_原负例混淆组合_包括多任务_V1_122302/v0-20260206-122335/checkpoint-1452', max_length=2048)
    queries = ['开启省电模式']
    documents = [
        "本工具支持对电量进行操作，支持设置、查询、打开或关闭电量相关功能。包括查询电量的使用情况，剩余电量的查询，使用模式的切换(性能模式:提升设备性能，增加电量使用;省电模式:关闭部分功能，减少电量消耗;超级省电模式:关闭大部分功能，极限省电。)。以及电量百分比显示在电池内或电池外。",
        "该工具提供对设备电源状态与屏幕状态的控制功能。支持设备的开机、关机、重启、待机、休眠、灭屏、亮屏、锁屏等基础操作，并可在需要时结合时间设置、二次确认或指定应用执行相关操作。",
        "该工具用于集中管理设备的显示与亮度设置，包括屏幕亮度调节、熄屏/休眠时间配置及相关策略控制。用户可根据环境光和使用习惯调整显示效果，以平衡视觉体验与能耗。同时，该工具支持功能开关、参数设置、状态查询。",
        "该工具提供对移动数据及流量管理相关功能的综合管理与控制功能。支持移动数据的开启与关闭、流量卡切换、流量使用情况查询、剩余流量与流量账单查看、流量套餐限额提醒设置、流量控制与排行查看、流量校准、省流量模式管理等操作，并支持结合指定应用执行相关操作。",
        "该工具提供对设备互动屏保功能(一种屏幕保护程序，它会在手机锁屏状态下显示动态效果，并且可以与用户进行互动。)进行管理与控制能力。该工具支持对互动屏保功能的开启与关闭、展示样式及交互规则的设置，以及当前状态的查询，并可结合指定应用对其在互动屏保中的内容或效果进行管理。",
        "该工具提供对电子书模式的统一管理与控制支持，适用于长时间阅读文字内容时提升视觉舒适度的使用场景。电子书模式通过模拟电子阅读器的显示效果，减少视觉疲劳并提升阅读体验。该工具支持对电子书模式功能的开启与关闭、相关显示参数的设置以及当前状态的查询，并可结合指定应用对其在阅读类场景中的启用情况进行管理。",
        "用于查询、缴纳生活账单的工具，支持的账单类型为：还款、话费、流量、水电燃、其他账单。账单应为生活中的周期性费用，不适用于一次性缴费或付款。能力边界：所有账单类型的查、缴都支持的app为支付宝；话费、流量账单还额外支持中国移动app，且仅限于查用户手机的话费流量剩余情况；其他应用不支持",
        "该工具提供对飞行模式功能的统一管理与控制能力。开启飞行模式后，设备将暂时停用蜂窝网络、无线数据连接等通信能力。该工具支持飞行模式的开启与关闭、参数设置以及当前状态查询，并可结合指定应用执行相关操作。",
        "该工具提供对WLAN（无线网络、WiFi）及其相关能力的统一管理与控制。支持对 WLAN 的开启与关闭、参数设置与状态查询，并可对 WLAN 使用的流量与流量提醒进行管理。",
        "本工具提供蓝牙设备管理功能，支持打开/关闭蓝牙、设置参数、查看当前状态(当前蓝牙状态，已配对设备和可用设备列表)、搜索周边蓝牙设备，并能管理已接收的文件。",
        "该工具提供对设备存储空间的综合管理与清理优化能力。工具支持查看设备的总存储空间、已用空间与可用空间情况，并对存储内容进行分类管理与清理。工具支持按不同文件类型对存储占用进行精细化分析，包括图片、重复图片、视频、音频、应用、大文件、安装包、卸载残留以及不常用应用等内容，并且同时支持手动清理与自动清理两种方式。",
        "该工具用于管理设备中的游戏管家与游戏空间功能，以优化游戏体验与系统性能。游戏管家可在游戏运行时提供性能调度与资源优化支持；游戏空间可集中管理游戏应用，方便快速启动和统一设置。用户可通过该工具开启、关闭、配置及查询相关功能。",
        "该工具提供对设备定位服务功能的管理与控制能力。通过该工具，用户可以对定位服务进行开启与关闭、相关权限或策略的设置，以及当前定位服务状态的查询。",
        "该工具提供对系统多任务栏功能的管理与控制能力。多任务栏用于展示当前正在运行或可快速访问的应用窗口，支持不同任务间高效切换。该工具支持对多任务栏功能的开启与关闭、显示与使用方式的设置，以及当前状态的查询，并可结合指定应用对多任务栏的交互行为进行相关管理。",
        "本工具用于管理设备的降噪模式，优化不同环境下的听音体验。通过音频处理技术，可降低背景噪音，提升音乐、通话等内容的清晰度。同时提供透传模式，便于感知环境声音；以及正常模式，关闭降噪与透传功能。支持对降噪模式的开关、参数设置和状态查询。",
        "本工具用于管理设备定时开关机功能，用户可设置固定时间或周期计划，实现设备自动启闭，从而节省能源、提升使用便利性。支持功能开关、参数设置、状态查询。",
        "该工具用于管理设备的户外模式，帮助用户在户外活动、强光或移动场景下优化设备使用体验。户外模式可自动识别环境并调节设备设置，以增强户外条件下的可视性、操作性和稳定性。工具支持开启、关闭、设置参数和查询状态。",
        "该工具用于管理设备的智慧感知功能，该功能基于眼动追踪技术，通过实时识别用户视线与注视行为，实现以双眼注视参与屏幕交互，为阅读、浏览、内容识别等场景提供智能辅助。主要能力包括：智慧感知总控、自适应注视保亮、智慧识码与眼动翻书等。用户可通过工具开启/关闭功能、调整参数、查询状态。",
        "本工具支持对隐私进行操作，支持查询隐私访问记录和开启隐私空间。，支持设置、查询、打开、关闭等操作。",
        "该工具提供对散热风扇的统一控制与管理，支持开关、参数设置及状态查询，并可直接跳转至控制页面进行调整。"
    ]
    pairs = list(zip(queries, documents))
    # instruction="Given the user query, retrieval the relevant passages"
    instruction="Given a web search query, retrieve relevant passages that answer the query"
    new_scores = model.compute_scores(pairs, instruction)
    print('scores', new_scores)