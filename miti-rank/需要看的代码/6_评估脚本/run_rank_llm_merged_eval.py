import argparse
import os
import sys
import copy
import json
import time
import datetime
from collections import defaultdict
from typing import Any, Dict, List, Union, Optional, Sequence
from data_merged_eval import Query, Request, Candidate
import torch
from enum import Enum
from rerank_merged_eval.api_keys import get_openai_api_key
from rerank_merged_eval.rank_gpt import SafeOpenai
from rerank_merged_eval.rank_listwise_os_llm import RankListwiseOSLLM
from rerank_merged_eval.rankllm import PromptMode, RankLLM
from rerank_merged_eval.reranker import Reranker
from pyserini.search.lucene import LuceneSearcher
from pyserini.search import FaissSearcher
from pyserini.search._base import get_topics, get_qrels
from utils_merged_eval import OutputFormat, get_output_writer, get_qrels_dl22, get_topics_dl22, get_topics_qrels_excluded_ids_for_bright, get_topics_qrels_for_r2med
from dataclasses import dataclass, field
from trec_eval import Eval
from index_and_topics import THE_TOPICS, THE_INDEX, THE_QRELS, BRIGHT_DATASETS, r2med_DATASETS, DOC_MAXLEN
from enum import Enum
from transformers import HfArgumentParser
from tqdm import tqdm
from config import WORKSPACE_DIR, PROJECT_DIR
import random
from datasets import load_dataset
import re # LWY 260318

os.environ["PYSERINI_CACHE"] = "../../cache"
os.environ['TORCH_USE_CUDA_DSA'] = "1"

class RetrievalMode(Enum):
    DATASET = "dataset"
    CUSTOM = "custom"
    def __str__(self):
        return self.value

class RetrievalMethod(Enum):
    UNSPECIFIED = "unspecified"
    BM25 = "bm25"
    BM25_RM3 = "bm25_rm3"
    SPLADE_P_P_ENSEMBLE_DISTIL = "SPLADE++_EnsembleDistil_ONNX"
    D_BERT_KD_TASB = "distilbert_tas_b"
    OPEN_AI_ADA2 = "openai-ada2"
    REP_LLAMA = "rep-llama"
    CUSTOM_INDEX = "custom_index"
    RESONIR = "reasonir"
    E5_MISTRAL = "e5-mistral-7b-instruct"
    RaDeR = "RaDeR-gte-Qwen2-LLMq_CoT_lexical_hybrid_BM25_Rader"

    def __str__(self):
        return self.value

@dataclass
class Arguments:
    # retrieval_results_name: str = field(default=None, metadata={'help': '自定义检索结果文件名'}) # 删除
    # retrieval_num: int = field(default=100, metadata={'help': '检索返回的文档数量'}) # 删除，因为都是20，所以只保留了 window_size
    # rerank_topk: int = field(default=None, metadata={'help': '仅对前k个候选文档进行重排'}) # 删除，因为都是20，所以只保留了 window_size
    # threads: int = field(default=30, metadata={'help': '线程数量'}) # 删除
    # batchsize_retrieval: int = field(default=32, metadata={'help': '稠密检索时的batch大小'}) # 删除,没找到用处
    # save_first_stage_run: Optional[bool] = field(default=True, metadata={'help': '是否保存第一阶段检索结果'}) # 删除
    # api_resource: str = field(default='baidu', metadata={'help': 'API资源类型'}) # 删除
    # use_gpt4cot_retrieval: bool = field(default=True, metadata={'help': '在BRIGHT数据集上是否使用GPT4 CoT生成的检索结果（否则使用原始query）'}) # 删除
    # use_azure_openai: bool = field(default=False, metadata={'help': '是否使用Azure OpenAI，需要设置环境变量AZURE_OPENAI_API_VERSION和AZURE_OPENAI_API_BASE'}) # 删除
    # cache_dir: Optional[str] = field(default='../../cache', metadata={'help': '缓存目录路径'}) # 删除
    # step_size: int = field(default=10, metadata={'help': '滑动窗口重排时的步长'}) # 删除，因为都是20，所以只保留了 window_size
    # num_passes: int = field(default=1, metadata={'help': '模型运行的轮数'}) # 删除

    datasets: str = field(metadata={'help': '测试数据集列表'}) # 保留
    output: str = field(metadata={'help': '输出结果文件路径'}) # 保留
    model_path: str = field(metadata={'help': '模型路径'}) # 保留
    prompt_info_path: str = field(metadata={'help': 'Prompt 配置文件路径'}) # 保留
    output_format: Optional[str] = field(default='trec', metadata={'help': '输出结果格式'}) # 保留
    retrieval_method: RetrievalMethod = field(default=RetrievalMethod.BM25, metadata={'help': '检索方法'}) # 保留
    reasoning_maxlen: int = field(default=1500, metadata={'help': '生成推理链的最大长度'}) # 保留
    remove_query: Optional[bool] = field(default=True, metadata={'help': '是否从结果中移除与查询相同的文档'}) # 保留
    remove_duplicates: Optional[bool] = field(default=False, metadata={'help': '是否移除重复文档'}) # 保留
    shuffle_candidates: bool = field(default=False, metadata={'help': '在重排前是否打乱候选文档顺序'}) # 保留

    lora_path: str = field(default=None, metadata={'help': 'LoRA模型路径'}) # 保留
    max_lora_rank: int = field(default=32, metadata={'help': 'vLLM初始化参数之一：LoRA最大rank'}) # 保留
    context_size: int = field(default=4096, metadata={'help': '模型使用的上下文长度'})
    num_gpus: int = field(default=1, metadata={'help': '使用的GPU数量'})
    llm_dtype: str = field(default='bf16', metadata={'help': 'LLM的数据类型'})
    batch_size: int = field(default=32, metadata={'help': '推理阶段的batch大小'})
    window_size: int = field(default=20, metadata={'help': '滑动窗口重排时的窗口大小'})
    vllm_batched: bool = field(default=False, metadata={'help': '是否使用vLLM批量推理'})
    prompt_mode: PromptMode = field(default=PromptMode.RANK_GPT, metadata={'required': True, 'choices': list(PromptMode)})
    notes: str = field(default='', metadata={'help': '运行备注信息'})
    jsonl_output: Optional[str] = field(default=None, metadata={'help': '保存输入输出结果的jsonl路径'})
    
def write_run(output_writer, results, args):
    with output_writer:
        for request in results:
            qid = request.query.qid
            hits = request.candidates
            if args.remove_duplicates:
                seen_docids = set()
                dedup_hits = []
                for hit in hits:
                    if hit.docid.strip() in seen_docids:
                        continue
                    seen_docids.add(hit.docid.strip())
                    dedup_hits.append(hit)
                hits = dedup_hits
            # For some test collections, a query is doc from the corpus (e.g., arguana in BEIR).
            # We want to remove the query from the results.
            if args.remove_query:
                hits = [hit for hit in hits if hit.docid != qid]
            # write results
            output_writer.write(qid, hits)

def evaluate_results(args, dataset, out_path, qrels, time_cost, current_pass, total_input_tokens, total_output_tokens):
    all_metrics = Eval(out_path, qrels)
    print(f'###################### {dataset} ######################')
    print(all_metrics)
    print(f'time_cost: {time_cost}')
    result = {'model_path': args.model_path,
              'lora_path': args.lora_path,
              'datetime': str(datetime.datetime.now()),
              'retrieval_method': str(args.retrieval_method), # LWY 260317
              'retrieval_num': args.window_size,
              'rerank_topk': args.window_size,
              'current_pass': current_pass,
              'window_size': args.window_size,
              'step_size': args.window_size,
              'shuffle_candidates': args.shuffle_candidates,
              'time_cost': time_cost,
              'total_input_tokens': total_input_tokens,
              'total_output_tokens': total_output_tokens,
              'notes': args.notes,
              **all_metrics}
    os.makedirs('results/lwy_merged_eval/', exist_ok=True)
    result_path = f'results/lwy_merged_eval/{dataset}.json'
    if os.path.exists(result_path) == False:
        with open(result_path, 'w') as f: 
            json.dump([], f, indent=4)
    with open(result_path, 'r') as f:
        json_data = json.load(f)
        json_data.append(result)
    with open(result_path, 'w') as f: 
        json.dump(json_data, f, indent=4)

def build_dataset_from_jsonl(jsonl_path):
    """
    Request(
        query=Query(qid="1", thinks={"model_name1":"think1",...}, text="ETF vs mutual funds"),
        candidates=[
            Candidate(docid="d1", score=13.2, doc={"contents": "..."}),
            Candidate(docid="d2", score=12.1, doc={"contents": "..."}),
            Candidate(docid="d3", score=11.5, doc={"contents": "..."}),
        ]
    )
    """
    results = []
    with open(jsonl_path, "r") as fin:
        for line in fin:
            data = json.loads(line)
            query = Query(qid=data["qid"],thinks=data["thinks"],text=data["user"])
            candidates = []
            for doc in data["docs"]:
                candidates.append(
                    Candidate(
                        docid=doc["docid"],
                        score=float(doc["score"]),
                        doc={"contents": doc["contents"]}
                    )
                )
            request = Request(query=query,candidates=candidates)
            results.append(request)
    return results

def get_topics_qrels_for_bright_lwy(jsonl_path):
    """
    topics:id2query
    reldocids:label 正确答案ids
    qrels:id2reldocid_and_score 因为 reldocids 都是正确答案所以 score==1
    """
    topics, qrels = {}, {}
    with open(jsonl_path, "r") as fin:
        for line in fin:
            data = json.loads(line)
            topics[data["qid"]] = data["user"]
            reldocids = data["label"]
            qrels[data["qid"]] = {reldocid: 1 for reldocid in reldocids}
    return topics, qrels

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser = HfArgumentParser(Arguments)
    _args, *_ = parser.parse_args_into_dataclasses()
    args = argparse.Namespace(**vars(_args))
    ############################## 加载数据集 ##############################
    dataset_name = os.path.splitext(os.path.basename(args.datasets))[0]
    print(f"加载数据集：{dataset_name} ...")
    results = build_dataset_from_jsonl(args.datasets)
    topics, qrels = get_topics_qrels_for_bright_lwy(args.datasets)
    print(f"数据集 {dataset_name} 加载完毕！！！！！！！！！！！！！！！！！！")
    #######################################################################

    ############################### 加载模型 ###############################
    print(f"加载模型 {args.model_path} ...")
    agent = RankListwiseOSLLM(
        args=args,
        model=args.model_path,
        context_size=args.context_size,
        prompt_mode=args.prompt_mode,
        num_gpus=args.num_gpus,
        window_size=args.window_size,
        prompt_info_path=args.prompt_info_path,
        vllm_batched=args.vllm_batched,
    )
    reranker = Reranker(agent)
    print(f"模型加载完毕！！！！ {args.model_path}")
    #######################################################################
    
    ############################### 开始重排 ###############################
    print(f"开始重排...")
    reranked_results = []
    total_time_cost = 0
    jsonl_file = None
    if args.jsonl_output is not None:
        dirpath = os.path.dirname(args.jsonl_output)
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)
        jsonl_file = open(args.jsonl_output, "a", encoding="utf-8")
    for i in range(0, len(results), args.batch_size):
        batch = results[i:i + args.batch_size]
        reranked_batch, time_cost, details = reranker.rerank_batch(
            batch,
            rank_start=0,
            rank_end=args.window_size,
            window_size=args.window_size,
            shuffle_candidates=args.shuffle_candidates,
            step=args.window_size,
            vllm_batched=args.vllm_batched,
        )
        if jsonl_file:
            reranked_map = {x.query.qid: x for x in reranked_batch}
            for b_i in range(len(batch)):
                input_data = batch[b_i]
                qid = input_data.query.qid
                query = input_data.query.text
                thinks = input_data.query.thinks if input_data.query.thinks else {}
                label = list(qrels.get(qid, {}).keys())
                docs = []
                doc_map = {}
                for idx, c in enumerate(input_data.candidates):
                    d = {"docid": c.docid,"score": c.score,"rank": idx + 1,"contents": c.doc["contents"]}
                    doc_map[c.docid] = d
                    docs.append(d)
                output_data = reranked_map.get(qid)
                if output_data is None:
                    raise ValueError(f"Missing rerank result for qid {qid}")
                for idx,o_c in enumerate(output_data.candidates):
                    if o_c.docid in doc_map:
                        doc_map[o_c.docid]["reranked_score"] = o_c.score
                        doc_map[o_c.docid]["reranked_rank"] = idx + 1
                    else:
                        raise ValueError(f"Missing rerank result for docid {o_c.docid}")
                for step, summary in enumerate(output_data.ranking_exec_summary):
                    prompt = ""
                    response = ""
                    answer = ""
                    try:
                        prompt = summary.prompt
                    except Exception as e:
                        print("解析 prompt 出错:", e)
                    # ===== 0 解析 response =====
                    try:
                        response = summary.response
                    except Exception as e:
                        print("解析 response 出错:", e)
                    # ===== 1 解析 answer =====
                    try:
                        match = re.search(r"<answer>(.*?)</answer>", response, re.S)
                        answer = match.group(1) if match else ""
                    except Exception as e:
                        print("解析 answer 出错:", e)
                        print("response:", response[:500])
                    jsonl_file.write(json.dumps({
                        "qid": qid,"step": step,"user": query,
                        "thinks": thinks,"label": label,"docs": docs,
                        "prompt": prompt,"think": response,"answer": answer
                        }, ensure_ascii=False) + "\n")
        reranked_results.extend(reranked_batch)
        total_time_cost += time_cost
    if jsonl_file:
        jsonl_file.close()
    # save results and evaluate
    out_path = os.path.join(f'runs/{dataset_name}', args.output)
    # topics 可以不给
    output_writer = get_output_writer(
        out_path,
        OutputFormat(args.output_format), 'w',
        max_hits=args.window_size, 
        tag=args.retrieval_method, 
        topics=topics
    )
    write_run(output_writer, reranked_results, args)
    #######################################################################
    total_input_tokens = sum(summary.input_token_count for result in reranked_results for summary in result.ranking_exec_summary)
    total_output_tokens = sum(summary.output_token_count for result in reranked_results for summary in result.ranking_exec_summary)
    evaluate_results(args, dataset_name, out_path, qrels, time_cost = total_time_cost, current_pass=1, total_input_tokens=total_input_tokens, total_output_tokens=total_output_tokens)
    print(f"Reranking passes complete!")
