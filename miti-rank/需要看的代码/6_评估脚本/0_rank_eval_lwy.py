import argparse
from dataclasses import dataclass, field
import pandas as pd
import ast
import random
from transformers import HfArgumentParser
from data import Query, Request, Candidate
from typing import Any, Dict, List, Union, Optional, Sequence
from rerank_lwy.rank_listwise_os_llm import RankListwiseOSLLM
from rerank_lwy.reranker import Reranker
from rerank_lwy.rankllm import PromptMode, RankLLM
import re
from collections import defaultdict

@dataclass
class Arguments:
    # remove_query: Optional[bool] = field(default=True, metadata={'help': '是否从结果中移除与 query 相同的文档'})
    # save_first_stage_run: Optional[bool] = field(default=True, metadata={'help': '是否保存第一阶段检索结果'})
    # remove_duplicates: Optional[bool] = field(default=False, metadata={'help': '是否在输出结果中去除重复文档'}) # 不会有重复文档
    # api_resource: str = field(default='baidu', metadata={'help': 'API 资源名称'})
    # use_gpt4cot_retrieval: bool = field(default=True, metadata={'help': '对于 BRIGHT 数据集是否使用 GPT4 CoT 生成的检索结果（否则使用原始 query）'})
    # output_format: Optional[str] = field(default='trec', metadata={'help': '输出格式，例如 trec'})
    # retrieval_method: RetrievalMethod = field(default=RetrievalMethod.BM25, metadata={'help': '检索方法'})
    # retrieval_results_name: str = field(default=None, metadata={'help': '自定义检索结果文件名'})
    # retrieval_num: int = field(default=100, metadata={'help': '初始检索返回的候选数量'})
    # rerank_topk: int = field(default=None, metadata={'help': '只对前 top-k 个候选进行重排'})
    # threads: int = field(default=30, metadata={'help': '线程数量'})
    # batchsize_retrieval: int = field(default=32, metadata={'help': '稠密检索时的 batch 大小'}) # 没找到用处
    # use_azure_openai: bool = field(default=False, metadata={'help': '是否使用 Azure OpenAI（需要设置环境变量 AZURE_OPENAI_API_VERSION 和 AZURE_OPENAI_API_BASE）'})
    # cache_dir: Optional[str] = field(default='../../cache', metadata={'help': '缓存目录路径'})
    # num_passes: int = field(default=1, metadata={'help': '模型运行的轮数'}) # 可后续优化
    # prompt_mode,reasoning_maxlen,lora_path,max_lora_rank

    datasets: str = field(metadata={'help': '测试数据集列表'})
    output: str = field(metadata={'help': '输出结果文件路径'})
    model_path: str = field(metadata={'help': '模型路径，如果使用 Azure OpenAI 则填写 deployment 名称'})
    prompt_info_path: str = field(metadata={'help': 'Prompt 配置文件路径'})
    tool_api_path: str = field(metadata={'help': '工具定义文件路径'})

    hit_not_found_value: int = field(default=0, metadata={'help': '未命中标识'})
    reasoning_maxlen: int = field(default=1500, metadata={'help': '推理链生成的最大长度'})
    shuffle_candidates: bool = field(default=False, metadata={'help': '在重排前是否打乱候选文档顺序'}) # 可以留，可以不设置
    lora_path: str = field(default=None, metadata={'help': 'LoRA 权重路径'})
    max_lora_rank: int = field(default=32, metadata={'help': 'vLLM 初始化参数之一：LoRA 最大 rank'})
    context_size: int = field(default=4096, metadata={'help': '模型上下文最大长度'})
    num_gpus: int = field(default=1, metadata={'help': '使用的 GPU 数量'})
    llm_dtype: str = field(default='bf16', metadata={'help': '模型计算使用的数据类型'})
    batch_size: int = field(default=32, metadata={'help': '推理阶段的 batch 大小'})
    window_size: int = field(default=20, metadata={'help': '滑动窗口排序策略中的窗口大小'})
    step_size: int = field(default=10, metadata={'help': '滑动窗口排序策略中的步长'})
    vllm_batched: bool = field(default=False, metadata={'help': '是否使用 vLLM 的批量推理模式'})
    prompt_mode: PromptMode = field(default=PromptMode.RANK_GPT, metadata={'required': True, 'choices': list(PromptMode), 'help': 'Prompt 模式'})
    notes: str = field(default='', metadata={'help': '本次运行的备注信息'})


def strip_df_strings(df: pd.DataFrame) -> pd.DataFrame:
    """
    对 DataFrame 中所有 string / object 类型的值做 strip()
    """
    df = df.copy()  # 创建副本以避免SettingWithCopyWarning
    for col in df.columns:
        if df[col].dtype == "object":
            # 使用 .apply() 结合 lambda 函数处理，确保只对字符串类型进行 strip()
            df[col] = df[col].apply(
                lambda x: x.strip() if isinstance(x, str) else x
            )
    return df


def calculate_topk_accuracy_from_hit_df(df, hit_position_column, max_k=10, hit_not_found_value=0) -> pd.DataFrame:
    """
    基于「命中位置列」统计 Top‑k Accuracy
    - 输入：包含命中位置列的 DataFrame
    - 输出：Top‑k accuracy 的 DataFrame
    - 不重新计算检索结果
    - 不依赖 topk_tool_en_names
    """
    if hit_position_column not in df.columns:
        raise ValueError(f"找不到命中位置列: {hit_position_column}")
    total = len(df)
    hit_counter = defaultdict(int)
    for _, row in df.iterrows():
        hit_pos = row[hit_position_column]
        # 未命中样本直接跳过
        if pd.isna(hit_pos) or hit_pos == hit_not_found_value:
            continue
        hit_pos = int(hit_pos)
        # 从命中位置开始，所有 Top‑k 都算命中
        for k in range(hit_pos, max_k + 1):
            hit_counter[k] += 1
    # 汇总结果
    rows = []
    for k in range(1, max_k + 1):
        rows.append({
            "top_k": k,
            "total": total,
            "hit": hit_counter[k],
            "accuracy": round(hit_counter[k] / total, 4)
        })
    return pd.DataFrame(rows)


def build_dataset_from_excel(excel_path):
    sheets = pd.read_excel(excel_path, sheet_name=None)
    dataset = {}
    for sheet_name, df in sheets.items():
        df = strip_df_strings(df)
        data = []
        for _, row in df.iterrows():
            dialog_id = str(row["dialog_id"])
            user = row["user"]
            tools = ast.literal_eval(row["tools"])
            top10_tool_en_names = ast.literal_eval(row["top10_tool_en_names"])
            embed_score = ast.literal_eval(row["embed_score"])
            embed_hit = row["embed_命中位置"]
            # 这个是 label
            tool_descriptions = ast.literal_eval(row["tool_descriptions"])
            embed_tool_descriptions = ast.literal_eval(row["embed_tool_descriptions"])
            # 打乱 embed_tool_descriptions
            random.shuffle(embed_tool_descriptions)
            query = Query(qid=dialog_id, text=user)
            candidates = []
            id2tooldes = {}
            for i, tool_description in enumerate(embed_tool_descriptions):
                id2tooldes[f"[{i+1}]"] = tool_description
                candidates.append(Candidate(docid=str(i+1), score=0.0, doc={"contents": tool_description}))
            request = Request(query=query, candidates=candidates)
            item = {
                "dialog_id": dialog_id,
                "user": user,
                "tools": tools,
                "embed_result": top10_tool_en_names,
                "embed_score": embed_score,
                "embed_命中位置": embed_hit,
                "request": request,
                "id2tooldes": id2tooldes
            }
            data.append(item)
        dataset[sheet_name] = data
    return dataset


if __name__ == "__main__":
    random.seed(42)
    parser = argparse.ArgumentParser()
    parser = HfArgumentParser(Arguments)
    _args, *_ = parser.parse_args_into_dataclasses()
    args = argparse.Namespace(**vars(_args))
    print("加载数据集...")
    datasets = build_dataset_from_excel(args.datasets)
    print(f"数据集: {list(datasets.keys())}")
    print("加载工具定义...")
    tool_api_df = pd.read_excel(args.tool_api_path)
    tool_api_df = strip_df_strings(tool_api_df)
    tool2desc = dict(zip(tool_api_df["tool_en_name"], tool_api_df["tool_description"]))
    desc2tool = dict(zip(tool_api_df["tool_description"], tool_api_df["tool_en_name"]))

    print("加载工具定义加载完毕！！！！")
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
    ###################################### 开始重排 ######################################
    print(f"开始评估.................................")
    with pd.ExcelWriter(args.output) as writer:
        for name, data in datasets.items():
            print("===================================")
            print("开始 rerank:", name)
            print("query 数量:", len(data))
            print("===================================")
            requests = [x["request"] for x in data]
            reranked_results = []
            for i in range(0, len(requests), args.batch_size):
                batch = requests[i:i + args.batch_size]
                reranked_batch, time_cost, details = reranker.rerank_batch(
                    batch,
                    rank_start=0,
                    rank_end=args.window_size,
                    window_size=args.window_size,
                    shuffle_candidates=args.shuffle_candidates,
                    step=args.step_size,
                    vllm_batched=args.vllm_batched,
                )
                reranked_results.extend(reranked_batch)
                if reranked_batch:
                    print(f"随机展示：{random.choice(reranked_batch)}")
                print(f"batch {i} 完成, 当前累计 {len(reranked_results)}")
            # 写回 rerank 结果
            for item, r in zip(data, reranked_results):
                response = ""
                answer = ""
                tools_list = []
                hit_pos = args.hit_not_found_value
                # ===== 0 解析 response =====
                try:
                    response = r.ranking_exec_summary[0].response
                except Exception as e:
                    print("解析 response 出错:", e)
                # ===== 1 解析 answer =====
                try:
                    match = re.search(r"<answer>(.*?)</answer>", response)
                    answer = match.group(1) if match else ""
                except Exception as e:
                    print("解析 answer 出错:", e)
                    print("response:", response[:500])
                # ===== 2 answer → tools =====
                try:
                    answer_list = [i.strip() for i in answer.split(">") if i.strip()]
                    id2tooldes = item["id2tooldes"]
                    for idx in answer_list:
                        desc = id2tooldes[idx]
                        tool = desc2tool[desc]
                        tools_list.append(tool)
                except Exception as e:
                    print("解析 tools_list 出错:", e)
                    print("answer:", answer)
                # ===== 3 计算 hit =====
                try:
                    # ===== 计算 rerank 后的命中位置（完全覆盖 GT） =====
                    hit_positions = []
                    all_hit = True
                    gt_tools = item["tools"]
                    for tool in gt_tools:
                        if tool in tools_list:
                            hit_positions.append(tools_list.index(tool) + 1)
                        else:
                            all_hit = False
                            break
                    if all_hit and hit_positions:
                        hit_pos = max(hit_positions)
                    else:
                        hit_pos = args.hit_not_found_value
                except Exception as e:
                    print("计算 hit 出错:", e)
                item["response"] = response
                item["answer"] = answer
                item["reranked_result"] = tools_list
                item["reranked_命中位置"] = hit_pos
            print("完成:", name)
            print("总 query:", len(reranked_results))
            df = pd.DataFrame(data).drop(columns=["request"], errors="ignore")
            topk_df = calculate_topk_accuracy_from_hit_df(
                df,
                "reranked_命中位置",
                max_k=args.window_size,
                hit_not_found_value=args.hit_not_found_value
            )
            sheet_name = name[:31]
            df.to_excel(writer, sheet_name=sheet_name, index=False, startcol=0)
            start_col = len(df.columns) + 2
            topk_df.to_excel(writer, sheet_name=sheet_name, index=False, startcol=start_col)    
    print(f"结果已保存到: {args.output}")
    

# def build_dataset_from_excel(excel_path):
#     sheets = pd.read_excel(excel_path, sheet_name=None)
#     dataset = {}
#     for sheet_name, df in sheets.items():
#         df = strip_df_strings(df)
#         data = []
#         for _, row in df.iterrows():
#             qid = str(row["dialog_id"])
#             query_text = row["user"] # user
#             tools = row["tools"]
#             top10_tool_en_names = row["top10_tool_en_names"]
#             embed_score = row["embed_score"]
#             embed_hit = row["embed_命中位置"]
#             label = ast.literal_eval(row["tool_descriptions"])
#             embed_tool_descriptions = ast.literal_eval(row["embed_tool_descriptions"])
#             random.shuffle(embed_tool_descriptions)  # 打乱 tools
#             query = Query(qid=qid, text=query_text)
#             candidates = []
#             for i, tool in enumerate(embed_tool_descriptions):
#                 candidates.append(Candidate(docid=str(i), score=0.0, doc={"contents": tool}))
#             request = Request(query=query, candidates=candidates)
#             data.append((label, request))
#         dataset[sheet_name] = data
#     return dataset


# if __name__ == "__main__":
#     random.seed(42)
#     parser = argparse.ArgumentParser()
#     parser = HfArgumentParser(Arguments)
#     _args, *_ = parser.parse_args_into_dataclasses()
#     args = argparse.Namespace(**vars(_args))
#     print("加载数据集...")
#     datasets = build_dataset_from_excel(args.datasets)
#     print(f"数据集: {list(datasets.keys())}")
#     print(f"加载模型 {args.model_path} ...")
#     agent = RankListwiseOSLLM(
#         args=args,
#         model=args.model_path,
#         context_size=args.context_size,
#         prompt_mode=args.prompt_mode,
#         num_gpus=args.num_gpus,
#         window_size=args.window_size,
#         prompt_info_path=args.prompt_info_path,
#         vllm_batched=args.vllm_batched,
#     )
#     reranker = Reranker(agent)
#     print(f"模型加载完毕！！！！ {args.model_path}")
#     ###################################### 开始重排 ######################################
#     print(f"开始评估.................................")
#     for name, data in datasets.items():
#         print("===================================")
#         print("开始 rerank:", name)
#         print("query 数量:", len(data))
#         print("===================================")
#         requests = [x[1] for x in data]
#         reranked_results = []
#         for i in range(0, len(requests), args.batch_size):
#             batch = requests[i:i + args.batch_size]
#             reranked_batch, time_cost, details = reranker.rerank_batch(
#                 batch,
#                 rank_start=0,
#                 rank_end=args.window_size,
#                 window_size=args.window_size,
#                 shuffle_candidates=args.shuffle_candidates,
#                 step=args.step_size,
#                 vllm_batched=args.vllm_batched,
#             )
#             reranked_results.extend(reranked_batch)
#             print(f"随机展示：{random.choice(reranked_batch)}")
#             print(f"batch {i} 完成, 当前累计 {len(reranked_results)}")
#         print("完成:", name)
#         print("总 query:", len(reranked_results))

