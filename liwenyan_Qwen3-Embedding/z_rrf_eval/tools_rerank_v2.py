import ast
import logging
import os
import argparse

import pandas as pd
import torch
import torch.distributed as dist
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from embedding_top_k import calculate_topk_accuracy_from_hit_df

logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--input_excel", type=str, required=True)
    parser.add_argument("--output_excel", type=str, required=True)

    parser.add_argument("--top_k", type=int, required=True)
    parser.add_argument("--hit_not_found_value", type=int, required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument(
        "--instruction",
        type=str,
        default="Given the user query, retrieval the relevant passages"
    )
    parser.add_argument("--optional_cols", type=str, default="dialog_id,round_id,split_id")
    return parser.parse_args()


# ======================================================
# 分布式初始化（新增）
# ======================================================
def init_distributed():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


# ======================================================
# Qwen3 Reranker（结构 / 注释 / 逻辑不变，仅使用 <思维链>）
# ======================================================
class Qwen3Reranker:
    # 初始化方法
    def __init__(
        self,
        model_name_or_path: str,
        max_length: int = 4096,
        instruction=None,
        attn_type='causal',
    ) -> None:
        # 获取 GPU 数量
        n_gpu = torch.cuda.device_count()
        # 最大输入长度
        self.max_length = max_length
        # 加载 tokenizer，使用左侧 padding
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True, padding_side='left')
        # 加载 Qwen3 Reranker 模型，使用 FP16 和 FlashAttention2
        self.lm = AutoModelForCausalLM.from_pretrained(model_name_or_path, trust_remote_code=True, torch_dtype=torch.float16, attn_implementation="flash_attention_2").cuda().eval()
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
    # 构造单条 prompt
    def format_instruction(self, instruction, query, doc):
        if instruction is None:
            instruction = self.instruction
        output = "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(instruction=instruction, query=query, doc=doc)
        return output

    # 输入处理：tokenize + 拼接 prompt
    def process_inputs(self, pairs):
        out = self.tokenizer(
            pairs, padding=False, truncation='longest_first',
            return_attention_mask=False, max_length=self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        )
        # 手动拼接 prefix + 内容 + suffix
        for i, ele in enumerate(out['input_ids']):
            out['input_ids'][i] = self.prefix_tokens + ele + self.suffix_tokens
        # padding 并转换为 tensor
        out = self.tokenizer.pad(out, padding=True, return_tensors="pt", max_length=self.max_length)
        # 移动到模型所在设备
        for key in out:
            out[key] = out[key].to(self.lm.device)
        return out

    # 推理阶段，不计算梯度
    @torch.no_grad()
    def compute_logits(self, inputs, **kwargs):
        # 取最后一个 token 的 logits
        batch_scores = self.lm(**inputs).logits[:, -1, :]
        # 取 yes / no 对应的 logit
        true_vector = batch_scores[:, self.token_true_id]
        false_vector = batch_scores[:, self.token_false_id]
        # 构造成二分类分布
        batch_scores = torch.stack([false_vector, true_vector], dim=1)
        batch_scores = torch.nn.functional.log_softmax(batch_scores, dim=1)
        # 返回 yes 的概率
        scores = batch_scores[:, 1].exp().tolist()
        return scores

    # 对外的打分接口
    def compute_scores(self, pairs, instruction=None, **kwargs):
        # 构造完整 prompt
        pairs = [self.format_instruction(instruction, query, doc) for query, doc in pairs]
        # 编码输入
        inputs = self.process_inputs(pairs)
        # 计算相关性分数
        scores = self.compute_logits(inputs)
        return scores


# ======================================================
# 工程级评估器（Reranker Evaluator）
# 作用：
# 1. 从 Excel 中读取 embedding 召回结果
# 2. 使用 reranker 对 embed_tool_descriptions 打分
# 3. 根据 reranker 分数重排 embed_tools
# 4. 计算 rerank 后的首个命中位置
# ======================================================
# ✅ 可选继承的列（存在才继承）
# OPTIONAL_COLS = ["dialog_id", "round_id", "split_id"]
class RerankerEvaluator:
    # 初始化评估器
    # model: Qwen3Reranker 实例
    # batch_size: reranker 推理 batch size
    # instruction: reranker 使用的 instruction
    def __init__(self, model, batch_size=16, instruction=None, optional_cols=None):
        self.model = model
        self.batch_size = batch_size
        self.instruction = instruction
        self.optional_cols = optional_cols if optional_cols else ["dialog_id", "round_id", "split_id"]

    # 解析 Excel 中的 list 字段
    # 输入可能是：
    # 1. 已经是 list（程序中间结果）
    # 2. 字符串形式的 Python list（Excel 读入）
    def _parse_list(self, x):
        if isinstance(x, list):
            return x
            
        return ast.literal_eval(x)

    # 批量计算 reranker 分数
    # pairs: [(query, document), ...]
    # 按 batch_size 分批送入模型，避免显存溢出
    def _batched_scores(self, pairs):
        scores = []
        for i in range(0, len(pairs), self.batch_size):
            scores.extend(
                self.model.compute_scores(
                    pairs[i:i + self.batch_size],
                    self.instruction
                )
            )
        return scores

    # 核心评估逻辑：对一个 DataFrame 进行 rerank
    def evaluate_excel(self, df):
        results = []

        # 遍历每一条 query
        for idx, row in tqdm(
            df.iterrows(),
            total=len(df),
            disable=not is_main_process(),
            desc="Reranking"
        ):
            # 用户查询
            user = row["user"]

            # ===== 解析 embedding 阶段的召回结果 =====
            # embedding 阶段返回的工具名称（排序前）
            tool_names = self._parse_list(row["embed_tools"])
            # 与 tool_names 一一对应的工具描述（reranker 的 document）
            tool_descs = self._parse_list(row["embed_tool_descriptions"])
            # ground truth 工具列表
            gt_tools = self._parse_list(row["tools"])
            # embedding 阶段的命中位置（用于对比）
            embed_hit = row["embed_命中位置"]

            embed_score = row["embed_scores"]

            # ===== 强一致性校验 =====
            # 工具名和工具描述必须一一对应
            if len(tool_names) != len(tool_descs):
                raise ValueError(
                    f"Length mismatch: embed_tools={len(tool_names)} "
                    f"embed_tool_descriptions={len(tool_descs)}"
                )

            # ===== 构造 reranker 输入 =====
            # reranker 以工具描述作为 Document 进行相关性判断
            pairs = [(user, desc) for desc in tool_descs]

            # 批量计算每个工具描述的 reranker 分数
            scores = self._batched_scores(pairs)

            # ===== 根据 reranker 分数重排工具 =====
            # 保持 tool_name / description / score 三者同步
            ranked = sorted(
                zip(tool_names, tool_descs, scores),
                key=lambda x: x[2],
                reverse=True
            )

            # 重排后的工具名称
            reranked_tool_names = [x[0] for x in ranked]
            # 重排后的工具描述
            reranked_tool_descs = [x[1] for x in ranked]
            # 重排后的分数
            reranked_scores = [float(x[2]) for x in ranked]
            
            # ===== 计算 rerank 后的命中位置（完全覆盖 GT） =====
            hit_positions = []
            all_hit = True

            for tool in gt_tools:
                if tool in reranked_tool_names:
                    hit_positions.append(reranked_tool_names.index(tool) + 1)
                else:
                    all_hit = False
                    break

            if all_hit and hit_positions:
                hit_pos = max(hit_positions)
            else:
                hit_pos = args.hit_not_found_value

            # ===== 汇总结果 =====
            row_result = {
                "_orig_idx": idx,
                "user": user,
                "tools": row["tools"].strip(),
                "embed_tools": tool_names,
                "embed_scores": embed_score,
                "embed_命中位置": embed_hit,
                "output_tools": reranked_tool_names,
                "output_scores": reranked_scores,
                "命中位置": hit_pos
            }

            # ✅ 可选继承原始列（存在才加）
            # for col in OPTIONAL_COLS:
                # if col in row:
            for col in self.optional_cols:
                if col in row.index:
                    row_result[col] = row[col]

            results.append(row_result)

        return results

# ======================================================
# Main（DDP）
# ======================================================
if __name__ == "__main__":
    args = parse_args()
    OPTIONAL_COLS = [col.strip() for col in args.optional_cols.split(",") if col.strip()]
    local_rank = init_distributed()
    world_size = dist.get_world_size()

    model = Qwen3Reranker(
        model_name_or_path=args.model_path,
        instruction=args.instruction,
        max_length=args.max_length
    )

    evaluator = RerankerEvaluator(
        model=model,
        batch_size=args.batch_size,
        instruction=args.instruction,
        optional_cols=OPTIONAL_COLS
    )

    xls = pd.ExcelFile(args.input_excel)
    sheet_names = xls.sheet_names

    if is_main_process():
        writer = pd.ExcelWriter(args.output_excel, engine="openpyxl")
    else:
        writer = None

    for sheet_name in sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet_name, dtype=str)
        df_part = df.iloc[local_rank::world_size]

        local_results = evaluator.evaluate_excel(df_part)

        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, local_results)

        if is_main_process():
            all_results = []
            for part in gathered:
                all_results.extend(part)

            df_out = pd.DataFrame(all_results)
            df_out = df_out.sort_values("_orig_idx").drop(columns=["_orig_idx"]).reset_index(drop=True)

            topk_df = calculate_topk_accuracy_from_hit_df(
                df_out,
                "命中位置",
                max_k=args.top_k,
                hit_not_found_value=args.hit_not_found_value
            )

            df_out.to_excel(writer, sheet_name=sheet_name, index=False, startcol=0)

            start_col = len(df_out.columns) + 2
            topk_df.to_excel(
                writer,
                sheet_name=sheet_name,
                index=False,
                startcol=start_col
            )

    if is_main_process():
        writer.close()

    dist.barrier()
