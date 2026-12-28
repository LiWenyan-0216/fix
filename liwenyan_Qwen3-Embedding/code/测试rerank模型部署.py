import math
from typing import List
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


# ================== 配置 ==================
MODEL_PATH = "/opt/nas/p/liwenyan_Qwen3-Embedding/output_model/lwy_20260206_ZH/Qwen3-Reranker-4B_lr6e-6_ep3_原负例混淆组合_包括多任务_V1_122302/v0-20260206-122335/checkpoint-1452"
MAX_LENGTH = 2048
DEFAULT_INSTRUCTION = "Given the user request and the tool’s functional description, determine whether the tool can accomplish the user’s request."
PREFIX = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    "Note that the answer can only be \"yes\" or \"no\"."
    "<|im_end|>\n<|im_start|>user\n"
)
SUFFIX = (
    "<|im_end|>\n"
    "<|im_start|>assistant\n"
    "<think>\n\n</think>\n\n"
)
# ================== 模型只加载一次 ==================
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    padding_side="left"
)
llm = LLM(model=MODEL_PATH,trust_remote_code=True,dtype="float16",)
token_false_id = tokenizer.convert_tokens_to_ids("no")
token_true_id = tokenizer.convert_tokens_to_ids("yes")
# ================== 复用的“方法级逻辑” ==================
def format_instruction(
    instruction: str | None,
    query: str,
    doc: str,
    default_instruction: str
) -> str:
    if instruction is None:
        instruction = default_instruction
    output = "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(instruction=instruction, query=query, doc=doc)
    return output



def build_prompts(
    query: str,
    docs: List[str],
    instruction: str | None
) -> List[str]:
    prompts = []
    for doc in docs:
        body = format_instruction(
            instruction,
            query,
            doc,
            DEFAULT_INSTRUCTION
        )
        prompts.append(PREFIX + body + SUFFIX)
    return prompts


def yes_no_logprobs_to_score(
    logprobs: dict,
    token_true_id: int,
    token_false_id: int
) -> float:
    logit_yes = logprobs.get(token_true_id, -1e9)
    logit_no = logprobs.get(token_false_id, -1e9)

    m = max(logit_yes, logit_no)
    p_yes = math.exp(logit_yes - m)
    p_no = math.exp(logit_no - m)

    return p_yes / (p_yes + p_no)


def compute_scores(prompts: List[str]) -> List[float]:
    sampling_params = SamplingParams(
        max_tokens=1,
        temperature=0.0,
        logprobs=2
    )
    outputs = llm.generate(prompts, sampling_params)
    scores = []
    for out in outputs:
        logprobs = out.outputs[0].logprobs[0]
        score = yes_no_logprobs_to_score(
            logprobs,
            token_true_id,
            token_false_id
        )
        scores.append(score)
    return scores


# ================== FastAPI ==================
app = FastAPI(title="Qwen3 Reranker Service")
class RerankRequest(BaseModel):
    query: str
    documents: List[str]
    instruction: str | None = None
class RerankResponse(BaseModel):
    scores: List[float]
    
@app.post("/rerank", response_model=RerankResponse)
def rerank(req: RerankRequest):
    prompts = build_prompts(
        req.query,
        req.documents,
        req.instruction
    )
    scores = compute_scores(prompts)
    return {"scores": scores}
