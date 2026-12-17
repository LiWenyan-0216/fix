from dataclasses import dataclass
from typing import Optional


@dataclass(slots=True)
class Record:
    """生成记录的数据结构（用于 JSONL 输出）。"""
    mode: str
    model_name: str
    stage: str
    tool_name: str
    tool_description: str
    query: str
    parent_query: Optional[str]
    parent_jsonl_name: Optional[str]
    round_index: int
    retry_count: int
    times: float
    status: str
    prompt_hash: str
    created_at: str
