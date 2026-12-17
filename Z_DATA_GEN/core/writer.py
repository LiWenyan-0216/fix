"""JSONL 文件写入模块。"""
import json
import logging
import threading
from typing import Dict, Any

logger = logging.getLogger(__name__)


class JsonlWriter:
    """线程安全的 JSONL 文件写入器。"""

    def __init__(self, output_path: str):
        self._output_path = output_path
        self._lock = threading.Lock()
        # prompt 去重映射：{hash: prompt}
        self._prompt_map = {}
        self._prompt_map_path = output_path.replace('.jsonl', '_prompt_map.jsonl')

    def append(self, record_dict: Dict[str, Any], prompt: str = None):
        """追加一条记录到 JSONL 文件。

        Args:
            record_dict: 记录字典
            prompt: prompt 原文（可选），传入后会存入去重映射文件
        """
        with self._lock:
            # 如果有 prompt_hash 和 prompt，存入映射表（去重）
            prompt_hash = record_dict.get("prompt_hash")
            if prompt_hash and prompt and prompt_hash not in self._prompt_map:
                self._prompt_map[prompt_hash] = prompt
                # 追加写入映射文件
                with open(self._prompt_map_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"hash": prompt_hash, "prompt": prompt}, ensure_ascii=False) + "\n")

            with open(self._output_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record_dict, ensure_ascii=False) + "\n")
