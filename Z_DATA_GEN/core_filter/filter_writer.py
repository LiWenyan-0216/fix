"""过滤结果收集模块 - 线程安全的内存收集器（与生成系统完全解耦）。

设计说明：
  - 过滤结果（通过 + 不通过）全部收集到同一个内存列表
  - 执行结束后由 filter_statistics 统一写入单个 Excel 文件
  - 同时维护一个 prompt 去重映射文件（JSONL，辅助文件）
"""
import json
import logging
import threading
from typing import Dict, Any, List

logger = logging.getLogger(__name__)


class FilterWriter:
    """线程安全的过滤结果收集器。

    所有记录（通过/不通过/异常）都收集到同一个列表，
    最终由调用方统一写入单个 Excel 文件。
    同时维护 prompt 去重映射（辅助文件）。
    """

    def __init__(self, output_path: str):
        """
        Args:
            output_path: 主输出 Excel 路径（用于派生 prompt_map 路径）
        """
        self._output_path = output_path
        self._records: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        # prompt 去重映射：{hash: prompt}
        self._prompt_map: Dict[str, str] = {}
        # prompt_map 辅助文件路径
        if output_path.endswith(".xlsx"):
            self._prompt_map_path = output_path[:-5] + "_prompt_map.jsonl"
        elif output_path.endswith(".xls"):
            self._prompt_map_path = output_path[:-4] + "_prompt_map.jsonl"
        else:
            self._prompt_map_path = output_path + "_prompt_map.jsonl"

    def append(self, record_dict: Dict[str, Any], prompt: str = None):
        """收集一条过滤记录（通过/不通过/异常统一收集）。

        Args:
            record_dict: 记录字典（含 filter_result 等字段）
            prompt: 对应的 prompt 文本（用于去重映射，可选）
        """
        with self._lock:
            self._records.append(record_dict)
            self._write_prompt_map(record_dict, prompt)

    def get_records(self) -> List[Dict[str, Any]]:
        """获取所有已收集的记录（线程安全快照）。"""
        with self._lock:
            return list(self._records)

    def _write_prompt_map(self, record_dict: Dict[str, Any], prompt: str):
        """写入 prompt 去重映射（内部方法，需在锁内调用）。

        文件 I/O 失败不影响主流程（内存记录已写入）。
        """
        if not prompt:
            return
        prompt_hash = record_dict.get("filter_prompt_hash")
        if prompt_hash and prompt_hash not in self._prompt_map:
            self._prompt_map[prompt_hash] = prompt
            try:
                with open(self._prompt_map_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"hash": prompt_hash, "prompt": prompt}, ensure_ascii=False) + "\n")
            except OSError as e:
                logger.warning(f"prompt_map 写入失败（不影响主流程）| hash={prompt_hash} | error={e}")
