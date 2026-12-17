"""过滤状态管理模块 - 管理过滤过程中的统计数据。"""
import logging
import threading

logger = logging.getLogger(__name__)


class FilterStateManager:
    """管理过滤过程中的状态（通过数、不通过数、失败数等）。

    所有方法都是线程安全的，使用锁保护数据一致性。
    统计维度：(mode, model_name)
    """

    def __init__(self):
        # 总数
        self._total = 0
        # 通过数 {(mode, model_name): pass_count}
        self._pass_dict = {}
        # 不通过数 {(mode, model_name): fail_count}
        self._fail_dict = {}
        # 异常数（模型调用失败/JSON解析失败等）{(mode, model_name): error_count}
        self._error_dict = {}
        # 成功调用LLM次数 {(mode, model_name): successful_llm_calls}
        self._successful_attempts = {}
        # 失败调用LLM次数（每次LLM调用失败都计数）{(mode, model_name): failed_attempts}
        self._failed_attempts = {}
        # 不通过记录列表 [{record_summary, reason, mode, model_name}]
        self._fail_records = []
        # 异常记录列表 [{record_summary, error, mode, model_name}]
        self._error_records = []
        # 线程锁
        self._lock = threading.Lock()

    def add_total(self, count: int = 1):
        """增加总数。"""
        with self._lock:
            self._total += count

    def add_pass(self, mode: str, model_name: str, count: int = 1):
        """增加通过数。"""
        with self._lock:
            key = (mode, model_name)
            self._pass_dict[key] = self._pass_dict.get(key, 0) + count

    def add_fail(self, mode: str, model_name: str):
        """增加不通过数。"""
        with self._lock:
            key = (mode, model_name)
            self._fail_dict[key] = self._fail_dict.get(key, 0) + 1

    def add_error(self, mode: str, model_name: str):
        """增加异常数。"""
        with self._lock:
            key = (mode, model_name)
            self._error_dict[key] = self._error_dict.get(key, 0) + 1

    def add_successful_attempt(self, mode: str, model_name: str):
        """记录成功调用LLM的次数。"""
        with self._lock:
            key = (mode, model_name)
            self._successful_attempts[key] = self._successful_attempts.get(key, 0) + 1

    def add_failed_attempt(self, mode: str, model_name: str):
        """记录失败调用LLM的次数。"""
        with self._lock:
            key = (mode, model_name)
            self._failed_attempts[key] = self._failed_attempts.get(key, 0) + 1

    def add_fail_record(self, mode: str, model_name: str, record_summary: dict, reason: str):
        """记录不通过的详情。"""
        with self._lock:
            self._fail_records.append({
                "mode": mode,
                "model_name": model_name,
                "record": record_summary,
                "reason": reason,
            })

    def add_error_record(self, mode: str, model_name: str, record_summary: dict, error: str):
        """记录异常的详情。"""
        with self._lock:
            self._error_records.append({
                "mode": mode,
                "model_name": model_name,
                "record": record_summary,
                "error": error,
            })

    def get_statistics(self) -> dict:
        """获取完整统计数据。"""
        with self._lock:
            return {
                "total": self._total,
                "pass": dict(self._pass_dict),
                "fail": dict(self._fail_dict),
                "error": dict(self._error_dict),
                "successful_attempts": dict(self._successful_attempts),
                "failed_attempts": dict(self._failed_attempts),
                "fail_records": list(self._fail_records),
                "error_records": list(self._error_records),
            }
