"""状态管理模块 - 管理生成过程中的各种统计数据。"""
import logging
import threading

logger = logging.getLogger(__name__)


class StateManager:
    """管理生成过程中的状态（剩余数量、成功数量等）。

    所有方法都是线程安全的，使用锁保护数据一致性。
    """

    def __init__(self, tools: list, queries_per_tool: int):
        """初始化状态管理器。

        Args:
            tools: 工具列表（可以是 list[dict] 或 list[str]）
            queries_per_tool: 每个工具的生成目标数量
        """
        # 每个工具剩余需要生成的数量 {tool_name: remaining_count}
        if isinstance(tools, list) and len(tools) > 0:
            # 判断是 list[dict] 还是 list[str]
            if isinstance(tools[0], dict):
                self._remaining_dict = {tool["name"]: queries_per_tool for tool in tools}
            else:
                # list[str]，直接使用
                self._remaining_dict = {tool: queries_per_tool for tool in tools}
        else:
            self._remaining_dict = {}
        # 每个工具+模式的成功数量 {(tool_name, mode): success_count}
        self._mode_success_dict = {}
        # 每个工具+模式+模型的成功数量 {(tool_name, mode, model_name): success_count}
        self._model_mode_success_dict = {}
        # 失败轮数（整轮全部重试失败）{(tool_name, mode, model_name): failure_count}
        self._failure_dict = {}
        # 失败调用次数（每次LLM调用失败都计数）{(tool_name, mode, model_name): failed_attempts_count}
        self._attempt_failure_dict = {}
        # 成功轮数 {(tool_name, mode, model_name): successful_rounds}
        self._successful_rounds = {}
        # 成功生成的query数量 {(tool_name, mode, model_name): success_count}
        self._success_count_dict = {}
        # 成功调用LLM的次数 {(tool_name, mode, model_name): successful_llm_calls}
        self._successful_attempts = {}
        # 改写失败记录列表 [{tool_name, mode, model_name, original_query}]
        self._rewrite_failure_records = []
        # 线程锁，保证并发安全
        self._lock = threading.Lock()

    def get_remaining(self, tool_name: str) -> int:
        """获取某个工具剩余需要生成的数量。"""
        with self._lock:
            return self._remaining_dict.get(tool_name, 0)

    def subtract_remaining(self, tool_name: str, amount: int):
        """减少某个工具的剩余数量（任务完成后调用）。"""
        with self._lock:
            current = self._remaining_dict.get(tool_name, 0)
            self._remaining_dict[tool_name] = max(0, current - amount)

    def get_mode_success(self, tool_name: str, mode: str) -> int:
        """获取某个工具在某个模式下的成功数量。"""
        with self._lock:
            return self._mode_success_dict.get((tool_name, mode), 0)

    def add_mode_success(self, tool_name: str, mode: str, count: int):
        """增加某个工具在某个模式下的成功数量。"""
        with self._lock:
            key = (tool_name, mode)
            self._mode_success_dict[key] = self._mode_success_dict.get(key, 0) + count

    def add_model_mode_success(self, tool_name: str, mode: str, model_name: str, count: int):
        """增加某个工具+模式+模型的成功数量（更细粒度的统计）。"""
        with self._lock:
            key = (tool_name, mode, model_name)
            self._model_mode_success_dict[key] = self._model_mode_success_dict.get(key, 0) + count

    def add_failure(self, tool_name: str, mode: str, model_name: str):
        """添加失败轮数（整轮失败时调用）。"""
        with self._lock:
            key = (tool_name, mode, model_name)
            self._failure_dict[key] = self._failure_dict.get(key, 0) + 1

    def add_attempt_failure(self, tool_name: str, mode: str, model_name: str):
        """添加失败次数（每次 LLM 调用失败时调用，无论最终是否成功）。"""
        with self._lock:
            key = (tool_name, mode, model_name)
            self._attempt_failure_dict[key] = self._attempt_failure_dict.get(key, 0) + 1

    def add_successful_round(self, tool_name: str, mode: str, model_name: str):
        """记录成功轮数。"""
        with self._lock:
            key = (tool_name, mode, model_name)
            self._successful_rounds[key] = self._successful_rounds.get(key, 0) + 1

    def add_success_count(self, tool_name: str, mode: str, model_name: str, count: int):
        """记录成功生成的query数量。"""
        with self._lock:
            key = (tool_name, mode, model_name)
            self._success_count_dict[key] = self._success_count_dict.get(key, 0) + count

    def add_successful_attempt(self, tool_name: str, mode: str, model_name: str):
        """记录成功调用LLM的次数（每次成功调用记为1次，不论返回多少条query）。"""
        with self._lock:
            key = (tool_name, mode, model_name)
            self._successful_attempts[key] = self._successful_attempts.get(key, 0) + 1

    def add_rewrite_failure_record(self, tool_name: str, mode: str, model_name: str, original_query: str):
        """记录改写失败的原始 query（用于统计报告中展示失败详情）。"""
        with self._lock:
            self._rewrite_failure_records.append({
                "tool_name": tool_name,
                "mode": mode,
                "model_name": model_name,
                "original_query": original_query,
            })

    def get_statistics(self) -> dict:
        """获取完整统计数据。

        Returns:
            包含所有统计数据的字典，包括：
            - remaining: 各工具剩余数量
            - mode_success: 各工具+模式的成功数量
            - model_mode_success: 各工具+模式+模型的成功数量
            - failures: 失败轮数
            - attempt_failures: 失败调用次数
            - successful_rounds: 成功轮数
            - success_count: 成功生成的query数量
            - successful_attempts: 成功调用LLM的次数
        """
        with self._lock:
            return {
                "remaining": dict(self._remaining_dict),
                "mode_success": dict(self._mode_success_dict),
                "model_mode_success": dict(self._model_mode_success_dict),
                "failures": dict(self._failure_dict),
                "attempt_failures": dict(self._attempt_failure_dict),
                "successful_rounds": dict(self._successful_rounds),
                "success_count": dict(self._success_count_dict),
                "successful_attempts": dict(self._successful_attempts),
                "rewrite_failure_records": list(self._rewrite_failure_records),
            }
