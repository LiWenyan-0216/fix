"""过滤调度器模块 - 负责过滤任务的并发执行。

和 core/scheduler.py 类似，但适配过滤任务：
  - 过滤任务不涉及 remaining 计数
  - 结果直接写入 pass/fail 文件
"""
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger(__name__)


class FilterScheduler:
    """负责过滤任务调度和执行。"""

    def __init__(self, executor_cls: type[ThreadPoolExecutor], max_workers: int):
        self._executor_cls = executor_cls
        self._max_workers = max_workers

    def run(self, tasks: list, filter_executor, state_manager=None, stage_name="") -> list:
        """执行所有过滤任务。

        Args:
            tasks: FilterTask 列表
            filter_executor: FilterExecutor 实例
            state_manager: FilterStateManager 实例（可选）
            stage_name: 阶段名称（用于日志）

        Returns:
            每个任务的过滤结果列表 [(task, result_dict), ...]
        """
        if not tasks:
            logger.info(f"[过滤调度] {stage_name} | 无任务")
            return []

        logger.info(f"[过滤调度] {stage_name} | 任务数={len(tasks)} | 并发线程={self._max_workers}")
        results = []

        with self._executor_cls(max_workers=self._max_workers) as executor:
            future_to_task = {
                executor.submit(filter_executor.execute, task): task
                for task in tasks
            }

            for future in as_completed(future_to_task):
                task = future_to_task[future]
                try:
                    result = future.result()
                    results.append((task, result))
                except Exception as e:
                    logger.error(f"[过滤调度] 任务异常 | {stage_name} | [{task.mode}] tools={task.record.get('tool_names', '?')} | model={task.model_name} | error={e}")
                    # 兜底处理：确保异常任务也写入结果和统计，保持 total = pass + fail + error
                    try:
                        result = filter_executor.handle_uncaught_error(task, e)
                    except Exception as inner_e:
                        logger.error(f"[过滤调度] 兜底处理也失败 | {stage_name} | error={inner_e}")
                        result = {"result": "异常", "reason": f"任务异常: {e}（兜底失败: {inner_e}）"}
                    results.append((task, result))

        # 统计汇总
        if state_manager:
            stats = state_manager.get_statistics()
            passed = sum(stats["pass"].values())
            failed = sum(stats["fail"].values())
            errors = sum(stats["error"].values())
            logger.info(f"[过滤调度] {stage_name} 完成 | 通过={passed} | 不通过={failed} | 异常={errors}")

        return results
