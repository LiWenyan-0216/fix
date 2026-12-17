"""调度器模块 - 负责任务的并发执行和结果收集。"""
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger(__name__)


class Scheduler:
    """负责任务调度和执行。"""

    def __init__(self, executor_cls: type[ThreadPoolExecutor], max_workers: int):
        """初始化调度器。

        Args:
            executor_cls: 线程池执行器类（通常是 ThreadPoolExecutor）
            max_workers: 最大并发线程数
        """
        self._executor_cls = executor_cls
        self._max_workers = max_workers

    def run_phase(self, tasks: list, task_executor, state_manager, stage_name="") -> list:
        """执行一个阶段的任务列表。
        使用线程池并发执行所有任务，等待所有任务完成后返回结果。
        Args:
            tasks: 任务列表（Task 对象列表）
            task_executor: TaskExecutor 实例，用于执行单个任务
            state_manager: StateManager 实例，用于更新剩余数量和成功计数
            stage_name: 阶段名称（用于日志，如"第一阶段（主生成）"）
        Returns:
            每个任务的生成结果列表 [(task, generated_count), ...]
        """
        # 如果没有任务，直接返回空列表
        if not tasks:
            return []

        # 记录阶段开始信息
        logger.info(f"[调度] {stage_name} | 任务数={len(tasks)} | 并发线程={self._max_workers}")
        results = []

        # 创建线程池并执行所有任务
        with self._executor_cls(max_workers=self._max_workers) as executor:
            # 提交所有任务到线程池，建立 future -> task 的映射
            future_to_task = {
                executor.submit(task_executor.execute, task): task
                for task in tasks
            }

            # 等待所有任务完成（as_completed 会在任务完成时立即返回）
            for future in as_completed(future_to_task):
                try:
                    # 获取任务执行结果（实际生成的 query 数量）
                    generated = future.result()
                    task = future_to_task[future]

                    # 更新状态管理器：减少剩余数量、增加模式成功计数
                    state_manager.subtract_remaining(task.tool["name"], generated)
                    state_manager.add_mode_success(task.tool["name"], task.mode, generated)

                    # 记录结果
                    results.append((task, generated))
                except Exception as e:
                    # 任务执行异常，记录错误日志
                    task = future_to_task[future]
                    logger.error(f"[调度] 任务异常 | {stage_name} | [{task.mode}] tool={task.tool['name']} | model={task.model_name} | error={e}")

        # 返回所有任务的结果
        return results
