"""过滤执行模块 - 负责过滤任务的并发执行。

每个 FilterTask 对应一条过滤任务，执行器调用模型判断该任务是否通过。
模型返回 JSON：
{
  "result": "通过"/"不通过",
  "reason": "...",
  "tool_name_match": 0/1,
  "tool_description_match": 0/1,
  "parameter_match": 0/1,
  "example_query_match": 0/1
}
"""
import hashlib
import json
import logging
import re
from datetime import datetime

from core_filter.filter_slot_builder import replace_slots, build_filter_slot_values
from util import strip_strings
from models.task import FilterTask

logger = logging.getLogger(__name__)


class FilterExecutor:
    """过滤任务执行器，负责执行单条过滤任务。"""

    def __init__(self, post_deepseek_v2_func, load_prompt_template_func, filter_writer, state_manager=None, max_retries: int = 3):
        self._post_deepseek_v2 = post_deepseek_v2_func
        self._load_prompt_template_func = load_prompt_template_func
        self._writer = filter_writer
        self._state_manager = state_manager
        self._max_retries = max_retries

    def execute(self, task: FilterTask) -> dict:
        """执行单个过滤任务，返回过滤结果。

        流程：
        1. 构建 prompt（用 QUERY + TOOLS_LIST 槽位）
        2. 调用模型，解析 JSON 结果（含4个match维度）
        3. 通过/不通过 → 统一收集到 writer（带 filter_result 字段区分）
        4. 异常 → 也收集到 writer（filter_result=异常，附带 error 信息）

        本方法不向外抛异常：已写 writer+统计的路径通过 _processed_result
        标记避免被外层兜底重复处理。
        """
        record = task.record
        mode = task.mode
        model_name = task.model_name
        model_value = task.model_value
        tools_list = task.tools_list
        stage = task.stage
        tool_apis = task.tool_apis

        query = record.get("query", "")
        tool_names = record.get("tool_names", [])

        logger.info(f"[mode={mode} | tools={tool_names} | model={model_name}] 过滤任务启动 | stage={stage} | query={query[:50]}...")

        # 标记：已写 writer + 统计后的结果。若尾部代码抛异常，外层 except
        # 据此跳过重复统计，直接返回已有结果。
        _processed_result = None

        try:
            # 加载 prompt 模板
            prompt_template = self._load_prompt_template_func(mode)

            # 构建 prompt（过滤用 QUERY + TOOLS_LIST 槽位）
            slot_values = build_filter_slot_values(query, tools_list)
            try:
                prompt = replace_slots(prompt_template, slot_values)
            except ValueError as e:
                logger.error(f"[mode={mode} | tools={tool_names} | model={model_name}] 槽位替换失败 | error={e}")
                result = {"result": "异常", "reason": f"槽位替换失败: {e}",
                          "tool_name_match": 0, "tool_description_match": 0,
                          "parameter_match": 0, "example_query_match": 0}
                self._write_result(record, mode, model_name, stage, tool_apis, "", "", result)
                if self._state_manager:
                    self._state_manager.add_error(mode, model_name)
                    self._state_manager.add_error_record(mode, model_name, self._record_summary(record), f"槽位替换失败: {e}")
                _processed_result = result
                return result

            prompt_hash = hashlib.md5(prompt.encode("utf-8")).hexdigest()

            # 重试循环
            success = False
            attempt = 0
            result_data = None
            rt_val = ""

            for attempt in range(self._max_retries):
                try:
                    rt_val, _, times, status = self._post_deepseek_v2(prompt, model_name, model_value)
                    rt_val = re.sub(r"^```(?:json)?\s*|\s*```$", "", rt_val.strip())

                    data = json.loads(rt_val)
                    data = strip_strings(data)

                    result_str = data.get("result", "")
                    if result_str not in ("通过", "不通过"):
                        raise ValueError(f"result 值无效: '{result_str}'，应为 '通过' 或 '不通过'")

                    result_data = {
                        "result": result_str,
                        "reason": data.get("reason", ""),
                        "tool_name_match": _parse_match(data.get("tool_name_match")),
                        "tool_description_match": _parse_match(data.get("tool_description_match")),
                        "parameter_match": _parse_match(data.get("parameter_match")),
                        "example_query_match": _parse_match(data.get("example_query_match")),
                    }
                    success = True
                    break

                except (json.JSONDecodeError, ValueError) as e:
                    logger.warning(f"[mode={mode} | tools={tool_names} | model={model_name}] JSON解析失败 | 第{attempt+1}次 | error={e} | rt_val={rt_val[:200]}...")
                    if self._state_manager:
                        self._state_manager.add_failed_attempt(mode, model_name)
                    if attempt < self._max_retries - 1:
                        continue
                except Exception as e:
                    logger.warning(f"[mode={mode} | tools={tool_names} | model={model_name}] 调用失败 | 第{attempt+1}次 | error={e}")
                    if self._state_manager:
                        self._state_manager.add_failed_attempt(mode, model_name)
                    if attempt < self._max_retries - 1:
                        continue

            # 处理结果
            if not success:
                # 全部重试失败 → 视为异常
                logger.error(f"[mode={mode} | tools={tool_names} | model={model_name}] 全部重试失败 | 放弃")
                result = {"result": "异常", "reason": f"模型调用失败，重试{self._max_retries}次未成功",
                          "tool_name_match": 0, "tool_description_match": 0,
                          "parameter_match": 0, "example_query_match": 0}
                self._write_result(record, mode, model_name, stage, tool_apis, prompt, prompt_hash, result)
                if self._state_manager:
                    self._state_manager.add_error(mode, model_name)
                    self._state_manager.add_error_record(mode, model_name, self._record_summary(record), f"重试{self._max_retries}次失败")
                _processed_result = result
                return result

            # 成功
            if self._state_manager:
                self._state_manager.add_successful_attempt(mode, model_name)

            if result_data["result"] == "通过":
                self._write_result(record, mode, model_name, stage, tool_apis, prompt, prompt_hash, result_data)
                if self._state_manager:
                    self._state_manager.add_pass(mode, model_name)
            else:
                self._write_result(record, mode, model_name, stage, tool_apis, prompt, prompt_hash, result_data)
                if self._state_manager:
                    self._state_manager.add_fail(mode, model_name)
                    self._state_manager.add_fail_record(mode, model_name, self._record_summary(record), result_data["reason"])

            _processed_result = result_data
            logger.info(f"[mode={mode} | tools={tool_names} | model={model_name}] 过滤完成 | result={result_data['result']}")
            return result_data

        except Exception as e:
            # 最外层兜底：execute 不向外抛异常
            if _processed_result is not None:
                # 已写 writer + 统计，仅尾部代码（如 logger）抛异常，不重复统计
                logger.error(f"[mode={mode} | tools={tool_names} | model={model_name}] execute 尾部异常（已处理，跳过重复统计）| error={e}")
                return _processed_result
            # 未处理异常，走兜底
            return self.handle_uncaught_error(task, e)

    def handle_uncaught_error(self, task: FilterTask, error: Exception) -> dict:
        """处理 execute 中未被捕获的异常（调度器兜底）。

        构造异常记录写入 writer，并更新 state_manager，
        确保 total = pass + fail + error 始终成立。
        """
        record = task.record
        mode = task.mode
        model_name = task.model_name
        stage = task.stage
        tool_apis = task.tool_apis

        logger.error(f"[mode={mode} | tools={record.get('tool_names', [])} | model={model_name}] 未捕获异常 | error={error}")

        result = {
            "result": "异常",
            "reason": f"任务未捕获异常: {error}",
            "tool_name_match": 0,
            "tool_description_match": 0,
            "parameter_match": 0,
            "example_query_match": 0,
        }
        self._write_result(record, mode, model_name, stage, tool_apis, "", "", result)
        if self._state_manager:
            self._state_manager.add_error(mode, model_name)
            self._state_manager.add_error_record(
                mode, model_name, self._record_summary(record), f"未捕获异常: {error}"
            )
        return result

    def _write_result(self, record: dict, mode: str, model_name: str, stage: str,
                      tool_apis: str, prompt: str, prompt_hash: str, result: dict):
        """收集过滤结果到 writer（通过/不通过统一收集）。"""
        output_record = dict(record)
        output_record["filter_mode"] = mode
        output_record["filter_model"] = model_name
        output_record["filter_stage"] = stage
        output_record["filter_result"] = result["result"]
        output_record["filter_reason"] = result.get("reason", "")
        output_record["tool_apis"] = tool_apis
        output_record["tool_name_match"] = result.get("tool_name_match", 0)
        output_record["tool_description_match"] = result.get("tool_description_match", 0)
        output_record["parameter_match"] = result.get("parameter_match", 0)
        output_record["example_query_match"] = result.get("example_query_match", 0)
        output_record["filter_prompt_hash"] = prompt_hash
        output_record["filter_time"] = datetime.utcnow().isoformat()
        self._writer.append(output_record, prompt=prompt)

    def _record_summary(self, record: dict) -> dict:
        """提取 record 摘要（用于统计）。"""
        return {
            "query": record.get("query", ""),
            "tool_names": record.get("tool_names", []),
            "row_index": record.get("row_index", ""),
        }

def _parse_match(val) -> int:
    """解析 match 值：1=匹配，0=不匹配，-1=不适用（工具定义中不存在该项定义）。
                                                                                                                
    遵循 P7 prompt 语义：-1 表示该维度不参与通过/不通过判定。
    无法识别的值保守处理为 0（不匹配）。                                                                          
    """         
    # 注意：bool 必须在 int/float 之前判断，因为 isinstance(True, int) 也为 True
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, float)):
        if val < 0:
            return -1
        return 1 if val >= 1 else 0                                                                               
    if isinstance(val, str):
        s = val.strip()                                                                                           
        if s in ("-1", "不适用", "不检查"):
            return -1
        if s in ("1", "true", "True", "匹配"):
            return 1
        return 0
    return 0