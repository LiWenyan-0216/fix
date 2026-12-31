#!/usr/bin/env python3
"""
实体不存在-功能不存在数据生成脚本

基于设备工具映射，生成设备中不支持的功能的Query测试数据。
例如：设备是空气净化器，但用户查询了"加湿功能"（该功能不存在）

输入：device_tools_mapping.json，包含设备及其支持的工具列表
输出：jsonl 文件，每行包含原始设备信息和生成的不支持功能Query
"""

import json
import logging
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

# 添加 Z_DATA_GEN 到路径
sys.path.insert(0, "/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN")
from third_AI import call_ai_api
from util import strip_strings

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            os.path.join(os.path.dirname(__file__), f"function_not_exist_gen_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
            encoding='utf-8'
        )
    ]
)
logger = logging.getLogger(__name__)

# 加载模型配置
THIRD_AI_CONFIG_PATH = "/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/config/third_AI_config.json"
with open(THIRD_AI_CONFIG_PATH, "r", encoding="utf-8") as f:
    MODEL_CONFIG = json.load(f)

# 默认使用 gpt-5.4
DEFAULT_MODEL = "gpt-5.4"


# ==================== 提示词模板 ====================

PROMPT_TEMPLATE = """
你是一个智能家居设备查询测试数据生成助手。你的任务是基于设备信息和支持的功能列表，生成 {num_queries} 条用于测试"功能不存在"场景的查询。

## 设备信息
- 设备名称: {device_name}
- 位置: {area_name}
- 品牌/制造商: {manufacture_name}

## 设备支持的功能列表
{supported_functions}

## 任务说明
生成用户查询，这些查询要求设备执行**不支持的功能**。查询必须：
1. 明确指向该设备（使用设备名称、位置、品牌等信息）
2. 要求执行该设备**不支持**的功能
3. 功能必须是合理的智能家居功能，但不能是该设备实际支持的功能
4. 查询要自然、口语化，像真实用户的表达

## 不支持功能的示例
- 设备是"空气净化器"，支持开关、模式、风速等，但用户查询："打开空气净化器的加湿功能"
- 设备是"扫地机"，支持清扫、回充等，但用户查询："让扫地机播放音乐"
- 设备是"空调"，支持开关、温度、模式等，但用户查询："打开空调的空气净化功能"（如果空调不支持此功能）

## 生成规则
1. 每条查询必须明确包含目标设备（设备名称或别称）
2. 每条查询必须包含至少一项设备识别信息（位置、品牌、类型等）
3. 查询的功能必须是该设备**不支持**的
4. 查询的功能必须是合理的智能家居功能，不能是荒谬的功能
5. 查询要多样化，避免重复句式
6. 每条查询必须是单行字符串，禁止换行

## 输出格式
必须严格输出JSON数组：
```json
[
  {{
    "query": "用户查询文本",
    "unsupported_function": "不支持的功能名称",
    "explanation": "为什么该功能不支持的说明"
  }},
  ...
]
```

## 输出要求
1. 数组必须包含恰好 {num_queries} 个元素
2. 每个元素必须包含 query、unsupported_function、explanation 三个字段
3. query 必须是单行字符串
4. 只能输出JSON数组，不得输出任何额外内容

请生成 {num_queries} 条不支持功能的查询：
"""


# ==================== 数据生成 ====================

def load_device_tools_mapping(json_path: str) -> list:
    """
    从 JSON 文件读取设备工具映射

    Args:
        json_path: JSON 文件路径

    Returns:
        设备工具映射列表
    """
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def format_supported_functions(tools: list) -> str:
    """
    格式化设备支持的功能列表

    Args:
        tools: 工具列表

    Returns:
        格式化后的功能列表字符串
    """
    lines = []
    for i, tool in enumerate(tools, 1):
        tool_desc = tool.get("tool_description", "")
        lines.append(f"{i}. {tool_desc}")
    return "\n".join(lines)


def generate_unsupported_functions_for_device(
    device_info: dict,
    num_queries_per_call: int = 5,
    total_queries: int = None,
    max_retries: int = 3,
    model_name: str = None,
) -> list:
    """
    为单个设备生成不支持功能的查询，支持多轮调用凑够总数

    Args:
        device_info: 设备信息字典
        num_queries_per_call: 每次 LLM 调用生成的查询数量
        total_queries: 该设备总共需要生成的查询数量，None 表示只调用一次（等于 num_queries_per_call）
        max_retries: 每次调用的最大重试次数
        model_name: 使用的模型名称，None 表示使用 DEFAULT_MODEL

    Returns:
        生成的查询记录列表
    """
    if model_name is None:
        model_name = DEFAULT_MODEL

    device_name = device_info.get("deviceName", "")
    area_name = device_info.get("areaName", "")
    manufacture_name = device_info.get("manufactureName", "")
    tools = device_info.get("tools", [])

    if not tools:
        logger.warning(f"设备 {device_name} 没有工具列表")
        return []

    # 如果没指定 total_queries，只调用一次
    if total_queries is None:
        total_queries = num_queries_per_call

    supported_functions = format_supported_functions(tools)

    all_records = []
    round_num = 0

    while len(all_records) < total_queries:
        round_num += 1
        # 本轮需要生成的数量（最后一轮可能不需要那么多）
        remaining = total_queries - len(all_records)
        batch_size = min(num_queries_per_call, remaining)

        prompt = PROMPT_TEMPLATE.format(
            device_name=device_name,
            area_name=area_name,
            manufacture_name=manufacture_name,
            supported_functions=supported_functions,
            num_queries=batch_size,
        )

        success = False
        for attempt in range(1, max_retries + 1):
            try:
                content, _, time_cost, status_code = call_ai_api(prompt, model_name, MODEL_CONFIG[model_name])
                logger.info(f"设备 {device_name} 第 {round_num} 轮第 {attempt} 次尝试，耗时 {time_cost:.2f}s")

                # 解析 JSON
                content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())

                if not content:
                    logger.error(f"设备 {device_name} 第 {round_num} 轮第 {attempt} 次 API 返回空内容")
                    if attempt < max_retries:
                        continue

                try:
                    data = json.loads(content)
                except json.JSONDecodeError as e:
                    logger.error(f"JSON 解析失败，原始内容前 500 字符: {content[:500]}")
                    if attempt < max_retries:
                        continue
                    break

                if not isinstance(data, list):
                    logger.error(f"返回数据不是数组格式")
                    if attempt < max_retries:
                        continue
                    break

                # 构建返回结果
                for item in data:
                    if "query" in item and "unsupported_function" in item and "explanation" in item:
                        result = {
                            "device_key": device_info.get("device_key", ""),
                            "device_name": device_name,
                            "area_name": area_name,
                            "manufacture_name": manufacture_name,
                            "query": item["query"],
                            "unsupported_function": item["unsupported_function"],
                            "explanation": item["explanation"],
                            "model_name": model_name,
                            "times": time_cost,
                            "status": status_code,
                            "created_at": datetime.now().isoformat(),
                        }
                        all_records.append(result)
                    else:
                        logger.warning(f"查询格式不完整: {item}")

                success = True
                break

            except Exception as e:
                logger.warning(f"设备 {device_name} 第 {round_num} 轮第 {attempt} 次调用异常: {e}")
                if attempt >= max_retries:
                    logger.error(f"设备 {device_name} 第 {round_num} 轮重试 {max_retries} 次后仍失败")

        # 如果本轮失败，跳出循环避免死循环
        if not success:
            logger.error(f"设备 {device_name} 第 {round_num} 轮失败，停止生成")
            break

    return all_records


def generate_all_unsupported_functions(
    input_json: str,
    output_jsonl: str,
    total_queries_per_device: int = 10,
    num_queries_per_call: int = 5,
    max_workers: int = 10,
    model_name: str = None,
):
    """
    批量生成所有设备的不支持功能查询

    Args:
        input_json: 输入 JSON 文件路径
        output_jsonl: 输出 JSONL 文件路径
        total_queries_per_device: 每个设备总共生成的查询数量
        num_queries_per_call: 每次 LLM 调用生成的查询数量
        max_workers: 最大线程数
        model_name: 使用的模型名称，None 表示使用 DEFAULT_MODEL

    示例:
        total_queries_per_device=10, num_queries_per_call=5
        则每个设备调用 LLM 2 次 (10/5=2)
    """
    # 读取设备工具映射
    logger.info(f"读取设备工具映射: {input_json}")
    devices = load_device_tools_mapping(input_json)
    logger.info(f"共加载 {len(devices)} 个设备")
    logger.info(f"每个设备总共生成 {total_queries_per_device} 条，每次调用生成 {num_queries_per_call} 条")
    logger.info(f"预计每个设备调用 {total_queries_per_device // num_queries_per_call} 次")

    # 创建输出目录
    os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)

    # 多线程生成，实时写入文件
    total_success = 0
    total_failed = 0

    with open(output_jsonl, "w", encoding="utf-8") as f_out:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    generate_unsupported_functions_for_device,
                    device,
                    num_queries_per_call,
                    total_queries_per_device,
                    3,  # max_retries
                    model_name,
                ): device
                for device in devices
            }

            for i, future in enumerate(as_completed(futures), 1):
                device = futures[future]
                device_name = device.get("deviceName", "")
                try:
                    results = future.result()
                    if results:
                        for result in results:
                            f_out.write(json.dumps(result, ensure_ascii=False) + "\n")
                        f_out.flush()
                        total_success += len(results)
                        logger.info(f"[{i}/{len(devices)}] 设备 {device_name} 生成 {len(results)} 条查询")
                    else:
                        total_failed += 1
                        logger.warning(f"[{i}/{len(devices)}] 设备 {device_name} 生成失败")
                except Exception as e:
                    total_failed += 1
                    logger.error(f"[{i}/{len(devices)}] 设备 {device_name} 异常: {e}")

    # 统计
    logger.info(f"生成完成！")
    logger.info(f"  成功生成查询数: {total_success}")
    logger.info(f"  失败设备数: {total_failed}")
    logger.info(f"  输出文件: {output_jsonl}")


if __name__ == "__main__":
    # 配置参数
    model_name = "doubao-seed-2.0-pro"
    input_file = r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260821_设备生成/device_tools_mapping.json"
    output_file = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260821_设备生成/实体不存在-功能不存在数据/设备功能不存在_260821_{model_name}.jsonl"

    # 执行生成
    generate_all_unsupported_functions(
        input_json=input_file,
        output_jsonl=output_file,
        total_queries_per_device=10,
        num_queries_per_call=5,
        max_workers=20,
        model_name=model_name,
    )
