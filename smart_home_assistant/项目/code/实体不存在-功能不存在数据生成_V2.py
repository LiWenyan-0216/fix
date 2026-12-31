#!/usr/bin/env python3
"""
实体不存在-功能不存在数据生成脚本 V2

基于设备工具映射，生成设备中不支持的功能的Query测试数据。
例如：设备是空气净化器，但用户查询了"加湿功能"（该功能不存在）

输入：device_tools_mapping.json，包含设备及其支持的工具列表
输出：jsonl 文件，每行包含原始设备信息和生成的不支持功能Query

V2 版本改进：
- 添加历史 Query 逻辑，避免生成重复的 Query
- 支持边生成边写入，避免数据丢失
- 添加去重检查和去重文件生成
"""

import json
import logging
import os
import re
import sys
import threading
import random
import time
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

PROMPT_TEMPLATE_V1 = """
你是一个智能家居设备查询测试数据生成助手。你的任务是基于设备信息和支持的功能列表，生成 {num_queries} 条用于测试"功能不存在"场景的查询。

## 设备信息
- 设备名称: {device_name}
- 位置: {area_name}
- 品牌/制造商: {manufacture_name}

## 设备支持的功能列表
{supported_functions}

## 已生成的历史 Query
{history_queries}

生成的 Query 不得与历史 Query 重复或高度相似，优先选择历史 Query 未涉及的功能。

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


PROMPT_TEMPLATE = """你是一个智能家居设备查询测试数据生成助手。你的任务是基于设备信息和支持的功能列表，生成 {num_queries} 条用于测试“功能不存在”场景的查询。

## 设备信息
设备名称: {device_name} ; 位置: {area_name} ; 品牌/制造商: {manufacture_name}

说明：
- 设备名称中可能包含品牌、型号或系列名，例如“K3全效空气净化器”。
- 设备类型是从设备名称中识别出的通用类别，用于按语义匹配设备。例如：名称“海信冰箱”中，“海信”为品牌，“冰箱”为设备类型；名称“K3全效空气净化器”中，“K3全效”为型号/产品信息，“空气净化器”为设备类型。
- 位置代表设备在家中、房屋内所在的可能合理具体区域，例如厨房、卧室等。

## 设备支持的功能列表
{supported_functions}

## 已生成的历史 Query
{history_queries}

生成的 Query 不得与历史 Query 重复或高度相似，优先选择历史 Query 未涉及的功能。

## 生成规则
1. 生成的查询必须要求该设备执行**不支持的功能**；该功能应是对应设备类型合理的智能家居功能，但不能是荒谬或明显不符合设备用途的功能，也不能是设备支持的功能列表中的功能。
- 在判断某项功能是否不支持前，必须对“设备支持的功能列表”进行语义理解和归一化，不得仅做字面匹配，也不得因翻译、别名、缩写、同义词或不同命名等差异，将实际上已支持的功能误判为不支持。若待生成的功能与已支持功能在语义上等价、可由其直接实现，或属于其已覆盖的能力范围，则视为“已支持”，不得生成。
- 若设备支持显示、展示某项实时状态/指标，则“查询”“查看”“获取”该实时状态或指标通常视为可由已有显示能力直接体现，不得作为不支持功能生成。
- 例如：“颗粒物25”“PM2.5”通常表示 PM2.5 空气质量指标；如果功能列表中已支持其中任一种表达，则不得将其他表达作为不支持功能生成。
- 不得将设备已支持功能的无效参数、超出范围的参数值，作为“不支持功能”生成查询。若设备支持某项功能，即使用户指定的参数不在该功能的可选范围内，也不属于“功能不存在”场景，禁止生成此类 Query。
- 例如：调节风速，且档位范围为 0～6 档时，不得生成“把风速调到 7 档”作为不支持功能 Query；设备支持设置温度范围为 16～30℃ 时，不得生成“把空调设为 35℃”作为不支持功能 Query。
2. 每条查询必须包含从设备名称中识别出的**设备类型**，以明确指向目标设备。
3. 除设备类型外，可结合位置、品牌/制造商、型号/系列名(如果设备信息中存在)等附加信息进行指代；50%的查询结合**0 项**附加信息，35%优先结合 **1 项**附加信息，15%最多结合 **2 项**。仅在设备信息中存在且表达自然时使用，不得机械拼接。
4. 查询应符合真实用户的口语习惯，避免重复表达同一信息，避免同时堆砌位置、品牌、型号、完整设备名称和设备类型。例如，避免生成“卧室的Yeelight卧室灯”、“卧室树新风K3全效空气净化器”这类表达。
5. 查询要自然、口语化，像真实用户的表达；设备、品牌、位置、功能等等表述应尽量多样化，可使用同义词替换、不同语序及不同句式表达等，避免重复。
6. 每条查询必须是单行字符串，禁止换行。

## 不支持功能的示例
- 设备是“空气净化器”，支持开关、风速、模式、摇头、负离子、紫外线杀菌等，但不支持加湿功能，用户查询：“打开空气净化器的加湿功能”
- 设备是“扫地机”，支持清扫、回充等，但不支持实时监控功能，用户查询：“打开客厅扫地机的实时监控画面”
- 设备是“空调”，支持开关、温度、模式、风速等，但不支持屏幕显示控制功能，用户查询：“海信空调熄灭面板显示屏”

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
5. 生成前逐条自检：query 中请求的能力必须是设备真正不具备的功能；如果只是已支持功能的参数不合法、参数超范围或表达方式不同，则不得输出该条数据，必须重新生成。

请生成 {num_queries} 条不支持功能的查询："""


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
    max_retries: int = 5,
    model_name: str = None,
    output_file=None,
    file_lock=None,
    history: dict = None,
    history_lock: threading.Lock = None,
    windows: int = 20,
) -> list:
    """
    为单个设备生成不支持功能的查询，支持多轮调用凑够总数，边生成边写入

    Args:
        device_info: 设备信息字典
        num_queries_per_call: 每次 LLM 调用生成的查询数量
        total_queries: 该设备总共需要生成的查询数量，None 表示只调用一次（等于 num_queries_per_call）
        max_retries: 每次调用的最大重试次数
        model_name: 使用的模型名称，None 表示使用 DEFAULT_MODEL
        output_file: 输出文件对象，用于实时写入
        file_lock: 文件锁，用于多线程安全写入
        history: 历史 Query 字典，用于避免重复
        history_lock: 历史 Query 的线程锁
        windows: 历史窗口大小，保留最近的 N 条 Query

    Returns:
        生成的查询记录列表
    """
    if model_name is None:
        model_name = DEFAULT_MODEL

    device_name = device_info.get("deviceName", "")
    area_name = device_info.get("areaName", "")
    manufacture_name = device_info.get("manufactureName", "")
    tools = device_info.get("tools", [])

    # 获取设备唯一标识，用于隔离历史 Query
    device_key = device_info.get("device_key", "") or (
        f"{device_name}|{area_name}|{manufacture_name}"
    )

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

        # 读取历史 Query（只读取当前设备的历史）
        if history is not None and history_lock is not None:
            with history_lock:
                history_queries = list(history.get(device_key, [])[-windows:])
        else:
            history_queries = []

        prompt = PROMPT_TEMPLATE.format(
            device_name=device_name,
            area_name=area_name,
            manufacture_name=manufacture_name,
            supported_functions=supported_functions,
            num_queries=batch_size,
            history_queries=json.dumps(history_queries, ensure_ascii=False) if history_queries else "[]",
        )

        success = False
        for attempt in range(1, max_retries + 1):
            try:
                content, _, time_cost, status_code = call_ai_api(prompt, model_name, MODEL_CONFIG[model_name])
                logger.info(f"设备 {device_name} 第 {round_num} 轮第 {attempt} 次尝试，耗时 {time_cost:.2f}s")

                # 随机睡眠 1~3 秒，防止进程过多
                sleep_time = random.uniform(1, 3)
                time.sleep(sleep_time)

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

                # 构建返回结果并实时写入
                batch_records = []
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
                        batch_records.append(result)
                        all_records.append(result)
                    else:
                        logger.warning(f"查询格式不完整: {item}")

                # 实时写入文件
                if output_file and batch_records:
                    if file_lock:
                        with file_lock:
                            for record in batch_records:
                                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                            output_file.flush()
                    else:
                        for record in batch_records:
                            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                        output_file.flush()

                # 检查是否生成了有效的 Query
                if not batch_records:
                    logger.warning(
                        f"设备 {device_name} 第 {round_num} 轮第 {attempt} 次未生成有效 Query"
                    )
                    if attempt < max_retries:
                        continue
                    break

                # 更新历史 Query（只更新当前设备的历史）
                if history is not None and history_lock is not None:
                    with history_lock:
                        history.setdefault(device_key, [])
                        new_queries = [record["query"] for record in batch_records]
                        history[device_key].extend(new_queries)
                        history[device_key] = history[device_key][-windows:]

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
    windows: int = 20,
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
        windows: 历史 Query 窗口大小，保留最近的 N 条 Query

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
    logger.info(f"历史 Query 窗口大小: {windows}")

    # 创建输出目录
    os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)

    # 多线程生成，实时写入文件
    total_success = 0
    total_failed = 0

    # 创建文件锁，用于多线程安全写入
    file_lock = threading.Lock()

    # 创建历史 Query 字典和线程锁
    history = {}
    history_lock = threading.Lock()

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
                    f_out,  # 传递文件对象
                    file_lock,  # 传递文件锁
                    history,  # 传递历史 Query 字典
                    history_lock,  # 传递历史 Query 线程锁
                    windows,  # 传递窗口大小
                ): device
                for device in devices
            }

            for i, future in enumerate(as_completed(futures), 1):
                device = futures[future]
                device_name = device.get("deviceName", "")
                try:
                    results = future.result()
                    if results:
                        # 数据已经在 generate_unsupported_functions_for_device 中实时写入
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

    # 去重检查和生成去重文件
    logger.info(f"\n开始检查重复并生成去重文件...")

    # 读取所有数据
    all_data = []
    with open(output_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            all_data.append(json.loads(line))

    total_count = len(all_data)

    # 基于 query 字段去重
    seen_queries = set()
    unique_data = []
    duplicate_count = 0

    for item in all_data:
        query = item.get("query", "")
        if query not in seen_queries:
            seen_queries.add(query)
            unique_data.append(item)
        else:
            duplicate_count += 1

    unique_count = len(unique_data)
    duplicate_ratio = (duplicate_count / total_count * 100) if total_count > 0 else 0

    logger.info(f"重复检查完成:")
    logger.info(f"  总查询数: {total_count}")
    logger.info(f"  唯一查询数: {unique_count}")
    logger.info(f"  重复查询数: {duplicate_count}")
    logger.info(f"  重复比例: {duplicate_ratio:.2f}%")

    # 生成去重后的文件
    if duplicate_count > 0:
        # 生成去重文件名
        base_name = os.path.splitext(output_jsonl)[0]
        dedup_file = f"{base_name}_dedup.jsonl"

        # 写入去重后的数据
        with open(dedup_file, "w", encoding="utf-8") as f:
            for item in unique_data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        logger.info(f"  去重文件已生成: {dedup_file}")
    else:
        logger.info(f"  无重复数据，无需生成去重文件")


if __name__ == "__main__":
    # 配置参数
    model_name = "doubao-seed-2.0-pro"
    input_file = r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260821_设备生成/device_tools_mapping.json"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260824/功能不存在数据/设备功能不存在_260824_{model_name}_v2_{timestamp}.jsonl"

    # 执行生成
    generate_all_unsupported_functions(
        input_json=input_file,
        output_jsonl=output_file,
        total_queries_per_device=60,
        num_queries_per_call=5,
        max_workers=14,
        model_name=model_name,
        windows=20,
    )
