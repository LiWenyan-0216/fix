#!/usr/bin/env python3
"""
实体不存在-设备不存在数据生成脚本

基于用户查询，生成三种不匹配场景的测试数据：
1. device_mismatch: 设备品类不匹配
2. location_mismatch: 位置不匹配
3. brand_mismatch: 品牌不匹配

输入：jsonl 文件，每行包含 query 字段
输出：jsonl 文件，每行包含 original_query 和三种不匹配场景的测试数据
"""

import json
import logging
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import pandas as pd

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
            os.path.join(os.path.dirname(__file__), f"mismatch_gen_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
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
你是一个智能家居设备查询测试数据生成助手。你的任务是基于用户查询，生成 3 条用于测试"设备品类、位置、品牌/制造商不匹配"场景的查询。

## 识别规则
识别原始查询中的：
- 设备品类：核心设备大类，如冰箱、空气净化器、扫地机、养生壶、电饭煲、风扇、灯、网关、插座、香氛机、空调、洗干一体机、洗碗机等
- 位置：代表设备可能存在与家中、房屋中的某个地方，，例如，客厅、厨房、卧室、书房、卫生间等
- 品牌/制造商：Hisense（海信）、树新风、Dreametech™、小米（Xiaomi）、知吾煮、星月、Yeelight、Gosund、Midea等
- 操作意图：如打开、关闭、调节、查询状态等
型号、功能描述和产品系列不属于设备品类。例如，"海信 K3 全效空气净化器"中，"空气净化器"是设备品类，"海信"是品牌，"K3"是型号，"全效"是功能描述。
设备、位置、品牌/制造商均可能存在中英文、简称、别称或口语化表达，需进行归一化识别，并映射到系统设备清单中的标准名称。

## 生成规则
三条查询均须保持原始查询的操作意图不变，且每条仅制造一种主要不匹配：
1. device_mismatch
- 将设备品类替换为系统设备清单中不存在的其他常见智能家居设备。例如：窗帘、电视、加湿器、智能门锁等。不得替换为原设备的同类设备。
- 替换后的不存在设备必须能在现实中执行该操作，并符合其正常功能和使用场景。
- 由于替换后的设备不存在，用户查询中涉及的位置、品牌/制造商、型号及功能描述等附加信息均可省略、保留或修改。
- explanation 必须说明：替换后的设备不在系统支持列表中。

2. location_mismatch
- 使用系统中存在的原设备，设备品牌正确。
- 将位置改为与该设备实际位置不一致的常见房间位置。
- 原查询未包含位置时，也需补充一个错误位置。
- explanation 必须说明设备实际位置和查询位置。

3. brand_mismatch
- 使用系统中存在的原设备及其正确位置。
- 将品牌改为与该设备实际品牌不一致的品牌。
- 原查询未包含品牌时，也需补充一个错误品牌。
- explanation 必须说明设备实际品牌和查询品牌。

## 系统设备清单
{device_list}

## 用户输入
用户 Query: {query}

## 仅输出合法 JSON，不要输出其他内容。输出格式为
{{
  "device_mismatch": {{
    "query": "设备品类不匹配的测试查询",
    "explanation": "原因说明"
  }},
  "location_mismatch": {{
    "query": "位置不匹配的测试查询",
    "explanation": "原因说明"
  }},
  "brand_mismatch": {{
    "query": "品牌不匹配的测试查询",
    "explanation": "原因说明"
  }}
}}

开始生成:"""


# ==================== 数据生成 ====================

def load_device_list(excel_path: str) -> str:
    """
    从 Excel 文件读取设备清单并格式化

    Args:
        excel_path: Excel 文件路径

    Returns:
        格式化后的设备清单字符串
    """
    df = pd.read_excel(excel_path)
    lines = []
    for _, row in df.iterrows():
        device_name = row['deviceName']
        area_name = row['areaName']
        manufacture_name = row['manufactureName']
        lines.append(f"设备名称: {device_name} ; 位置: {area_name} ; 品牌: {manufacture_name}")
    return "\n".join(lines)


def generate_mismatch_for_query(
    query: str,
    device_list: str,
    max_retries: int = 3,
    model_name: str = None,
) -> dict:
    """
    为单个用户查询生成三种不匹配场景的测试数据

    Args:
        query: 用户原始查询
        max_retries: 最大重试次数
        model_name: 使用的模型名称，None 表示使用 DEFAULT_MODEL

    Returns:
        包含 original_query 和三种不匹配场景的字典，失败时返回 None
    """
    if model_name is None:
        model_name = DEFAULT_MODEL

    prompt = PROMPT_TEMPLATE.format(query=query, device_list=device_list)

    for attempt in range(1, max_retries + 1):
        try:
            content, _, time_cost, status_code = call_ai_api(prompt, model_name, MODEL_CONFIG[model_name])
            logger.info(f"查询 '{query}' 第 {attempt} 次尝试，耗时 {time_cost:.2f}s")

            # 解析 JSON
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())

            if not content:
                logger.error(f"查询 '{query}' 第 {attempt} 次 API 返回空内容")
                logger.error(f"status_code: {status_code}")
                if attempt < max_retries:
                    continue

            try:
                data = json.loads(content)
            except json.JSONDecodeError as e:
                logger.error(f"JSON 解析失败，原始内容前 500 字符: {content[:500]}")
                if attempt < max_retries:
                    continue
                return None

            data = strip_strings(data)

            # 验证输出格式
            required_keys = ["device_mismatch", "location_mismatch", "brand_mismatch"]
            for key in required_keys:
                if key not in data:
                    logger.warning(f"缺少必要字段: {key}")
                    if attempt < max_retries:
                        continue
                    return None

                if "query" not in data[key] or "explanation" not in data[key]:
                    logger.warning(f"字段 {key} 格式不完整")
                    if attempt < max_retries:
                        continue
                    return None

            # 构建返回结果
            result = {
                "original_query": query,
                "device_mismatch": data["device_mismatch"],
                "location_mismatch": data["location_mismatch"],
                "brand_mismatch": data["brand_mismatch"],
                "model_name": model_name,
                "times": time_cost,
                "status": status_code,
                "created_at": datetime.now().isoformat(),
            }

            return result

        except Exception as e:
            logger.warning(f"查询 '{query}' 第 {attempt} 次调用异常: {e}")
            if attempt >= max_retries:
                logger.error(f"查询 '{query}' 重试 {max_retries} 次后仍失败")
                return None

    return None


def generate_all_mismatches(
    input_jsonl: str,
    output_jsonl: str,
    device_excel_path: str,
    max_workers: int = 10,
    model_name: str = None,
):
    """
    批量生成所有查询的不匹配测试数据

    Args:
        input_jsonl: 输入 JSONL 文件路径，每行包含 query 字段
        output_jsonl: 输出 JSONL 文件路径
        device_excel_path: 设备清单 Excel 文件路径
        max_workers: 最大线程数
        model_name: 使用的模型名称，None 表示使用 DEFAULT_MODEL
    """
    # 读取设备清单
    logger.info(f"读取设备清单: {device_excel_path}")
    device_list = load_device_list(device_excel_path)
    logger.info(f"设备清单加载完成，共 {len(device_list.split(chr(10)))} 个设备")
    # 读取查询列表
    queries = []
    with open(input_jsonl, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                query = data.get("query", "").strip()
                if query:
                    queries.append(query)
                else:
                    logger.warning(f"第 {line_num} 行缺少 query 字段或为空")
            except json.JSONDecodeError as e:
                logger.error(f"第 {line_num} 行 JSON 解析失败: {e}")

    logger.info(f"共加载 {len(queries)} 个用户查询")

    # 创建输出目录
    os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)

    # 多线程生成，实时写入文件
    total_success = 0
    total_failed = 0

    with open(output_jsonl, "w", encoding="utf-8") as f_out:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    generate_mismatch_for_query,
                    query,
                    device_list,  # 设备清单
                    3,  # max_retries
                    model_name,
                ): query
                for query in queries
            }

            for i, future in enumerate(as_completed(futures), 1):
                query = futures[future]
                try:
                    result = future.result()
                    if result:
                        f_out.write(json.dumps(result, ensure_ascii=False) + "\n")
                        f_out.flush()
                        total_success += 1
                        logger.info(f"[{i}/{len(queries)}] 查询 '{query}' 生成成功")
                    else:
                        total_failed += 1
                        logger.warning(f"[{i}/{len(queries)}] 查询 '{query}' 生成失败")
                except Exception as e:
                    total_failed += 1
                    logger.error(f"[{i}/{len(queries)}] 查询 '{query}' 异常: {e}")

    # 统计
    logger.info(f"生成完成！")
    logger.info(f"  成功: {total_success}")
    logger.info(f"  失败: {total_failed}")
    logger.info(f"  输出文件: {output_jsonl}")


if __name__ == "__main__":
    # 配置参数
    # model_name="ernie-speed-pro-128k"
    model_name="doubao-seed-2.0-pro"
    input_file = r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260821_设备生成/实体不存在-设备不存在待改写数据/query_data_260821_有service_data_ernie-speed-pro-128k.jsonl"
    output_file = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260821_设备生成/实体不存在-设备不存在-改写后数据/query_data_260821_有service_mismatch_data_{model_name}.jsonl"
    device_excel_file = r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260821_设备生成/devices_info.xlsx"
    # 执行生成
    generate_all_mismatches(
        input_jsonl=input_file,
        output_jsonl=output_file,
        device_excel_path=device_excel_file,
        max_workers=100,
        model_name=model_name,
    )

    # # 配置参数
    # model_name="ernie-speed-pro-128k"
    input_file = r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260821_设备生成/实体不存在-设备不存在待改写数据/query_data_260821_无service_data_ernie-speed-pro-128k.jsonl"
    output_file = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260821_设备生成/实体不存在-设备不存在-改写后数据/query_data_260821_无service_mismatch_data_{model_name}.jsonl"
    device_excel_file = r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260821_设备生成/devices_info.xlsx"

    # 执行生成
    generate_all_mismatches(
        input_jsonl=input_file,
        output_jsonl=output_file,
        device_excel_path=device_excel_file,
        max_workers=100,
        model_name=model_name,
    )
