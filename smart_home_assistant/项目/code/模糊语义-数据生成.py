#!/usr/bin/env python3
"""
模糊语义-数据生成脚本

基于模糊定义（相似 service 映射）和工具定义，生成模糊语义 Query。

输入：
  1. 模糊定义.jsonl：key → 相似 service 映射（带分数）
  2. smart_home_tool_api_merged_260809_split.jsonl：工具定义

输出：jsonl，每行包含：
  query + label1 + label2（两个可混淆的 service 定义）

label 格式：
  {"entityId": "", "domain": "", "service": "", "service_data": {}}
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
            os.path.join(os.path.dirname(__file__), f"ambiguous_data_gen_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
            encoding='utf-8'
        )
    ]
)
logger = logging.getLogger(__name__)

# 加载模型配置
THIRD_AI_CONFIG_PATH = "/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/config/third_AI_config.json"
with open(THIRD_AI_CONFIG_PATH, "r", encoding="utf-8") as f:
    MODEL_CONFIG = json.load(f)

DEFAULT_MODEL = "gpt-5.4"


# ==================== 提示词模板 ====================

PROMPT_TEMPLATE = """你是一个智能家居模糊语义 Query 生成助手。

## 任务
家中有两个功能相似的设备/功能，用户可能用同一个模糊指令指代它们，导致系统无法判断具体是哪一个。请生成这样的模糊 Query。

## 两个可混淆的功能

### 功能 1
{service1_desc}

### 功能 2
{service2_desc}

## 生成规则
1. 生成一个自然、口语化的模糊 Query
2. 这个 Query 必须能同时匹配到功能 1 和功能 2（即用户说完后，系统无法确定是哪个）
3. Query 中不能包含能区分两个功能的关键信息（如具体位置、具体设备名）
4. Query 要像真实用户的表达

## 示例
功能 1：海信冰箱 冷藏室温度设置（厨房）
功能 2：海信冰箱 冷冻室温度设置（厨房）

模糊 Query："把冰箱温度调一下" → 无法判断是冷藏还是冷冻

## 输出格式
只输出一个 JSON 对象：
```json
{{
  "query": "模糊 Query 文本",
  "label1": [{{"entityId": "功能1的entityId", "domain": "功能1的domain", "service": "功能1的service", "service_data": {{...功能1的具体参数值...}}}}],
  "label2": [{{"entityId": "功能2的entityId", "domain": "功能2的domain", "service": "功能2的service", "service_data": {{...功能2的具体参数值...}}}}],
  "reason": "Query模糊的理由"
}}
```

## 输出要求
1. query 必须是单行字符串
2. label1 和 label2 的 entityId、domain、service 必须分别对应功能 1 和功能 2
3. label 的 service_data 必须根据功能的参数定义生成合理的具体参数值（参数值不一定出现在 query 里）
4. 只能输出一个 JSON 对象，不得输出任何额外内容

请生成模糊 Query：
"""


# ==================== 数据加载 ====================

def load_tool_definitions(input_path):
    """
    读取工具定义文件，建立 key → service 信息 映射

    key = function.name + "." + service_key

    Returns:
        key_to_info: {key: {entityId, domain, service, service_data, description, func_desc}}
    """
    key_to_info = {}
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            func = data.get("function", {})
            func_name = func.get("name", "")
            func_desc = func.get("description", "")
            properties = func.get("parameters", {}).get("properties", {})
            # 解析 function.name → domain + entityId
            name_parts = func_name.split('.')
            domain = name_parts[0]
            entity_id = func_name  # entityId = 完整 function.name
            for service_key, service_def in properties.items():
                key = f"{func_name}.{service_key}"
                # 提取 service（enum[0]）
                service_enum = service_def.get("properties", {}).get("service", {}).get("enum", [])
                service = service_enum[0]
                # 提取 service_data（schema）
                service_data = service_def.get("properties", {}).get("service_data", {})
                # 提取 service 描述
                service_desc = service_def.get("properties", {}).get("service", {}).get("description", "")
                key_to_info[key] = {
                    "entityId": entity_id,
                    "domain": domain,
                    "service": service,
                    "service_data": service_data,
                    "description": service_desc,
                    "func_desc": func_desc,
                }
    return key_to_info


def load_ambiguous_definitions(jsonl_path):
    """
    读取模糊定义文件（大 JSON，虽然扩展名是 .jsonl）

    Returns:
        ambiguous_def: {key: {similar_key: score}}
    """
    with open(jsonl_path, "r", encoding="utf-8") as f:
        return json.load(f)


def format_service_desc(service_info):
    """
    格式化 service 描述，用于 LLM prompt（包含 service_data 参数定义，让 LLM 生成具体参数值）
    """
    parts = []
    func_desc = service_info.get("func_desc", "")

    # 提取功能概括
    summary_match = re.search(r"'功能概括': '([^']+)'", func_desc)
    if summary_match:
        parts.append(f"功能：{summary_match.group(1)}")

    # 提取位置
    location_match = re.search(r'位置：(\S+)', func_desc)
    if location_match:
        parts.append(f"位置：{location_match.group(1).replace(' ', '')}")

    # entityId / domain / service
    parts.append(f"entityId：{service_info.get('entityId', '')}")
    parts.append(f"domain：{service_info.get('domain', '')}")
    parts.append(f"service：{service_info.get('service', '')}")

    # service 描述
    service_desc = service_info.get("description", "")
    if service_desc:
        parts.append(f"操作说明：{service_desc}")

    # service_data 参数定义（让 LLM 生成具体参数值）
    service_data = service_info.get("service_data", {})
    if service_data:
        parts.append(f"参数定义：{json.dumps(service_data, ensure_ascii=False)}")

    return "\n".join(parts)


# ==================== 生成 ====================

def validate_service_data(actual_data, schema):
    """
    校验 LLM 生成的 service_data 具体值是否符合参数定义 schema

    Args:
        actual_data: LLM 生成的具体参数值，如 {"preset_mode": "boost"}
        schema: 参数定义 schema，如 {"type": "object", "properties": {"preset_mode": {"enum": [...]}}}

    Returns:
        True 表示合法，False 表示不合法
    """
    if not isinstance(actual_data, dict):
        return False

    # schema 的 properties 是参数定义
    props = schema.get("properties", {}) if isinstance(schema, dict) else {}

    for key, value in actual_data.items():
        # 检查 key 是否在参数定义里
        if key not in props:
            return False

        param_def = props[key]
        if not isinstance(param_def, dict):
            continue

        # 如果参数有枚举值，值必须在枚举值里
        if "enum" in param_def:
            enum_values = param_def["enum"]
            if value not in enum_values:
                return False

    return True


def validate_label(label, expected_info):
    """
    校验 label 是否和预期的 service 信息一致

    Args:
        label: LLM 生成的 label（数组，数组内是一个对象）
        expected_info: 预期的 service 信息（entityId、domain、service、service_data schema）

    Returns:
        True 表示合法，False 表示不合法
    """
    if not isinstance(label, list) or len(label) == 0:
        return False

    item = label[0]
    if not isinstance(item, dict):
        return False

    # 检查字段完整性
    required_fields = ["entityId", "domain", "service", "service_data"]
    if not all(k in item for k in required_fields):
        return False

    # 检查 entityId/domain/service 是否对应预期的功能
    if item["entityId"] != expected_info["entityId"]:
        return False
    if item["domain"] != expected_info["domain"]:
        return False
    if item["service"] != expected_info["service"]:
        return False

    # 检查 service_data 是否符合参数定义（key 存在 + 枚举值合法）
    if not validate_service_data(item["service_data"], expected_info["service_data"]):
        return False

    return True


def generate_ambiguous_query(
    service1_info,
    service2_info,
    max_retries: int = 5,
    model_name: str = None,
) -> dict:
    """
    生成一个模糊 Query，能匹配到两个可混淆的 service

    Returns:
        {query, label1, label2, ...}，失败返回 None
    """
    if model_name is None:
        model_name = DEFAULT_MODEL

    service1_desc = format_service_desc(service1_info)
    service2_desc = format_service_desc(service2_info)

    prompt = PROMPT_TEMPLATE.format(
        service1_desc=service1_desc,
        service2_desc=service2_desc,
    )

    for attempt in range(1, max_retries + 1):
        try:
            content, _, time_cost, status_code = call_ai_api(prompt, model_name, MODEL_CONFIG[model_name])

            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())

            if not content:
                if attempt < max_retries:
                    continue
                return None

            try:
                data = json.loads(content)
            except json.JSONDecodeError:
                if attempt < max_retries:
                    continue
                return None

            query = data.get("query", "").strip()
            if not query:
                if attempt < max_retries:
                    continue
                return None

            # 提取 reason（模糊原因）
            reason = data.get("reason", "").strip()

            # 提取 label1 和 label2（LLM 生成，含具体 service_data 值）
            label1 = data.get("label1", [])
            label2 = data.get("label2", [])

            # 校验 label1 和 label2 非空 + 字段完整 + 对应功能
            if not label1 or not label2:
                logger.warning(f"label1 或 label2 为空，重试")
                if attempt < max_retries:
                    continue
                return None

            if not validate_label(label1, service1_info):
                logger.warning(f"label1 校验失败（entityId/domain/service 不对应功能1），重试")
                if attempt < max_retries:
                    continue
                return None

            if not validate_label(label2, service2_info):
                logger.warning(f"label2 校验失败（entityId/domain/service 不对应功能2），重试")
                if attempt < max_retries:
                    continue
                return None

            return {
                "query": query,
                "reason": reason,
                "label1": label1,
                "label2": label2,
                "model_name": model_name,
                "times": time_cost,
                "status": status_code,
                "created_at": datetime.now().isoformat(),
            }

        except Exception as e:
            logger.warning(f"第 {attempt} 次调用异常: {e}")
            if attempt >= max_retries:
                return None

    return None


def generate_all(
    ambiguous_def_path: str,
    tool_def_path: str,
    output_jsonl: str,
    max_workers: int = 10,
    model_name: str = None,
    top_similar: int = 1,
):
    """
    批量生成模糊语义 Query
    """
    # 读取工具定义
    logger.info(f"读取工具定义: {tool_def_path}")
    key_to_info = load_tool_definitions(tool_def_path)
    logger.info(f"共 {len(key_to_info)} 个 service")
    # 读取模糊定义
    logger.info(f"读取模糊定义: {ambiguous_def_path}")
    ambiguous_def = load_ambiguous_definitions(ambiguous_def_path)
    logger.info(f"共 {len(ambiguous_def)} 个 key")
    # 构建任务列表：每个 key 取它自己 + top_similar 个相似 service
    tasks = []
    for key, similar_dict in ambiguous_def.items():
        if key not in key_to_info:
            continue
        sorted_similar = sorted(similar_dict.items(), key=lambda x: x[1], reverse=True)
        for i in range(min(top_similar, len(sorted_similar))):
            similar_key, _ = sorted_similar[i]
            if similar_key not in key_to_info:
                continue
            tasks.append((key, similar_key))

    logger.info(f"共 {len(tasks)} 个生成任务")

    os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)

    total_success = 0
    total_failed = 0

    with open(output_jsonl, "w", encoding="utf-8") as f_out:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    generate_ambiguous_query,
                    key_to_info[key],
                    key_to_info[similar_key],
                    3,
                    model_name,
                ): (key, similar_key)
                for key, similar_key in tasks
            }

            for i, future in enumerate(as_completed(futures), 1):
                key, similar_key = futures[future]
                try:
                    result = future.result()
                    if result:
                        f_out.write(json.dumps(result, ensure_ascii=False) + "\n")
                        f_out.flush()
                        total_success += 1
                        if i % 50 == 0:
                            logger.info(f"[{i}/{len(tasks)}] 已生成 {total_success} 条")
                    else:
                        total_failed += 1
                        print(f"[失败] {key} -> {similar_key}")
                except Exception as e:
                    total_failed += 1
                    print(f"[异常] {key} -> {similar_key}: {e}")

    logger.info(f"\n生成完成！")
    logger.info(f"  成功: {total_success}")
    logger.info(f"  失败: {total_failed}")
    logger.info(f"  输出文件: {output_jsonl}")


if __name__ == "__main__":
    model_name = "doubao-seed-2.0-pro"
    ambiguous_def_path = r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260824/模糊语义类数据/模糊定义_top10.jsonl"
    tool_def_path = r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260824/模糊语义类数据/smart_home_tool_api_merged_260809_split.jsonl"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_jsonl = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260824/模糊语义类数据/模糊语义数据_{timestamp}_{model_name}.jsonl"

    generate_all(
        ambiguous_def_path=ambiguous_def_path,
        tool_def_path=tool_def_path,
        output_jsonl=output_jsonl,
        max_workers=5,
        model_name=model_name,
        top_similar=1,
    )
