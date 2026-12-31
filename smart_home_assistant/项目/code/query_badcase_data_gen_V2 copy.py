"""
badcase泛化：根据修正方案和工具定义，生成新的query和label
参考query_data_gen.py的批量生成+历史窗口逻辑
"""
import json
import logging
import os
import re
import sys
import threading
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json5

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
            os.path.join(os.path.dirname(__file__), f"badcase_gen_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
            encoding='utf-8'
        )
    ]
)
logger = logging.getLogger(__name__)

# 加载模型配置
THIRD_AI_CONFIG_PATH = "/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/config/third_AI_config.json"
with open(THIRD_AI_CONFIG_PATH, "r", encoding="utf-8") as f:
    MODEL_CONFIG = json.load(f)

# DEFAULT_MODEL = "gpt-5.4"
DEFAULT_MODEL = "Qwen3.7-Plus"

# ==================== 提示词模板 ====================
# PROMPT_TEMPLATE_V2
PROMPT_TEMPLATE_V2 = """你是一个智能家居数据生成专家。
根据修正方案，生成修正后的多样化query和对应的label。

## 任务要求
1. 根据修正方案，结合标签和模型结果的对比，理解模型错在哪里，修正方案中没有涉及到的query类型说明模型没有错，不需要构造
2. 原始query为需要修正的badcase，仅为辅助理解修正方案和错误原因，禁止以原始query为方向生成query，必须严格按照修正方案中规定的正例和负例优化方向构造 Query。
3. 生成query必须严格遵循修正方案，分别根据修正方案中的正负例优化方案生成正例和负例，优化方案中提出的关键动词和对象，生成的query中必须完全覆盖
- 对于正例，必须构造带有正例优化方案中关键动词和对象的Query，并映射到标签结果工具定义；
- 对于负例，必须构造带有负例优化方案中关键动词和对象的Query，并映射到模型结果工具定义；
- 正例和负例均必须是正确训练样本；负例仅表示模型易混淆的正确映射，不表示错误调用。
4. 生成query时会生成对应的工具编排结果，两者必须必须完全对应，且工具定义之间禁止混用参数
5. 生成能纠正模型错误的多样化query，需要符合修正方案中的关键动词和对象表述，符合工具定义，让模型学会正确映射
6. 在不改变修正方案要求的关键动词、对象和目标调用语义的前提下，Query 必须自然、口语化，并使用多样化的句式、语序和表达方式。
7. 禁止与历史 Query 重复，必须使用不同的句式和表达方式

## 输出格式
必须严格输出JSON，生成{num_queries}条，其中正例和负例数量必须相等：
```json
{{
  "queries": [
    {{
          "example_type": "pos" 或 "neg" 代表正例或负例,
      "query": "正例或负例用户指令",
          "name": "对应工具名称",
      "service_name": "一级参数key（如turn_on_service）",
      "service": "service枚举值（如turn_on）",
      "service_data": {{"二级参数名": "参数值", ...}}
    }}
  ]
}}
```

## 输出要求
1. queries字段必须包含 {num_queries} 条query
2. queries数组长度必须严格等于 {num_queries}

## 注意事项
1. 正例和负例数量必须相等
2. service_name是properties的key（如turn_on_service）
3. service是service.enum[0]的值
4. service_data必须与工具定义中的service_data.properties一致
5. 历史query仅供参考，必须生成不同的新表达
6. 只能输出一个JSON对象，不得输出任何额外内容


## 原始query（需要修正的badcase）
{original_query}

## 标签结果
{entity_str}

## 标签结果工具定义
{entity_tool_definition}

## 模型结果
{model_output}

## 模型结果工具定义
{model_tool_definition}

## 修正方案(必须遵守)
{fix_solution}

## 历史query（已生成的query，避免重复）
{history_queries}

请根据以上要求生成严格符合上述JSON格式要求的用户query："""


PROMPT_TEMPLATE_V3 = """你是一个智能家居数据生成专家。
根据修正方案，生成修正后的多样化query和对应的label。

## 任务要求
1. 根据修正方案，结合标签和模型结果的对比，理解模型错在哪里，修正方案中没有涉及到的query类型说明模型没有错，不需要构造
2. 原始query为需要修正的badcase，仅为辅助理解修正方案和错误原因，禁止以原始query为模板生成query，必须严格按照修正方案中规定的正例和负例优化方向构造 Query。
3. 生成query必须严格遵循修正方案，分别根据修正方案中的正负例优化方案生成正例和负例，优化方案中提出的关键动词和对象，生成的query中必须完全覆盖
- 对于正例，必须构造带有正例优化方案中关键动词和对象的Query，并映射到标签结果工具定义；
- 对于负例，必须构造带有负例优化方案中关键动词和对象的Query，并映射到模型结果工具定义；
- 正例和负例均必须是正确训练样本；负例仅表示模型易混淆的正确映射，不表示错误调用。
- 如果修正方案明确要求覆盖的关键动词、关键对象或语义恰好出现在原始query中，仍必须以修正方案为准生成对应样本；此时允许保留该关键表达，但生成Query必须使用与原始query不同的句式、语序或对象描述，禁止与原始query重复。
4. 生成query时会生成对应的工具编排结果，两者必须必须完全对应，且工具定义之间禁止混用参数
5. 生成能纠正模型错误的多样化query，需要符合修正方案中的关键动词和对象表述，符合工具定义，让模型学会正确映射
6. 在不改变修正方案要求的关键动词、对象和目标调用语义的前提下，Query 必须自然、口语化，并使用多样化的句式、语序和表达方式。
7. 禁止与历史 Query 重复，必须使用不同的句式和表达方式
8. 当修正方案中明确存在且映射到定义中数值、枚举值或其他非二元/一元参数时（不包括开启/关闭、true/false、启动/停止、切换等取值），可在保持不影响修正方案的前提下，将该参数替换为**其他合法取值**生成新 query，并同步更新对应的参数映射，以增强数据的参数覆盖度和多样性，例如（三成->四成等，红茶 -> 花茶等）。
9. 当修正方案中给出示例Query时，禁止以示例Query为模板生成query，必须严格按照修正方案中规定的正例和负例优化方向构造 Query。

## 负例生成条件
{negative_example_rule}

## 输出格式
必须严格输出JSON，生成{num_queries}条：
```json
{{
  "queries": [
    {{
          "example_type": "pos" 或 "neg" 代表正例或负例,
      "query": "正例或负例用户指令",
          "name": "对应工具名称",
      "service_name": "一级参数key（如turn_on_service）",
      "service": "service枚举值（如turn_on）",
      "service_data": {{"二级参数名": "参数值", ...}}
    }}
  ]
}}
```

## 输出要求
1. queries字段必须包含 {num_queries} 条query
2. queries数组长度必须严格等于 {num_queries}

## 注意事项
1. 正例、负例数量由负例生成条件决定，无需强制相等
2. service_name是properties的key（如turn_on_service）
3. service是service.enum[0]的值
4. service_data必须与工具定义中的service_data.properties一致
5. 历史query仅供参考，必须生成不同的新表达
6. 只能输出一个JSON对象，不得输出任何额外内容


## 原始query（需要修正的badcase）
{original_query}

## 标签结果
{entity_str}

## 标签结果工具定义
{entity_tool_definition}

## 模型结果
{model_output}

## 模型结果工具定义
{model_tool_definition}

## 修正方案(必须遵守)
{fix_solution}

## 历史query（已生成的query，避免重复）
{history_queries}

请根据以上要求生成严格符合上述JSON格式要求的用户query："""


PROMPT_TEMPLATE_V4 = """你是一个智能家居数据生成专家。
根据修正方案，生成修正后的多样化query和对应的label。

## 任务要求
1. 根据修正方案，结合标签和模型结果的对比，理解模型错在哪里，修正方案中没有涉及到的query类型说明模型没有错，不需要构造
2. 生成query必须严格遵循修正方案的正负例优化方案生成正负例Query，并完全覆盖各自要求的关键动词和对象，不得随意改动或遗漏。
- 对于正例，必须构造带有正例优化方案中关键动词和对象的Query，并映射到标签结果工具定义
- 对于负例，必须构造带有负例优化方案中关键动词和对象的Query，并映射到模型结果工具定义
- 正例和负例均必须是正确训练样本；负例仅表示模型易混淆的正确映射，不表示错误调用。
- 如果修正方案明确要求覆盖的关键动词、关键对象或语义恰好出现在原始query中，仍必须以修正方案为准生成对应样本；此时允许保留该关键表达，但生成Query必须使用与原始query不同的句式、语序或对象描述，禁止与原始query重复。
3. 生成query与编排结果对应规则
- 每条生成Query都必须产出对应的工具编排结果。
- 生成Query中的设备品牌、位置等设备信息必须与目标工具定义中描述保持一致，禁止擅自修改。
- 生成Query中的动作、对象、及语义对应的参数值等，必须与编排结果中的工具、参数及参数值逐项一致。
- 仅可使用该目标工具定义中声明的参数，禁止引用、迁移或混用其他工具的参数。
4. 生成能纠正模型错误的多样化query，需要符合修正方案中的关键动词和对象表述，符合工具定义，让模型学会正确映射
5. 当修正方案中明确存在且映射到定义中数值、枚举值或其他非二元/一元参数时（不包括开启/关闭、true/false、启动/停止、切换等取值），可在保持不影响修正方案的前提下，将该参数替换为**其他合法取值**生成新 query，并同步更新对应的参数映射，以增强数据的参数覆盖度和多样性，例如（三成->四成等，红茶 -> 花茶等）。
6. 生成Query多样化规则
- 生成的Query必须自然、口语化，并通过改变句式结构、动作与对象的语序、修饰语位置或上下文表达等，实现表达多样化。
- 原始query为需要修正的badcase，仅为辅助理解修正方案和错误原因；修正方案中的示例Query仅用于识别需覆盖的关键动词、关键对象。
- 不得模仿原始Query、示例Query、历史Query的主体句式、动作—对象组合顺序、修饰关系、条件结构、参数值表达方式生成新的Query，禁止与历史Query、原始Query或示例Query生成完全相同或高度近似的表达。
- 不得改变工具调用边界。不得为了追求表达差异而加入目标工具不支持的参数、

## 负例生成条件
{negative_example_rule}

## 输出格式
必须严格输出JSON，生成{num_queries}条：
```json
{{
  "queries": [
    {{
          "example_type": "pos" 或 "neg" 代表正例或负例,
      "query": "正例或负例用户指令",
          "name": "对应工具名称",
      "service_name": "一级参数key（如turn_on_service）",
      "service": "service枚举值（如turn_on）",
      "service_data": {{"二级参数名": "参数值", ...}}
    }}
  ]
}}
```

## 输出要求
1. queries字段必须包含 {num_queries} 条query
2. queries数组长度必须严格等于 {num_queries}

## 注意事项
1. 正例、负例数量由负例生成条件决定，无需强制相等
2. service_name是properties的key（如turn_on_service）
3. service是service.enum[0]的值
4. service_data必须与工具定义中的service_data.properties一致
5. 历史query仅供参考，必须生成不同的新表达
6. 只能输出一个JSON对象，不得输出任何额外内容


## 原始query（需要修正的badcase）
{original_query}

## 标签结果
{entity_str}

## 标签结果工具定义
{entity_tool_definition}

## 模型结果
{model_output}

## 模型结果工具定义
{model_tool_definition}

## 修正方案(必须遵守)
{fix_solution}

## 历史query（已生成的query，避免重复）
{history_queries}

请根据以上要求生成严格符合上述JSON格式要求的用户query："""


# ==================== 工具定义处理 ====================

def load_tools_from_jsonl(jsonl_path: str) -> list:
    """从jsonl加载工具定义"""
    tools = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            tools.append(obj['function'])
    return tools


def get_tool_definition(tool_name: str, service: str, tools: list) -> dict:
    """获取工具定义"""
    service_key = f"{service}_service"
    for tool in tools:
        if tool['name'] == tool_name:
            properties = tool.get('parameters', {}).get('properties', {})
            if service_key in properties:
                return tool
    raise ValueError(f"未找到 {tool_name}.{service}")


def parse_entity_str(entity_str: str) -> dict:
    """解析实体字符串，处理 nan 和空值"""
    if entity_str is None or (isinstance(entity_str, float) and pd.isna(entity_str)):
        return {}
    if isinstance(entity_str, str) and entity_str.strip().lower() in ('nan', 'none', ''):
        return {}
    if not entity_str:
        return {}
    return strip_strings(json5.loads(entity_str))


# ==================== 数据生成 ====================

def generate_for_query(
    query_data: dict,
    tools: list,
    num_queries: int = 5,
    total_queries: int = 50,
    max_retries: int = 3,
    history: dict = None,
    history_lock: threading.Lock = None,
    windows: int = 20,
    prompt_template = None
) -> list:
    """
    为一条原始query生成泛化结果
    历史窗口key = tool_name + service + original_query
    """
    tool_name = query_data['tool_name']
    service = query_data['service']
    original_query = query_data['original_query']
    fix_solution = query_data['fix_solution']
    entity_str = query_data['entity_str']
    model_output = query_data['model_output']
    tool_def = query_data['tool_def']
    model_tool_def = query_data['model_tool_def']
    model_service = query_data.get('model_service', '')
    dialog_id = query_data['dialog_id']

    history_key = (tool_name, service, original_query)
    all_records = []
    round_num = 0

    while len(all_records) < total_queries:
        round_num += 1
        remaining = total_queries - len(all_records)
        batch_size = min(num_queries, remaining)

        # 读取历史 Query
        if history is not None and history_lock is not None:
            with history_lock:
                history_queries = list(history.get(history_key, [])[:windows])
        else:
            history_queries = []

        if not prompt_template:
            raise ValueError("prompt_template 不能为空")

        # 构造负例生成规则
        if model_tool_def:
            negative_example_rule = (
                "当前已提供模型结果工具定义：可根据修正方案生成正例和负例，"
                "正例映射到标签结果工具定义，负例映射到模型结果工具定义。"
            )
        else:
            negative_example_rule = (
                "当前未提供有效的模型结果工具定义：禁止生成负例，"
                "所有 example_type 必须为 pos，只生成映射到标签结果工具定义的query。"
            )

        # 构建提示词
        prompt = prompt_template.format(
            entity_tool_definition=json.dumps(tool_def, ensure_ascii=False, indent=2),
            model_tool_definition=model_tool_def if model_tool_def else '未找到工具定义',
            negative_example_rule=negative_example_rule,
            original_query=original_query,
            entity_str=entity_str,
            model_output=model_output,
            fix_solution=fix_solution,
            history_queries=json.dumps(history_queries, ensure_ascii=False) if history_queries else "[]",
            num_queries=batch_size
        )

        success = False
        for attempt in range(1, max_retries + 1):
            try:
                content, _, time_cost, status_code = call_ai_api(
                    prompt, DEFAULT_MODEL, MODEL_CONFIG[DEFAULT_MODEL]
                )
                logger.info(f"dialog_id={dialog_id} {tool_name}.{service} 第{round_num}轮第{attempt}次，历史:{len(history_queries)}")

                # 解析JSON
                content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
                data = json.loads(content)
                data = strip_strings(data)
                queries = data.get("queries", [])

                if len(queries) != batch_size:
                    logger.warning(
                        f"dialog_id={dialog_id} {tool_name}.{service} "
                        f"返回数量异常: {len(queries)}/{batch_size}"
                    )
                    if attempt < max_retries:
                        continue
                    queries = queries[:batch_size]

                # 构建记录
                new_queries = []
                for q in queries:
                    if "query" in q and "service_name" in q and "service" in q:
                        example_type = q.get("example_type", "")

                        # 根据example_type决定用哪个工具定义
                        if example_type == "pos":
                            record_tool_def = tool_def
                            record_tool_def_str = json.dumps(tool_def, ensure_ascii=False)
                        elif example_type == "neg":
                            if not model_tool_def:
                                logger.warning(
                                    f"dialog_id={dialog_id} 缺少模型工具定义，跳过负例: {q}"
                                )
                                continue
                            try:
                                record_tool_def = json.loads(model_tool_def)
                                record_tool_def_str = model_tool_def
                            except json.JSONDecodeError:
                                logger.warning(
                                    f"dialog_id={dialog_id} 模型工具定义JSON解析失败"
                                )
                                continue
                        else:
                            logger.warning(
                                f"dialog_id={dialog_id} 未知example_type: {example_type}"
                            )
                            continue

                        # 正例必须使用标签结果的 service；负例必须使用模型原始误判结果的 service
                        if example_type == "pos":
                            expected_service = service
                        else:
                            expected_service = model_service

                        if not expected_service:
                            logger.warning(
                                f"dialog_id={dialog_id} {example_type}缺少目标service，跳过: {q}"
                            )
                            continue

                        if q.get("service") != expected_service:
                            logger.warning(
                                f"dialog_id={dialog_id} {example_type}的service不一致，"
                                f"生成={q.get('service')}，期望={expected_service}"
                            )
                            continue

                        expected_service_name = f"{expected_service}_service"
                        expected_tool_name = record_tool_def.get("name", "")

                        if q.get("service_name") != expected_service_name:
                            logger.warning(
                                f"dialog_id={dialog_id} {example_type}的service_name不一致，"
                                f"生成={q.get('service_name')}，期望={expected_service_name}"
                            )
                            continue

                        if q.get("name") != expected_tool_name:
                            logger.warning(
                                f"dialog_id={dialog_id} {example_type}的tool_name不一致，"
                                f"生成={q.get('name')}，期望={expected_tool_name}"
                            )
                            continue

                        record = {
                            "dialog_id": dialog_id,
                            "example_type": example_type,
                            "tool_name": record_tool_def.get("name", ""),
                            "tool_definition": record_tool_def_str,
                            "service_name": q["service_name"],
                            "service": q["service"],
                            "service_data": q.get("service_data", {}),
                            "query": q["query"],
                            "original_query": original_query,
                            "fix_solution": fix_solution,
                            "model_name": DEFAULT_MODEL,
                            "times": time_cost,
                            "status": status_code,
                            "created_at": datetime.now().isoformat(),
                        }
                        all_records.append(record)
                        new_queries.append(q["query"])
                    else:
                        logger.warning(f"Query格式不完整: {q}")

                # 更新历史
                if history is not None and history_lock is not None and new_queries:
                    with history_lock:
                        if history_key not in history:
                            history[history_key] = []
                        history[history_key].extend(new_queries)
                        if len(history[history_key]) > windows:
                            history[history_key] = history[history_key][-windows:]

                success = True
                break

            except json.JSONDecodeError as e:
                logger.warning(f"dialog_id={dialog_id} {tool_name}.{service} 第{round_num}轮JSON解析失败: {e}")
                if attempt >= max_retries:
                    logger.error(f"dialog_id={dialog_id} {tool_name}.{service} 重试{max_retries}次后仍失败")
            except Exception as e:
                logger.warning(f"dialog_id={dialog_id} {tool_name}.{service} 第{round_num}轮调用异常: {e}")
                if attempt >= max_retries:
                    logger.error(f"dialog_id={dialog_id} {tool_name}.{service} 重试{max_retries}次后仍失败")

        if not success:
            break

    return all_records


def generate_all(
    excel_path: str,
    tool_jsonl_path: str,
    output_jsonl_path: str,
    sheet_name: str = "Sheet1",
    num_queries_per_call: int = 5,
    total_queries_per_query: int = 50,
    max_workers: int = 10,
    windows: int = 20,
    prompt_template = None
):
    """
    批量生成泛化数据

    Args:
        excel_path: Excel文件路径
        tool_jsonl_path: 工具定义jsonl路径
        output_jsonl_path: 输出jsonl路径
        sheet_name: 工作表名
        num_queries_per_call: 每次LLM调用生成的query数量
        total_queries_per_query: 每条原始query总共生成的query数量
        max_workers: 最大线程数
        windows: 历史窗口大小
    """
    # 加载工具定义
    logger.info(f"加载工具定义: {tool_jsonl_path}")
    tools = load_tools_from_jsonl(tool_jsonl_path)
    logger.info(f"共加载 {len(tools)} 个工具定义")

    # 读取Excel
    logger.info(f"读取Excel: {excel_path}, sheet={sheet_name}")
    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    logger.info(f"共 {len(df)} 行数据")

    # 过滤：只保留"原因类型"为"模型错误"的行
    if '原因类型' in df.columns:
        df = df[df['原因类型'] == '模型错误']
        logger.info(f"过滤后（模型错误）: {len(df)} 行")

    # 构建每条数据的query_data列表
    query_data_list = []
    for idx, row in df.iterrows():
        entity = parse_entity_str(row['实体'])
        if not entity:
            raise ValueError(f"行{idx}: 实体解析失败: {row.get('实体', '')}")

        domain = entity.get('domain', '').strip()
        entity_id = entity.get('entityId', '').strip()
        service = entity.get('service', '').strip()

        if not domain or not entity_id or not service:
            raise ValueError(f"行{idx}: 实体信息不全: domain={domain}, entity_id={entity_id}, service={service}")

        tool_name = f"{domain}.{entity_id}"
        tool_def = get_tool_definition(tool_name, service, tools)

        # 解析模型输出，获取模型输出的工具定义
        model_output_str = row['模型输出']
        model_tool_def_str = ''
        model_service = ''
        if model_output_str and str(model_output_str).strip():
            model_entity = parse_entity_str(model_output_str)
            if model_entity:
                model_domain = model_entity.get('domain', '').strip()
                model_entity_id = model_entity.get('entityId', '').strip()
                model_service = model_entity.get('service', '').strip()
                if model_domain and model_entity_id and model_service:
                    model_tool_name = f"{model_domain}.{model_entity_id}"
                    try:
                        model_tool_def = get_tool_definition(model_tool_name, model_service, tools)
                        model_tool_def_str = json.dumps(model_tool_def, ensure_ascii=False)
                    except ValueError:
                        pass

        query_data_list.append({
            'dialog_id': row.get('dialog_id', idx),
            'tool_name': tool_name,
            'service': service,
            'tool_def': tool_def,
            'model_tool_def': model_tool_def_str,
            'model_service': model_service,
            'original_query': row.get('user', ''),
            'entity_str': row.get('实体', ''),
            'model_output': model_output_str,
            'fix_solution': row.get('修正方案', '')
        })

    logger.info(f"共 {len(query_data_list)} 条数据待生成")

    # 共享历史和锁
    history = {}
    history_lock = threading.Lock()
    if not prompt_template:
        raise ValueError("prompt_template 不能为空")
    # 多线程生成
    total_records = 0
    with open(output_jsonl_path, 'w', encoding='utf-8') as f_out:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    generate_for_query,
                    query_data,
                    tools,
                    num_queries_per_call,
                    total_queries_per_query,
                    3,  # max_retries
                    history,
                    history_lock,
                    windows,
                    prompt_template
                ): i
                for i, query_data in enumerate(query_data_list)
            }

            for i, future in enumerate(as_completed(futures), 1):
                try:
                    records = future.result()
                    if records:
                        for record in records:
                            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                        f_out.flush()
                        total_records += len(records)
                        logger.info(f"[{i}/{len(query_data_list)}] dialog_id={records[0].get('dialog_id')} 生成 {len(records)} 条")
                    else:
                        logger.warning(f"[{i}/{len(query_data_list)}] 生成失败")
                except Exception as e:
                    logger.error(f"[{i}/{len(query_data_list)}] 异常: {e}")

    logger.info(f"\n生成完成！总记录数: {total_records}")
    logger.info(f"输出文件: {output_jsonl_path}")

    # 校验生成结果
    logger.info("开始校验生成结果...")
    valid_count = validate_and_filter_jsonl(output_jsonl_path, tools)
    logger.info(f"校验完成！有效记录数: {valid_count}")


def validate_and_filter_jsonl(jsonl_path: str, tools: list) -> int:
    """
    校验jsonl文件中的记录是否符合工具定义，不符合的删除
    返回有效记录数
    """
    valid_records = []
    delete_stats = {}

    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning(
                    f"行{line_no}: JSON解析失败，原始内容={line[:100]}，错误={e}"
                )
                _inc_stat("JSON解析失败", delete_stats)
                continue

            tool_name = record.get("tool_name", "")
            service_name = record.get("service_name", "")
            service = record.get("service", "")
            service_data = record.get("service_data", {})

            # 1. service_name 和 service 的格式关系校验
            expected_service_name = f"{service}_service"
            if service_name != expected_service_name:
                logger.warning(
                    f"行{line_no}: service_name不匹配，"
                    f"生成={service_name}，期望={expected_service_name}，"
                    f"query={record.get('query', '')[:50]}，"
                    f"original_query={record.get('original_query', '')[:50]}"
                )
                _inc_stat("service_name不匹配", delete_stats)
                continue

            # 2. 按 tool_name + service 查分割后的工具定义
            try:
                tool_def = get_tool_definition(tool_name, service, tools)
            except ValueError:
                logger.warning(
                    f"行{line_no}: 未找到工具定义，"
                    f"tool_name={tool_name}, service={service}，"
                    f"query={record.get('query', '')[:50]}，"
                    f"original_query={record.get('original_query', '')[:50]}"
                )
                _inc_stat("未找到工具定义", delete_stats)
                continue

            properties = tool_def.get("parameters", {}).get("properties", {})

            # 3. 目标 service_name 必须在该拆分定义中
            if service_name not in properties:
                logger.warning(
                    f"行{line_no}: service_name不存在于工具定义，"
                    f"service_name={service_name}，"
                    f"query={record.get('query', '')[:50]}，"
                    f"original_query={record.get('original_query', '')[:50]}"
                )
                _inc_stat("service_name不存在于工具定义", delete_stats)
                continue

            # 4. 获取当前 xxx_service 的真实 Schema
            service_schema = properties[service_name]
            service_properties = service_schema.get("properties", {})

            # 5. 校验 service 枚举
            service_enum = service_properties.get("service", {}).get("enum", [])
            if not service_enum:
                logger.warning(
                    f"行{line_no}: service枚举定义为空，"
                    f"tool_name={tool_name}, service_name={service_name}，"
                    f"query={record.get('query', '')[:50]}，"
                    f"original_query={record.get('original_query', '')[:50]}"
                )
                _inc_stat("service枚举定义为空", delete_stats)
                continue

            if service not in service_enum:
                logger.warning(
                    f"行{line_no}: service枚举值不合法，"
                    f"生成={service}，合法值={service_enum}，"
                    f"query={record.get('query', '')[:50]}，"
                    f"original_query={record.get('original_query', '')[:50]}"
                )
                _inc_stat("service枚举值不合法", delete_stats)
                continue

            # 6. 获取 service_data 定义
            service_data_definition = service_properties.get(
                "service_data",
                {}
            )

            service_data_schema = service_data_definition.get(
                "properties",
                {}
            )

            # service_data 必须为字典
            if not isinstance(service_data, dict):
                logger.warning(
                    f"行{line_no}: service_data类型错误，"
                    f"期望dict，实际{type(service_data).__name__}，"
                    f"query={record.get('query', '')[:50]}，"
                    f"original_query={record.get('original_query', '')[:50]}"
                )
                _inc_stat("service_data类型错误", delete_stats)
                continue

            # 7. 校验必填参数
            required_params = service_data_definition.get(
                "required",
                []
            )

            missing_params = [
                param_name
                for param_name in required_params
                if param_name not in service_data
            ]

            if missing_params:
                logger.warning(
                    f"行{line_no}: 缺少必填参数{missing_params}，删除，"
                    f"query={record.get('query', '')[:50]}，"
                    f"original_query={record.get('original_query', '')[:50]}"
                )
                _inc_stat("缺少必填参数", delete_stats)
                continue

            # 8. 校验 service_data 参数存在性
            param_valid = True
            for param_name, param_value in service_data.items():
                if param_name not in service_data_schema:
                    logger.warning(
                        f"行{line_no}: service_data参数不存在({param_name})，删除，"
                        f"参数值={param_value}，"
                        f"query={record.get('query', '')[:50]}，"
                        f"original_query={record.get('original_query', '')[:50]}"
                    )
                    _inc_stat("service_data参数不存在", delete_stats)
                    param_valid = False
                    break
            if not param_valid:
                continue

            # 9. 校验参数值类型和枚举
            for param_name, param_value in service_data.items():
                param_schema = service_data_schema[param_name]
                param_type = param_schema.get("type", "")
                param_enum = param_schema.get("enum")

                # 枚举校验
                if param_enum is not None and param_value not in param_enum:
                    logger.warning(
                        f"行{line_no}: 参数{param_name}枚举值不合法，"
                        f"生成值={param_value}，合法值={param_enum}，删除，"
                        f"query={record.get('query', '')[:50]}，"
                        f"original_query={record.get('original_query', '')[:50]}"
                    )
                    _inc_stat("参数枚举值不合法", delete_stats)
                    param_valid = False
                    break

                if param_type == "string" and not isinstance(param_value, str):
                    logger.warning(
                        f"行{line_no}: 参数{param_name}类型错误，"
                        f"生成值={param_value}，期望string，实际{type(param_value).__name__}，删除，"
                        f"query={record.get('query', '')[:50]}，"
                        f"original_query={record.get('original_query', '')[:50]}"
                    )
                    _inc_stat("参数类型错误", delete_stats)
                    param_valid = False
                    break

                elif (
                    param_type == "number"
                    and (
                        not isinstance(param_value, (int, float))
                        or isinstance(param_value, bool)
                    )
                ):
                    logger.warning(
                        f"行{line_no}: 参数{param_name}类型错误，"
                        f"生成值={param_value}，期望number，实际{type(param_value).__name__}，删除，"
                        f"query={record.get('query', '')[:50]}，"
                        f"original_query={record.get('original_query', '')[:50]}"
                    )
                    _inc_stat("参数类型错误", delete_stats)
                    param_valid = False
                    break

                elif param_type == "boolean" and not isinstance(param_value, bool):
                    logger.warning(
                        f"行{line_no}: 参数{param_name}类型错误，"
                        f"生成值={param_value}，期望boolean，实际{type(param_value).__name__}，删除，"
                        f"query={record.get('query', '')[:50]}，"
                        f"original_query={record.get('original_query', '')[:50]}"
                    )
                    _inc_stat("参数类型错误", delete_stats)
                    param_valid = False
                    break

                elif param_type == "array" and not isinstance(param_value, list):
                    logger.warning(
                        f"行{line_no}: 参数{param_name}类型错误，"
                        f"生成值={param_value}，期望array，实际{type(param_value).__name__}，删除，"
                        f"query={record.get('query', '')[:50]}，"
                        f"original_query={record.get('original_query', '')[:50]}"
                    )
                    _inc_stat("参数类型错误", delete_stats)
                    param_valid = False
                    break
            if not param_valid:
                continue

            # 全部校验通过
            valid_records.append(record)

    # 写回有效记录
    with open(jsonl_path, 'w', encoding='utf-8') as f:
        for record in valid_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # 打印删除统计
    if delete_stats:
        logger.info("删除统计:")
        for reason, count in sorted(delete_stats.items(), key=lambda x: -x[1]):
            logger.info(f"  {reason}: {count} 条")

    return len(valid_records)


def _inc_stat(key: str, stat_dict: dict):
    """计数器增加"""
    stat_dict[key] = stat_dict.get(key, 0) + 1


if __name__ == "__main__":
    # excel_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260813/V4模型badcase-260812-Sheet9.xlsx"
    # tool_jsonl = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260809/smart_home_tool_api_260803_split.jsonl"
    # output_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260813/V4模型badcase-260812-Sheet9-V4泛化结果_1.jsonl"
    # generate_all(
    #     excel_path=excel_file,
    #     tool_jsonl_path=tool_jsonl,
    #     output_jsonl_path=output_file,
    #     sheet_name="Sheet1",
    #     num_queries_per_call=6,
    #     total_queries_per_query=6,
    #     max_workers=50,
    #     windows=6,
    #     prompt_template=PROMPT_TEMPLATE_V4
    # )

    excel_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260812/V4模型badcase-新版校验/V4模型badcase-260812-模型错误.xlsx"
    tool_jsonl = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260809/smart_home_tool_api_260803_split.jsonl"
    output_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260813/V4模型badcase-260812-模型错误-V4泛化结果_2.jsonl"
    generate_all(
        excel_path=excel_file,
        tool_jsonl_path=tool_jsonl,
        output_jsonl_path=output_file,
        sheet_name="模型错误",
        num_queries_per_call=6,
        total_queries_per_query=6,
        max_workers=50,
        windows=6,
        prompt_template=PROMPT_TEMPLATE_V4
    )