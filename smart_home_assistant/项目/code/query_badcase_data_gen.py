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

PROMPT_TEMPLATE = """你是一个智能家居数据生成专家。
根据原始query、正确设备信息、错误设备信息和修正方案，生成修正后的多样化query和对应的label。

## 正确设备信息对应工具定义
{tool_definition}

## 错误设备信息对应工具定义
{model_tool_definition}

## 原始query（需要修正的badcase）
{original_query}

## 正确设备信息
{entity_str}

## 错误设备信息
{model_output}

## 修正方案(必须遵守)
{fix_solution}

## 任务要求
1. 根据修正方案，结合正确和错误设备信息的对比，理解模型错在哪里
2. 生成能纠正模型错误的多样化query，让模型学会正确映射
3. 生成的query必须自然、口语化，像真实用户表达，但是必须生成与历史query不同的新表达
4. 避免与历史query重复，尽量使用不同的句式和表达方式
5. **设备表达多样性**：生成的 Query 必须明确包含目标设备，但不得仅出现设备。每条 Query 还必须从工具描述中额外选择至少 1 项设备识别信息，与设备自然组合。设备识别信息可包括：设备类型、设备型号、制造商（品牌）、设备位置、设备功能形容词等。
这里的设备指的是最笼统的设备表述 比如 净水器、风扇、空调等，K3、全效空气、海信等其他描述可能为设备型号、品牌、设备功能形容词等，需要分析。
同一批生成的 Query 必须具备表达多样性：
- 交替使用设备的不同称呼、同义称呼或指代方式，不得机械重复工具描述中的原始字段词。例如，“扫地机”可改写为“扫地机器人”“清洁机器人”“地面清洁设备”等。
- 交替使用不同的设备识别信息组合，例如“位置+设备”“品牌+设备”“类型+设备”“型号+设备”“位置+型号+设备”等等，避免所有 Query 都使用相同的位置、品牌、型号或固定句式等。
- 设备型号、完整设备名称及 friendly_name 仅作为识别方式之一，不得在每条 Query 中重复使用；同一批 Query 中应优先使用位置、品牌、类型或设备别称进行区分。
- 当使用设备别称、品牌、位置、类型、型号等信息时，应基于工具描述中的真实信息进行自然改写，不得编造未提供的设备信息。
- 每条 Query 必须能够唯一、明确地指向目标设备；使用泛化称呼时，必须同时搭配至少一项真实设备识别信息，避免丢失设备指向。
6.不要机械复用工具定义或历史Query中的关键词、高频词、核心动作词等，在不改变用户真实需求的前提下，可适当使用自然、真实、符合用户习惯的不同说法进行分散。
7.若错误原因和解决方案中涉及到正确错误数据之间的对比，且存在错误设备信息对应工具定义时，需要同时生成两种数据，要求两种数据界限清晰且数量基本相同。

## 输出格式
必须严格输出JSON，生成{num_queries}条：
```json
{{
  "queries": [
    {{
      "query": "修正后的用户指令",
      "name": "label_tool 或 model_tool，表示这条query对应哪个工具定义",
      "service_name": "一级参数key（如turn_on_service）",
      "service": "service枚举值（如turn_on）",
      "service_data": {{"二级参数名": "参数值", ...}}
    }}
  ]
}}
```
## 重要：query对应的工具名
输出的query必须包含name字段，表示这条query对应哪个工具定义：
- 来自正确设备信息工具定义用 "label_tool"
- 来自正确设备信息工具定义用 "model_tool"
两个工具定义都需要分别生成对应的query

## 输出要求
1. queries字段必须包含 {num_queries} 条Query
2. queries数组长度必须严格等于 {num_queries}

## 注意事项
1. query中设备要符合上述**设备表达多样性**
2. service_name是properties的key（如turn_on_service）
3. service是service.enum[0]的值
4. service_data必须与工具定义中的service_data.properties一致
5. 历史query仅供参考，必须生成不同的新表达
6. 只能输出一个JSON对象，不得输出任何额外内容

## 历史query（已生成的query，避免重复）
{history_queries}

请根据以上要求生成严格符合上述JSON格式要求的用户Query："""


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
            raise
        # 构建提示词
        prompt = prompt_template.format(
            tool_definition=json.dumps(tool_def, ensure_ascii=False, indent=2),
            model_tool_definition=model_tool_def if model_tool_def else '未找到工具定义',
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

                if len(queries) < batch_size:
                    logger.warning(f"dialog_id={dialog_id} {tool_name}.{service} 返回数量不足: {len(queries)}/{batch_size}")
                    if attempt < max_retries:
                        continue
                    if len(queries) == 0:
                        logger.error(f"dialog_id={dialog_id} {tool_name}.{service} 重试{max_retries}次后仍返回空")
                        break

                # 构建记录
                new_queries = []
                for q in queries:
                    if "query" in q and "service_name" in q and "service" in q:
                        query_tool_name_flag = q.get("name", "")
                        # 根据name字段决定用哪个工具定义
                        if query_tool_name_flag == "model_tool" and model_tool_def:
                            # model_tool_def是JSON字符串，需要解析
                            try:
                                model_tool_def_dict = json.loads(model_tool_def)
                            except:
                                model_tool_def_dict = {}
                            record_tool_def = model_tool_def_dict
                            record_tool_def_str = model_tool_def
                        else:
                            record_tool_def = tool_def
                            record_tool_def_str = json.dumps(tool_def, ensure_ascii=False)

                        record = {
                            "dialog_id": dialog_id,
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
        entity = parse_entity_str(row.get('实体', ''))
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
        if model_output_str and str(model_output_str).strip():
            model_entity = parse_entity_str(model_output_str)
            if model_entity:
                model_domain = model_entity['domain'].strip()
                model_entity_id = model_entity['entityId'].strip()
                model_service = model_entity['service'].strip()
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
        raise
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


if __name__ == "__main__":
    excel_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260811/V5训练集需要泛化的badcase/训练集V5-260811-badcase泛化.xlsx"
    tool_jsonl = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260809/smart_home_tool_api_260803_split.jsonl"
    output_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260811/V5训练集需要泛化的badcase/训练集V5-260811-badcase泛化结果.jsonl"
    generate_all(
        excel_path=excel_file,
        tool_jsonl_path=tool_jsonl,
        output_jsonl_path=output_file,
        sheet_name="badcase",
        num_queries_per_call=6,
        total_queries_per_query=6,
        max_workers=50,
        windows=6,
        prompt_template=PROMPT_TEMPLATE
    )


    # excel_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260810/要泛化的数据/模型自动化校验-260810.xlsx"
    # tool_jsonl = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260809/smart_home_tool_api_260803_split.jsonl"
    # output_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260810/要泛化的数据2/模型自动化校验-泛化结果-service_data不为空-epoch3.jsonl"

    # generate_all(
    #     excel_path=excel_file,
    #     tool_jsonl_path=tool_jsonl,
    #     output_jsonl_path=output_file,
    #     sheet_name="service_data不为空-epoch3",
    #     num_queries_per_call=5,
    #     total_queries_per_query=20,
    #     max_workers=19,
    #     windows=20,
    # )

    # excel_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260810/要泛化的数据/模型自动化校验-260810.xlsx"
    # tool_jsonl = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260809/smart_home_tool_api_260803_split.jsonl"
    # output_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260810/要泛化的数据2/模型自动化校验-泛化结果-mgr数据-epoch3.jsonl"

    # generate_all(
    #     excel_path=excel_file,
    #     tool_jsonl_path=tool_jsonl,
    #     output_jsonl_path=output_file,
    #     sheet_name="mgr数据-epoch3",
    #     num_queries_per_call=5,
    #     total_queries_per_query=20,
    #     max_workers=11,
    #     windows=20,
    # )
