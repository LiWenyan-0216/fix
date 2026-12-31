"""
分析编排模型的badcase，输出原因类型、理由和修正方案
调用模型进行判断
"""
import json
import logging
import os
import re
import sys
import time
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Dict, Any, List
from util import *
import argparse
import random

# 添加路径
sys.path.insert(0, "/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN")
from third_AI import call_ai_api
import json5

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            os.path.join(os.path.dirname(__file__), f"badcase_check_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
            encoding='utf-8'
        )
    ]
)
logger = logging.getLogger(__name__)

# 加载模型配置
THIRD_AI_CONFIG_PATH = "/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN/config/third_AI_config.json"
with open(THIRD_AI_CONFIG_PATH, "r", encoding="utf-8") as f:
    MODEL_CONFIG = json.load(f)

DEFAULT_MODEL = "Qwen3.7-Plus"
# DEFAULT_MODEL = "gpt-5.4"


# ==================== 提示词模板 ====================
# PROMPT_TEMPLATE_V1
PROMPT_TEMPLATE_V1 = """我在分析编排模型的badcase，请给出模型输出和label不一致的原因类型、理由和修正方案：
1. 原因类型分为以下几种：设备定义模糊、query表述模糊、模型输出和label均正确、label错误、模型错误。
2. 理由用尽可能简洁的一句话解释错误原因即可。
3. 修正方案需要针对原因类型进行，模糊的给出修改后的清晰版本，label错误的给出修正后的label，模型错误的给出如何优化训练

query：`{user_query}`
label：`{entity_str}`
模型输出：`{model_output}`
label对应的工具定义：`{label_tool_definition}`
模型输出对应的工具定义：`{model_tool_definition}`

输出格式：
{{
    "原因类型":"",
    "理由":"",
    "修正方案":""
}}"""

# PROMPT_TEMPLATE_V2
PROMPT_TEMPLATE_V2 = """我在分析编排模型的badcase，请给出模型输出和label不一致的原因类型、理由和修正方案：
1. 原因类型分为以下几种：设备定义模糊、query表述模糊、模型输出和label均正确、label错误、模型错误。
2. 理由用尽可能简洁的一句话解释错误原因即可。
3. 修正方案需要针对原因类型进行，模糊的给出修改后的清晰版本，label错误的给出修正后的label，模型错误的给出如何优化训练
4. 当label与模型输出的 entityId 和 domain 一致但参数不一致时，因通过query动词和service直接对应，如"开"对应"turn_on"，"设"对应"set_xxx"
5. 当原因类型为模型错误时，修正方案格式必须清晰给出正例和负例的区别，分别针对正例和负例给出独立、明确的优化方案，不得混合描述；每项方案均须包含关键动词和对象。
6. 修正方案应基于工具定义中该关键参数的全部候选值进行分析和优化，不得仅覆盖 query 中出现的单一参数值。还应覆盖同一模式参数下的其他候选值及其对应表达，以避免模型仅记忆单一词值映射。
7. 当label和模型输出工具定义在中文描述层面无法区分时，修正方案优先严格遵循 原始参数名称中文含义、工具定义所在领域等方面进行区分。
8. 给出的原因类型、理由、修正方案的方向必须完全一致，例如不能出现原因类型是模型错误，但是理由和修正方案是label错误的情况

query：`{user_query}`
label：`{entity_str}`
模型输出：`{model_output}`
label对应的工具定义：`{label_tool_definition}`
模型输出对应的工具定义：`{model_tool_definition}`

输出格式：
{{
    "原因类型":"",
    "理由":"",
    "修正方案":""
}}"""


# PROMPT_TEMPLATE_V3
PROMPT_TEMPLATE_V3 = """我在分析编排模型的badcase，请判断模型输出和label不一致的原因类型，并给出理由和修正方案。

## 一、原因类型
原因类型仅可从以下五类中选择：
1. 设备定义模糊
2. query表述模糊
3. 模型输出和label均正确
4. label错误
5. 模型错误

## 二、判定标准
1. **设备定义模糊**：label工具或模型输出工具的设备名称、功能描述、参数定义、参数取值范围等存在歧义、不完整或容易混淆的情况，导致无法唯一判断应调用哪个工具。
2. **query表述模糊**：query中未明确设备、目标动作、关键参数或对象范围，存在多种合理理解，导致无法唯一映射到某个工具。
3. **模型输出和label均正确**：label与模型输出虽然文本形式不同，但表达的是相同设备、相同动作意图和相同关键参数，且两者对应的工具均能正确满足query需求。
4. **label错误**：query与label存在以下任一不匹配时，判定为label错误：
   - **设备名称不匹配**：label对应的设备与query中指定或隐含的设备不一致；
   - **设备描述/功能不匹配**：label对应的功能无法满足query表达的需求；
   - **设备参数不匹配**：label缺少、错误设置或错误理解query中的关键参数；
   - **动作语义不匹配**：query中的动作与label工具动作不一致。例如，“开”“打开”“启动”等动作应对应`turn_on`类工具；“设为”“调到”“设置”等动作应对应`set_xxx`类工具，不能错误映射为其他动作。
   判定为label错误时，修正方案必须直接给出**修正后的label**。
5. **模型错误**：label正确且清晰、query表达明确、工具定义无歧义，但模型输出在设备、动作、对象或关键参数上与query及正确label不一致。

## 三、输出要求
1. “理由”用**尽可能简洁的一句话**说明判定原因。
2. 修正方案必须严格匹配原因类型：
   - 对于**设备定义模糊**：给出修改后的清晰工具定义。
   - 对于**query表述模糊**：给出修改后的清晰query。
   - 对于**模型输出和label均正确**：说明两者语义等价，无需修改。
   - 对于**label错误**：给出修正后的label。
   - 对于**模型错误**：给出可执行的训练数据优化方案，且必须同时覆盖以下两类样本：
     1. **正例样本构造策略**：详细说明应新增哪些正确映射到label的样本，必须指出与本次错误原因相关的**关键动作**和/或**关键对象**，并给出至少1个示例query。
     2. **负例样本构造策略**：详细说明应新增哪些模型易混淆且属于模型预测输出，但不属于label的样本，必须指出与本次错误原因相关的**关键动作**和/或**关键对象**，并给出至少1个示例query。
     若错误涉及动作混淆，正负例均需覆盖相关动作；若错误涉及参数混淆，正负例均需覆盖关键参数及其不同取值。
3. 不要臆测工具定义中未提供的信息；如果信息不足以确定唯一原因，优先选择“设备定义模糊”或“query表述模糊”，并说明缺失的信息。
4. 原因类型只能填写一个最主要的原因类型。

query：`{user_query}`
label：`{entity_str}`
模型输出：`{model_output}`
label对应的工具定义：`{label_tool_definition}`
模型输出对应的工具定义：`{model_tool_definition}`

输出格式：
{{
    "原因类型":"",
    "理由":"",
    "修正方案":""
}}"""


# PROMPT_TEMPLATE_4
PROMPT_TEMPLATE = """我在分析编排模型的badcase，请判断模型输出和label不一致的原因类型，并给出理由和修正方案。

## 一、原因类型
原因类型仅可从以下五类中选择：
1. 设备定义模糊
2. query表述模糊
3. 模型输出和label均正确
4. label错误
5. 模型错误

## 二、判定标准
1. **设备定义模糊**：label工具或模型输出工具的设备名称、功能描述、参数定义、参数取值范围等存在歧义、不完整或容易混淆的情况，导致无法唯一判断应调用哪个工具。
2. **query表述模糊**：query中未明确设备、目标动作、关键参数或对象范围，存在多种合理理解，导致无法唯一映射到某个工具。
3. **模型输出和label均正确**：label与模型输出虽然文本形式不同，但表达的是相同设备、相同动作意图和相同关键参数，且两者对应的工具均能正确满足query需求。
4. **label错误**：query与label存在以下任一不匹配时，判定为label错误：
   - **设备名称不匹配**：label对应的设备与query中指定或隐含的设备不一致；
   - **设备描述/功能不匹配**：label对应的功能无法满足query表达的需求；
   - **设备参数不匹配**：label缺少、错误设置或错误理解query中的关键参数；
   - **动作语义不匹配**：query中的动作与label工具动作不一致。例如，“开”“打开”“启动”等动作应对应`turn_on`类工具；“设为”“调到”“设置”等动作应对应`set_xxx`类工具，不能错误映射为其他动作。
   判定为label错误时，修正方案必须直接给出**修正后的label**。
5. **模型错误**：label正确且清晰、query表达明确、工具定义无歧义，但模型输出在设备、动作、对象或关键参数上与query及正确label不一致。

## 三、输出要求
1. “理由”用**尽可能简洁的一句话**说明判定原因。
2. 修正方案必须严格匹配原因类型：
   - 对于**设备定义模糊**：给出修改后的清晰工具定义。
   - 对于**query表述模糊**：给出修改后的清晰query。
   - 对于**模型输出和label均正确**：说明两者语义等价，无需修改。
   - 对于**label错误**：给出修正后的label。
   - 对于**模型错误**：给出可执行的训练数据优化方案，且必须同时覆盖以下两类样本：
     1. **正例样本构造策略**：详细说明应新增哪些正确映射到label的样本，必须指出与本次错误原因相关的**关键动作**和/或**关键对象**，并给出至少1个示例query。
     2. **负例样本构造策略**：负例样本的label与正例样本的label是不相等的，详细说明应新增哪些模型易混淆但不属于原正例label的样本，必须指出与本次错误原因相关的**关键动作**和/或**关键对象**，并给出至少1个示例query。
     若错误涉及动作混淆，正负例均需覆盖相关动作；若错误涉及参数混淆，正负例均需覆盖关键参数及其不同取值。
3. 不要臆测工具定义中未提供的信息；如果信息不足以确定唯一原因，优先选择“设备定义模糊”或“query表述模糊”，并说明缺失的信息。
4. 原因类型只能填写一个最主要的原因类型。

query：`{user_query}`
label：`{entity_str}`
模型输出：`{model_output}`
label对应的工具定义：`{label_tool_definition}`
模型输出对应的工具定义：`{model_tool_definition}`

输出格式：
{{
    "原因类型":"",
    "理由":"",
    "修正方案":""
}}"""



# ==================== 工具定义处理 ====================

def load_tools_from_jsonl(jsonl_path: str) -> list:
    """
    从jsonl加载工具定义，每行是一个完整的 tool.service 定义
    返回: [tool_def, ...]
    """
    tools = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            tools.append(obj['function'])
    return tools


def get_tool_definition_json(tool_name: str, service: str, tools: list) -> dict:
    """
    获取工具定义
    tool_name: jsonl中的完整name (如 fan.kong_diao_kong_diao_song_feng)
    service: 服务名 (如 turn_on)
    """
    service_key = f"{service}_service"
    for tool in tools:
        if tool['name'] == tool_name:
            properties = tool.get('parameters', {}).get('properties', {})
            if service_key in properties:
                return tool
    raise ValueError(f"未找到 {tool_name}.{service}")


# ==================== 数据处理 ====================

def parse_entity_str(entity_str: str) -> dict:
    """解析实体字符串，处理 nan 和空值"""
    # 处理 nan 和 None
    if entity_str is None or (isinstance(entity_str, float) and pd.isna(entity_str)):
        return {}
    # 处理字符串形式的 nan
    if isinstance(entity_str, str) and entity_str.strip().lower() in ('nan', 'none', ''):
        return {}
    if not entity_str:
        return {}
    return strip_strings(json5.loads(entity_str))


# ==================== 模型调用 ====================

def call_model_with_retry(
    prompt: str,
    model: str = DEFAULT_MODEL,
    max_retries: int = 5,
    retry_delay: float = 2.0,
    backoff_factor: float = 1.5
) -> tuple:
    """
    调用模型，支持重试逻辑
    返回: (content, time_cost, status_code)
    """
    last_error = None
    delay = retry_delay

    for attempt in range(1, max_retries + 1):
        try:
            content, _, time_cost, status_code = call_ai_api(
                prompt, model, MODEL_CONFIG[model]
            )
            if content and status_code == 200:
                return content, time_cost, status_code
            last_error = f"status_code={status_code}"
            logger.warning(f"第{attempt}次尝试失败: status_code={status_code}")
        except Exception as e:
            last_error = str(e)
            logger.warning(f"第{attempt}次尝试异常: {e}")

        if attempt < max_retries:
            time.sleep(delay)
            delay *= backoff_factor

    raise RuntimeError(f"达到最大重试次数({max_retries})，最后错误: {last_error}")


def check_single_badcase(
    row_data: dict,
    tools: dict,
    check_idx: int,
    max_retries: int = 5,
    retry_delay: float = 2.0,
    print_prompt_prob: float = 0.05
) -> dict:
    """
    执行单次badcase分析
    """
    dialog_id = row_data.get('dialog_id', check_idx)
    user = row_data.get('user', '')
    entity_str = row_data.get('实体', '')
    model_output = row_data.get('模型输出', '')

    # 解析实体和模型输出
    entity = parse_entity_str(entity_str)
    model = parse_entity_str(model_output)

    # 获取label的工具名和service
    label_tool_name = ''
    label_service = ''
    if entity:
        domain = entity.get('domain', '').strip()
        entity_id = entity.get('entityId', '').strip()
        label_service = entity.get('service', '').strip()
        if domain and entity_id:
            label_tool_name = f"{domain}.{entity_id}"

    # 获取模型输出的工具名和service
    model_tool_name = ''
    model_service = ''
    if model:
        domain = model.get('domain', '').strip()
        entity_id = model.get('entityId', '').strip()
        model_service = model.get('service', '').strip()
        if domain and entity_id:
            model_tool_name = f"{domain}.{entity_id}"

    if not label_tool_name and not model_tool_name:
        return {
            'dialog_id': dialog_id,
            'check_idx': check_idx,
            '原因类型': '设备定义模糊',
            '理由': '无法确定工具名',
            '修正方案': '无法修正'
        }

    # 获取工具定义
    label_tool_def_text = ''
    model_tool_def_text = ''

    if label_tool_name:
        try:
            label_tool_def = get_tool_definition_json(label_tool_name, label_service, tools)
            label_tool_def_text = json.dumps(label_tool_def, ensure_ascii=False, indent=2)
        except ValueError as e:
            label_tool_def_text = f"未找到工具定义: {e}"

    if model_tool_name:
        try:
            model_tool_def = get_tool_definition_json(model_tool_name, model_service, tools)
            model_tool_def_text = json.dumps(model_tool_def, ensure_ascii=False, indent=2)
        except ValueError as e:
            model_tool_def_text = f"未找到工具定义: {e}"

    # 构建提示词
    prompt = PROMPT_TEMPLATE.format(
        user_query=user,
        entity_str=entity_str,
        model_output=model_output,
        label_tool_definition=label_tool_def_text,
        model_tool_definition=model_tool_def_text
    )

    # 随机打印提示词
    if random.random() < print_prompt_prob:
        logger.info(f"===== 提示词示例 (dialog_id={dialog_id}) =====")
        logger.info(f"Query: {user[:50]}...")
        logger.info(f"Label工具: {label_tool_name}.{label_service}")
        logger.info(f"模型工具: {model_tool_name}.{model_service}")
        logger.info(f"提示词:\n{prompt[:1500]}...")
        logger.info("=" * 50)

    # 调用模型
    result = {
        '原因类型': '模型调用失败',
        '理由': '调用失败',
        '修正方案': '需重试'
    }

    for attempt in range(1, max_retries + 1):
        try:
            content, time_cost, status_code = call_model_with_retry(
                prompt, DEFAULT_MODEL, max_retries=1, retry_delay=retry_delay
            )

            # 解析JSON响应
            content = content.strip()
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content)
            parsed = json.loads(content)

            result = {
                '原因类型': parsed.get('原因类型', '未知'),
                '理由': parsed.get('理由', ''),
                '修正方案': parsed.get('修正方案', '')
            }
            break

        except Exception as e:
            logger.error(f"dialog_id={dialog_id} check_{check_idx+1} 调用异常: {e}")
            if attempt >= max_retries:
                result = {
                    '原因类型': '模型调用失败',
                    '理由': f'调用异常: {str(e)[:50]}',
                    '修正方案': '需重试'
                }
                break

    return {
        'dialog_id': dialog_id,
        'check_idx': check_idx,
        **result
    }


def check_all_badcase(
    excel_path: str,
    tool_jsonl_path: str,
    sheet_name: str,
    output_path: str = None,
    max_workers: int = 10,
    max_retries: int = 5,
    retry_delay: float = 2.0,
    print_prompt_prob: float = 0.05
) -> List[Dict[str, Any]]:
    """
    检查所有badcase
    """
    # 加载工具定义
    logger.info(f"加载工具定义: {tool_jsonl_path}")
    tools = load_tools_from_jsonl(tool_jsonl_path)
    logger.info(f"共加载 {len(tools)} 个工具定义")

    # 读取Excel
    logger.info(f"读取Excel: {excel_path}, sheet={sheet_name}")
    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    logger.info(f"共 {len(df)} 行数据")

    # 并发检查
    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for idx, row in df.iterrows():
            row_data = {
                'dialog_id': row.get('dialog_id', idx),
                'user': row.get('user', ''),
                '实体': row.get('实体', ''),
                '模型输出': row.get('模型输出', '')
            }
            future = executor.submit(
                check_single_badcase,
                row_data,
                tools,
                idx,
                max_retries,
                retry_delay,
                print_prompt_prob
            )
            futures[future] = idx

        for future in as_completed(futures):
            idx = futures[future]
            try:
                result = future.result()
                results.append(result)
                if len(results) % 10 == 0:
                    logger.info(f"已完成 {len(results)}/{len(df)}")
            except Exception as e:
                logger.error(f"行{idx}检查异常: {e}")
                results.append({
                    'dialog_id': idx,
                    'check_idx': idx,
                    '原因类型': '检查异常',
                    '理由': str(e)[:50],
                    '修正方案': '需重试'
                })

    # 按顺序排列
    results.sort(key=lambda x: x.get('check_idx', 0))

    # 添加到DataFrame
    result_df = df.copy()
    result_df['原因类型'] = [r.get('原因类型', '') for r in results]
    result_df['理由'] = [r.get('理由', '') for r in results]
    result_df['修正方案'] = [r.get('修正方案', '') for r in results]

    # 保存
    if output_path:
        result_df.to_excel(output_path, index=False)
        logger.info(f"结果已保存到: {output_path}")

    # 统计
    logger.info("\n原因类型统计:")
    type_counts = pd.DataFrame(results)['原因类型'].value_counts()
    for t, c in type_counts.items():
        logger.info(f"  {t}: {c}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='分析badcase')
    parser.add_argument('--excel_file', type=str, required=True, help='Excel文件路径')
    parser.add_argument('--tool_jsonl', type=str, required=True, help='工具定义jsonl路径')
    parser.add_argument('--output_file', type=str, required=True, help='输出Excel路径')
    parser.add_argument('--sheet_name', type=str, default='Sheet1', help='工作表名')
    parser.add_argument('--max_workers', type=int, default=50, help='最大并发数')
    parser.add_argument('--max_retries', type=int, default=5, help='最大重试次数')
    parser.add_argument('--retry_delay', type=float, default=2.0, help='重试延迟(秒)')
    parser.add_argument('--print_prompt_prob', type=float, default=0.05, help='打印提示词概率')
    args = parser.parse_args()

    check_all_badcase(
        excel_path=args.excel_file,
        tool_jsonl_path=args.tool_jsonl,
        sheet_name=args.sheet_name,
        output_path=args.output_file,
        max_workers=args.max_workers,
        max_retries=args.max_retries,
        retry_delay=args.retry_delay,
        print_prompt_prob=args.print_prompt_prob
    )


    # excel_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260809/mgr数据-epoch3.xlsx"
    # tool_jsonl = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260809/smart_home_tool_api_260803_split.jsonl"
    # output_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260809/mgr数据-epoch3-分析.xlsx"

    # check_all_badcase(
    #     excel_path=excel_file,
    #     tool_jsonl_path=tool_jsonl,
    #     sheet_name="Sheet1",
    #     output_path=output_file,
    #     max_workers=20,
    #     max_retries=5,
    #     retry_delay=2.0
    # )
    # excel_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260809/service_data不为空-epoch3.xlsx"
    # tool_jsonl = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260809/smart_home_tool_api_260803_split.jsonl"
    # output_file = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260809/service_data不为空-epoch3-分析.xlsx"

    # check_all_badcase(
    #     excel_path=excel_file,
    #     tool_jsonl_path=tool_jsonl,
    #     sheet_name="Sheet1",
    #     output_path=output_file,
    #     max_workers=20,
    #     max_retries=5,
    #     retry_delay=2.0
    # )