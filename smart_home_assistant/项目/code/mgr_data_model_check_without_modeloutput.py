"""
mgr数据实体标注检查脚本
仅检查实体标注是否正确，判断是否应该加入训练集
"""
import json
import logging
import os
import re
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Optional, Dict, Any, List
from util import *
import pandas as pd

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
            os.path.join(os.path.dirname(__file__), f"mgr_check_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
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

PROMPT_TEMPLATE_OLD = """你是一个智能家居数据标注质量检查员。
## 任务
给定用户Query、实体标注和工具定义，判断该实体标注是否正确，是否应该加入训练集。

## 判断原则
### 核心逻辑
1. **认真解析工具定义，判断该工具真正的操作对象以及提供的相关功能**
   - 因为工具定义描述较为模糊，所以首先需要认真确定该工具真正的操作对象到底是 主设备 还是 主设备下的子设备，具体可分析工具名称(name)、工具描述(description)、参数名称(包括一级参数名称[parameters.properties 的 *_service 参数]，二级参数名称[parameters.properties.*_service.properties 的 service和service_data] 和 三级参数名称[parameters.properties.*_service.properties.service_data.properties 中的参数名]) 以及参数描述(包括 parameters.properties 的 *_service.description 和 parameters.properties.*_service.properties.service_data.properties 的 参数名.description) 等等，真正的操作对象位置不一定，需要整体分析
   - 比如工具描述中说的是净化器，但是在参数的描述中说的是净化器的风扇，那操作对象就应该是 主设备下的子设备即净化器的风扇
   - 比如参数描述中说的是海信冰箱，但是在参数的描述中说的是海信冰箱冷冻室，那操作对象就应该是 主设备下的子设备即海信冰箱的冷冻室
   - 如果工具定义中没有提及子设备，那就将主设备确定为操作对象
   - parameters.properties 下的每一个 *_service 都是一个功能，需要结合操作对象，工具名、工具描述、参数名、参数描述确定最终提供的功能
2. **训练集的目的是让模型学到正确的映射**
   - 如果实体标注正确 → 加入，让模型学习正确的映射
   - 如果实体标注错误 → 不加入，避免强化错误标注
   - 如果工具定义本身有明显的定义模糊、歧义或错误 → 不加入，并在reason中显式说明认为定义模糊、歧义或错误的原因
3. **参数匹配原则**
   - 参数值必须在工具定义允许的枚举范围内
   - 用户给的数值要准确映射到工具参数
   - 如果用户说具体数字，用具体数字；如果说模糊词（最高/最低），按工具定义及语义映射
4. **工具定义歧义处理**
   - 如果工具定义本身描述明显模糊或有歧义，导致无法判断实体标注的对错 → 不加入训练集，容易让模型学习混乱

### 判断流程
1. 认真解析工具定义，判断该工具真正的操作对象以及提供的相关功能
2. 根据用户Query确定用户的真实意图
3. 检查实体标注是否符合工具定义和用户意图
4. 根据核心逻辑决定是否加入训练集

### 输出要求
必须输出JSON格式，包含：
- reason: 判断理由，必须指出当前的操作对象是什么，与工具定义的操作对象是否匹配，**必须具体指出工具定义与Query/参数之间的不匹配点**，不要说泛泛的片汤话。
  - 例如：不要说"缺少XXX工具" 之类的总结原因，而要说"Query要求调温度，但工具定义的操作对象是风扇而非空调"
  - 例如：不要说"参数值错误"，而要说"Query要求温度30度，但工具定义的合法范围是16-28度"
  - reason总长度控制在100字以内，**最后一句必须是"综上所述我的结论是加"或"综上所述我的结论是不加"**
输出格式为：
json
{{
    "reason": "具体原因...综上所述我的结论是加或不加"
}}

## 输入数据
### 用户Query
`{user_query}`
### 工具定义
`{tool_definition}`
### 实体标注
`{entity_str}`

# 核心原则(必须遵守)
- 工具描述中如果说 不执行模式切换或者模型设置 不用参考此规则
- 实体中如果包含有 send_command 服务，这个服务的定义极其模糊，遇见了直接不加
- set_temperature 中如果Query中只有 temperature 的语义而没有 hvac_mode 语义的情况下，鼓励参数中有 hvac_mode 参数及合理的参数值，如果没有hvac_mode表明不是好的参数配置
- "切换/换一下/切一下 相关语义" → 如果定义有 toggle（状态反转）
- 扫地机中 start_pause 表示 暂时停止 和 相对于暂停的开始 的切换，而toggle 表示扫地机 最开始的启动 和 最终的终止 的切换，要注意分辨
- "打开/开启/启动/开 相关语义" → 如果定义有 turn_on（表示设备开始工作），选择turn_on优于set_类服务（设置具体参数）
- "调到/设置/设成 相关语义" → 如果定义有 set_类服务（设置具体参数），选择 set_类服务 优于turn_on（表示设备开始工作）
- "关闭/停止 相关语义" → 如果定义有 turn_off 就选择
- brightness_step_pct 是步进值，用于调大/小/亮/暗，为相对值
- brightness_pct 是绝对值，直接调为某个值
- percentage 是绝对值，为 0 时可以代表关闭，也可以代表最低
- 湿润 可代表枚举值 wet，moist 应代表偏湿、微湿的语义
- percentage_step 是步进值，用于调大/小相关语义，为相对值；当Query显式设置百分比时 percentage_step 为该数值，比如 percentage_step=25，当没有显示设置百分比但设置档位相关语义时，percentage_step=档位数*工具描述中attributes.percentage_step，当没有显式设置百分比或档位时，percentage_step=工具描述中attributes.percentage_step
- 小米网关中 value 的事件应该是从Query中原样提取出，并非总结

请分析并输出判断结果："""

PROMPT_TEMPLATE = """你是一个智能家居数据标注质量检查员。
## 任务
给定用户Query、实体标注和工具定义，判断该实体标注是否正确，是否应该加入训练集。

## 判断原则
### 第一优先级：判断操作对象是否正确
- 因为工具定义描述较为模糊，所以首先需要认真确定该工具真正的操作对象到底是 主设备 还是 主设备下的子设备，具体可分析工具名称(name)、工具描述(description)、参数名称(包括一级参数名称[parameters.properties 的 *_service 参数]，二级参数名称[parameters.properties.*_service.properties 的 service和service_data] 和 三级参数名称[parameters.properties.*_service.properties.service_data.properties 中的参数名]) 以及参数描述(包括 parameters.properties 的 *_service.description 和 parameters.properties.*_service.properties.service_data.properties 的 参数名.description) 等等，真正的操作对象位置不一定，需要整体分析
- 比如工具描述中说的是净化器，但是在参数的描述中说的是净化器的风扇，那操作对象就应该是 主设备下的子设备即净化器的风扇
- 比如参数描述中说的是海信冰箱，但是在参数的描述中说的是海信冰箱冷冻室，那操作对象就应该是 主设备下的子设备即海信冰箱的冷冻室
- 如果工具定义中没有提及子设备，那就将主设备确定为操作对象
- **如果工具定义的操作对象和Query语义的操作对象不匹配 → 直接判定为"不加"，不再进行后续判断**
### 第二优先级：判断功能是否正确（仅在操作对象正确时执行）
- parameters.properties 下的每一个 *_service 都是一个功能，需要结合操作对象，工具名、工具描述、参数名、参数描述确定最终提供的功能
- **检查用户Query、实体标注中的服务（service）是否与工具定义提供的功能匹配，如果不匹配 → 直接判定为"不加"，不再进行后续判断**
### 第三优先级：判断参数是否正确（仅在操作对象和功能都正确时执行），包括但不限于
- 检查参数值是否在工具定义的合法范围内
- 检查参数值是否准确映射了用户意图
- 检查参数值格式和类型是否符合参数定义
- 如果参数为枚举类型，检查参数值是否在工具定义允许的枚举范围内
### **补充判断原则：工具定义歧义处理**
- 如果用户Query或工具定义本身描述明显模糊或有歧义，导致无法判断实体标注的对错 → 不加入训练集，容易让模型学习混乱
- **特别注意：实体中如果包含 send_command 服务，该服务定义极其模糊，遇见了直接不加**
### 判断流程
0. 检查用户Query或工具定义本身是否明显模糊或有歧义
   - **是 → 直接输出"不加"，结束判断，并在reason中说明歧义原因**
   - 否 → 进入第1步
1. 解析工具定义，确定真正的操作对象（主设备或子设备）
2. 检查用户Query中的操作对象是否与工具定义匹配
   - **不匹配 → 直接输出"不加"，结束判断**
   - 匹配 → 进入第3步
3. 检查用户Query语义和实体标注中的服务（service）是否与工具定义提供的功能匹配
   - **不匹配 → 直接输出"不加"，结束判断**
   - 匹配 → 进入第4步
4. 检查实体标注中的参数是否符合工具定义和用户Query意图
5. 根据以下规则决定是否加入训练集：
   - 用户Query或工具定义歧义 → **不加**
   - 操作对象错误 → **不加**（无论功能和参数对错）
   - 操作对象正确 + 功能错误 → **不加**（无论参数对错）
   - 操作对象正确 + 功能正确 + 参数错误 → **不加**
   - 操作对象正确 + 功能正确 + 参数正确 → **加**

### 输出要求
必须输出JSON格式，包含：
- reason: 判断理由，**必须明确指出用户Query和工具定义中的操作对象是什么，是否匹配**。再继续说明功能或参数的对错。**必须具体指出工具定义与Query/参数之间的不匹配点**，不要说泛泛的片汤话。
  - 正确示例：'用户Query中操作对象为净化器，但是工具定义中操作对象为净化器的风扇，不匹配。综上所述我的结论是不加'
  - 正确示例：'操作对象匹配（空调），功能匹配（set_temperature），但Query要求温度30度，工具定义合法范围16-28度，参数错误。综上所述我的结论是不加'
  - 错误示例：'缺少XXX工具'（片汤话）
  - 错误示例：'参数值错误'（未具体说明）
- reason总长度控制在100字以内
- **最后一句必须是"综上所述我的结论是加"或"综上所述我的结论是不加"**

输出格式为：
json
{{
    "reason": "具体原因...综上所述我的结论是加或不加"
}}

## 输入数据
### 用户Query
`{user_query}`
### 工具定义
`{tool_definition}`
### 实体标注
`{entity_str}`

## 核心原则(必须遵守)
- 工具描述中如果说 不执行模式切换或者模型设置 不用参考此规则
- 实体中如果包含有 send_command 服务，这个服务的定义极其模糊，遇见了直接不加
- set_temperature 中如果Query中只有 temperature 的语义而没有 hvac_mode 语义的情况下，鼓励参数中有 hvac_mode 参数及合理的参数值，如果没有hvac_mode表明不是好的参数配置
- "切换/换一下/切一下 相关语义" → 如果定义有 toggle（状态反转）
- 扫地机中 start_pause 表示 暂时停止 和 相对于暂停的开始 的切换，而toggle 表示扫地机 最开始的启动 和 最终的终止 的切换，要注意分辨
- "打开/开启/启动/开 相关语义" → 如果定义有 turn_on（表示设备开始工作），选择turn_on优于set_类服务（设置具体参数）
- "调到/设置/设成 相关语义" → 如果定义有 set_类服务（设置具体参数），选择 set_类服务 优于turn_on（表示设备开始工作）
- 如果Query中既有开相关语义且有调相关语义且有 turn_on 和 set_类服务 服务，选择turn_on优于set_类服务
- "关闭/停止 相关语义" → 如果定义有 turn_off 就选择
- brightness_step_pct 是步进值，用于调大/小/亮/暗，为相对值
- brightness_pct 是绝对值，直接调为某个值
- percentage 是绝对值，为 0 时可以代表关闭，也可以代表最低
- 湿润 可代表枚举值 wet，moist 应代表偏湿、微湿的语义
- percentage_step 是步进值，用于调大/小相关语义，为相对值；当Query显式设置百分比时 percentage_step 为该数值，比如 percentage_step=25，当没有显示设置百分比但设置档位相关语义时，percentage_step=档位数*工具描述中attributes.percentage_step，当没有显式设置百分比或档位时，percentage_step=工具描述中attributes.percentage_step
- 小米网关中 value 的事件应该是从Query中原样提取出，并非总结

请分析并输出判断结果："""


# ==================== 工具定义处理 ====================

def load_tools(tool_json_path: str) -> dict:
    """加载工具定义，返回字典"""
    with open(tool_json_path, 'r', encoding='utf-8') as f:
        tool_data = json.load(f)
        tool_data = strip_strings(tool_data)
    tools = {}
    for item in tool_data:
        func = item['function']
        name = func['name']
        tools[name] = func
    return tools


def get_tool_definition_json(tool_name: str, tools: dict) -> dict:
    """获取工具定义JSON"""
    if tool_name not in tools:
        raise ValueError(f"工具 {tool_name} 未找到")
    return tools[tool_name]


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

    Args:
        prompt: 提示词
        model: 模型名称
        max_retries: 最大重试次数
        retry_delay: 初始重试延迟（秒）
        backoff_factor: 退避因子

    Returns:
        (content, time_cost, status_code)
    """
    last_error = None
    delay = retry_delay

    for attempt in range(1, max_retries + 1):
        try:
            content, _, time_cost, status_code = call_ai_api(
                prompt, model, MODEL_CONFIG[model]
            )
            # 检查响应是否有效
            if content and status_code == 200:
                return content, time_cost, status_code

            # 如果状态码不是200，认为是错误
            last_error = f"status_code={status_code}"
            logger.warning(f"第{attempt}次尝试失败: status_code={status_code}")

        except Exception as e:
            last_error = str(e)
            logger.warning(f"第{attempt}次尝试异常: {e}")

        # 如果不是最后一次尝试，等待后重试
        if attempt < max_retries:
            logger.info(f"等待{delay:.1f}秒后重试...")
            time.sleep(delay)
            delay *= backoff_factor

    # 所有重试都失败
    raise RuntimeError(f"达到最大重试次数({max_retries})，最后错误: {last_error}")


def check_single(
    row_data: dict,
    tools: dict,
    check_idx: int,
    max_retries: int = 5,
    retry_delay: float = 2.0
) -> dict:
    """
    执行单次检查

    Args:
        row_data: 行数据
        tools: 工具定义字典
        check_idx: 检查序号（从0开始）
        max_retries: 最大重试次数
        retry_delay: 初始重试延迟
    """
    dialog_id = row_data['dialog_id']
    user = row_data['user']
    entity_str = row_data['entity_str']

    # 解析实体（entity_str 是 JSON 数组）
    entity_list = parse_entity_str(entity_str)

    # entity_str 是数组，取第一个实体
    if isinstance(entity_list, list) and len(entity_list) > 0:
        entity = entity_list[0]
    else:
        raise ValueError(f"dialog_id={dialog_id} 实体为空或格式错误")

    # 从实体中获取工具名称（entityId 已经包含完整名称，如 fan.xxx）
    tool_name = ''
    if entity:
        tool_name = entity.get('entityId', '').strip()
    else:
        raise ValueError(f"dialog_id={dialog_id} 实体为空")

    if not tool_name:
        raise ValueError(f"dialog_id={dialog_id} entityId 为空")

    # 获取工具定义JSON
    try:
        tool_def_json = get_tool_definition_json(tool_name, tools)
        tool_def_text = json.dumps(tool_def_json, ensure_ascii=False, indent=2)
    except ValueError as e:
        raise ValueError(f"dialog_id={dialog_id} {e}")

    # 构建提示词
    prompt = PROMPT_TEMPLATE.format(
        tool_definition=tool_def_text,
        user_query=user,
        entity_str=entity_str
    )

    # 调用模型（带重试）
    result = {'reason': '调用失败'}
    for attempt in range(1, max_retries + 1):
        try:
            content, time_cost, status_code = call_model_with_retry(
                prompt, DEFAULT_MODEL, max_retries=1, retry_delay=retry_delay
            )

            # 解析JSON响应
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
            result = strip_strings(json.loads(content))

            # 验证返回格式
            if 'reason' not in result:
                logger.warning(f"dialog_id={dialog_id} check_{check_idx+1} 返回格式不对: {result}")
                result = {
                    'reason': '模型返回格式错误'
                }

            break

        except Exception as e:
            logger.error(f"dialog_id={dialog_id} check_{check_idx+1} 调用异常: {e}")
            if attempt >= max_retries:
                result = {
                    'reason': f'调用异常: {e}'
                }
                break

    # 解析reason最后一句得出结论
    reason = result.get('reason', '')
    # 提取最后一句（按句号分割）
    sentences = reason.split('。')
    last_sentence = sentences[-1].strip() if sentences else ''
    # 判断是加还是不加
    if '综上所述我的结论是加' in last_sentence:
        is_add = '加'
    elif '综上所述我的结论是不加' in last_sentence:
        is_add = '不加'
    else:
        is_add = '未知'
        logger.warning(f"dialog_id={dialog_id} check_{check_idx+1} 无法解析结论，最后一句: {last_sentence}")

    return {
        'dialog_id': dialog_id,
        'check_idx': check_idx,
        'is_add': is_add,
        'reason': reason
    }


def check_all_rows(
    excel_path: str,
    tool_json_path: str,
    sheet_name: str,
    output_path: str = None,
    max_workers: int = 10,
    max_retries: int = 5,
    retry_delay: float = 2.0,
    check_count: int = 5
) -> List[Dict[str, Any]]:
    """
    检查所有数据，支持多线程并发，每条数据检查多次

    Args:
        excel_path: Excel文件路径
        tool_json_path: 工具定义JSON路径
        sheet_name: Sheet名称
        output_path: 输出文件路径（可选）
        max_workers: 最大并发线程数
        max_retries: 单次调用最大重试次数
        retry_delay: 初始重试延迟（秒）
        check_count: 每条数据的检查次数
    """
    # 加载工具定义
    logger.info(f"加载工具定义: {tool_json_path}")
    tools = load_tools(tool_json_path)
    logger.info(f"共加载 {len(tools)} 个工具定义")

    # 读取Excel
    logger.info(f"读取Excel: {excel_path}, Sheet: {sheet_name}")
    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    df = strip_df_strings(df)

    # 收集所有行
    rows = df.to_dict('records')

    total_rows = len(rows)
    total_tasks = total_rows * check_count
    logger.info(f"共 {total_rows} 条数据待检查，每条检查 {check_count} 次，总计 {total_tasks} 个任务")

    # 构建所有任务（拆平）
    tasks = []
    for row in rows:
        for check_idx in range(check_count):
            tasks.append((row, check_idx))

    # 并发检查
    results = []
    completed = 0
    lock = threading.Lock()

    def process_task(task):
        row, check_idx = task
        return check_single(row, tools, check_idx, max_retries, retry_delay)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_task = {
            executor.submit(process_task, task): task
            for task in tasks
        }

        for future in as_completed(future_to_task):
            task = future_to_task[future]
            row, check_idx = task
            try:
                result = future.result()
                with lock:
                    results.append(result)
                    completed += 1
                    if completed % 10 == 0 or completed == total_tasks:
                        logger.info(f"进度: {completed}/{total_tasks}")
            except Exception as e:
                logger.error(f"dialog_id={row['dialog_id']} check_{check_idx+1} 异常: {e}")
                with lock:
                    # 异常时返回默认结果
                    results.append({
                        'dialog_id': row['dialog_id'],
                        'check_idx': check_idx,
                        'is_add': '不加',
                        'reason': f'异常: {e}'
                    })
                    completed += 1

    # 按 dialog_id 和 check_idx 排序结果
    results.sort(key=lambda x: (x['dialog_id'], x['check_idx']))

    # 按 dialog_id 分组
    grouped_results = {}
    for result in results:
        dialog_id = result['dialog_id']
        if dialog_id not in grouped_results:
            grouped_results[dialog_id] = []
        grouped_results[dialog_id].append(result)

    # 保存结果到Excel
    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        # 添加 2*check_count 列（模型判断、原因）
        for i in range(check_count):
            df[f'模型判断{i+1}'] = df['dialog_id'].map(lambda x: None)
            df[f'原因{i+1}'] = df['dialog_id'].map(lambda x: None)

        for dialog_id, check_results in grouped_results.items():
            idx_list = df[df['dialog_id'] == dialog_id].index.tolist()
            if idx_list:
                # 按 check_idx 排序
                check_results.sort(key=lambda x: x['check_idx'])
                for i, check_result in enumerate(check_results):
                    df.loc[idx_list[0], f'模型判断{i+1}'] = check_result['is_add']
                    df.loc[idx_list[0], f'原因{i+1}'] = check_result['reason']

        df.to_excel(output_path, sheet_name=sheet_name, index=False)
        logger.info(f"结果已保存: {output_path}")

    # 统计（基于第一次检查的结果）
    first_check_results = [r for r in results if r['check_idx'] == 0]
    add_count = sum(1 for r in first_check_results if r['is_add'] == '加')
    not_add_count = sum(1 for r in first_check_results if r['is_add'] == '不加')

    logger.info(f"检查完成！")
    logger.info(f"  总任务数: {len(results)}")
    logger.info(f"  每条检查次数: {check_count}")
    logger.info(f"  加(第1次检查): {add_count} ({100*add_count/len(first_check_results):.1f}%)")
    logger.info(f"  不加(第1次检查): {not_add_count} ({100*not_add_count/len(first_check_results):.1f}%)")

    return results


def convert_training_data_to_check_format(
    input_file: str,
    output_file: str,
    sheet_name: str = "训练集V2"
) -> pd.DataFrame:
    """
    将训练集数据转换为检查脚本的输入格式

    Args:
        input_file: 输入 Excel 文件路径
        output_file: 输出 Excel 文件路径
        sheet_name: 输入 sheet 名称

    Returns:
        转换后的 DataFrame
    """
    # 读取训练集
    logger.info(f"读取训练集: {input_file}, Sheet: {sheet_name}")
    df = pd.read_excel(input_file, sheet_name=sheet_name)
    df = strip_df_strings(df)

    logger.info(f"共 {len(df)} 行数据")

    # 添加 dialog_id
    df['dialog_id'] = range(1, len(df) + 1)

    # 转换列名：query → user
    df = df.rename(columns={'query': 'user'})

    # 构造 entity_str
    def create_entity_str(row):
        # 解析 service_data
        service_data_str = row['service_data']
        if isinstance(service_data_str, str):
            try:
                service_data = json5.loads(service_data_str)
            except:
                service_data = {}
        else:
            service_data = service_data_str if service_data_str else {}

        # 构造实体
        entity = {
            "entityId": row['tool_name'],
            "domain": row['tool_name'].split('.')[0] if '.' in row['tool_name'] else '',
            "service": row['service'],
            "service_data": service_data
        }

        # 返回 JSON 数组格式
        return json.dumps([entity], ensure_ascii=False)

    df['entity_str'] = df.apply(create_entity_str, axis=1)

    # 调整列顺序：将新增/转换的列放在前面，其余列保留
    front_cols = ['dialog_id', 'user', 'tools', 'entity_str']
    other_cols = [col for col in df.columns if col not in front_cols]
    result_df = df[front_cols + other_cols].copy()

    # 保存结果
    result_df.to_excel(output_file, index=False)
    logger.info(f"转换完成，已保存到: {output_file}")
    logger.info(f"输出列: {list(result_df.columns)}")

    return result_df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='mgr数据模型检查')
    parser.add_argument('--excel', type=str,
                        default='/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260805/mgr数据模型检查/实验记录-mgr数据-两个lora模型.xlsx',
                        help='Excel文件路径')
    parser.add_argument('--tools', type=str,
                        default='/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260803/smart_home_tool_api_260803.json',
                        help='工具定义JSON路径')
    parser.add_argument('--sheet', type=str,
                        default='mgr数据-epoch2-已标注',
                        help='Sheet名称')
    parser.add_argument('--output', type=str,
                        default=None,
                        help='输出文件路径')
    parser.add_argument('--workers', type=int,
                        default=100,
                        help='最大并发线程数')
    parser.add_argument('--max-retries', type=int,
                        default=5,
                        help='单次调用最大重试次数')
    parser.add_argument('--retry-delay', type=float,
                        default=2.0,
                        help='初始重试延迟（秒）')
    parser.add_argument('--check-count', type=int,
                        default=5,
                        help='每条数据的检查次数')

    args = parser.parse_args()

    if args.output is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        safe_sheet_name = args.sheet.replace('/', '_').replace('\\', '_')
        args.output = f'/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260805/mgr数据模型检查/check_result_{safe_sheet_name}_{timestamp}.xlsx'

    check_all_rows(
        excel_path=args.excel,
        tool_json_path=args.tools,
        sheet_name=args.sheet,
        output_path=args.output,
        max_workers=args.workers,
        max_retries=args.max_retries,
        retry_delay=args.retry_delay,
        check_count=args.check_count
    )
