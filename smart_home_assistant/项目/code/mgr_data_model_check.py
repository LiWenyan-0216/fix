"""
mgr数据模型检查脚本
检查实体标注和模型输出是否正确，判断是否应该加入训练集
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

PROMPT_TEMPLATE = """你是一个智能家居数据标注质量检查员。
## 任务
给定用户Query、实体标注、模型输出和工具定义，判断该数据是否应该加入训练集。

## 判断原则
### 核心逻辑
1. **认真解析工具定义，判断该工具真正的操作对象以及提供的相关功能**
   - 因为工具定义描述较为模糊，所以首先需要认真确定该工具真正的操作对象到底是 主设备 还是 主设备下的子设备，具体可分析工具名称(name)、工具描述(description)、参数名称(包括一级参数名称[parameters.properties 的 *_service 参数]，二级参数名称[parameters.properties.*_service.properties 的 service和service_data] 和 三级参数名称[parameters.properties.*_service.properties.service_data.properties 中的参数名]) 以及参数描述(包括 parameters.properties 的 *_service.description 和 parameters.properties.*_service.properties.service_data.properties 的 参数名.description) 等等，真正的操作对象位置不一定，需要整体分析
   - 比如工具描述中说的是净化器，但是在参数的描述中说的是净化器的风扇，那操作对象就应该是 主设备下的子设备即净化器的风扇
   - 比如参数描述中说的是海信冰箱，但是在参数的描述中说的是海信冰箱冷冻室，那操作对象就应该是 主设备下的子设备即海信冰箱的冷冻室
   - 如果工具定义中没有提及子设备，那就将主设备确定为操作对象
   - parameters.properties 下的每一个 *_service 都是一个功能，需要结合操作对象，工具名、工具描述、参数名、参数描述确定最终提供的功能
2. **训练集的目的是让模型学到正确的映射**
   - 如果实体标注正确、模型输出错误或为空 → 加入，让模型纠正
   - 如果实体标注错误、模型输出正确或为空 → 不加入，避免强化错误标注
   - 如果两者都正确 → 加入
   - 如果两者都错误 → 不加入，双方都错没有训练价值
   - 如果工具定义本身有明显的定义模糊、歧义或错误 → 不加入，并在reason中显式说明认为定义模糊、歧义或错误的原因
3. **参数匹配原则**
   - 参数值必须在工具定义允许的枚举范围内
   - 用户给的数值要准确映射到工具参数
   - 如果用户说具体数字，用具体数字；如果说模糊词（最高/最低），按工具定义及语义映射
4. **格式容错原则**
   - 如果实体和模型只是数据类型不同（如 "30" vs 30、90 vs "90"、"[0, 0, 255]" vs [0, 0, 255] "false" vs false 等等），但语义相同 → 加入
   - 这种情况下 reason 中要显式说明数据类型的不同
5. **工具定义歧义处理**
   - 如果工具定义本身描述明显模糊或有歧义，导致无法判断实体或模型输出的对错 → 不加入训练集，容易让模型学习混乱

### 判断流程
1. 认真解析工具定义，判断该工具真正的操作对象以及提供的相关功能
2. 根据用户Query确定用户的真实意图
3. 对比实体标注和模型输出，找出差异点
4. 判断每个差异中，谁更符合工具定义和用户意图
5. 根据核心逻辑决定是否加入训练集

### 输出要求
必须输出JSON格式，包含：
- reason: 判断理由，**必须具体指出工具定义与Query/参数之间的不匹配点**，不要说泛泛的片汤话。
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
### 模型输出
`{model_output}`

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


def compare_entity_and_model(entity: dict, model: dict) -> tuple:
    """
    比较实体和模型输出
    返回: (is_same, differences)
    - True: 完全一致
    - False: 只有参数值类型不同（如"30"vs30）
    - None: 存在其他差异（如设备ID、domain、service、参数值不同）
    """
    if not entity and not model:
        return True, []

    if not entity or not model:
        return None, ["一个为空一个不为空"]

    # 比较设备ID
    entity_id = entity['entityId']
    model_id = model['entityId']
    if entity_id != model_id:
        return None, [f"设备ID不同: 实体{entity_id} vs 模型{model_id}"]

    # 比较domain
    entity_domain = entity['domain']
    model_domain = model['domain']
    if entity_domain != model_domain:
        return None, [f"domain不同: 实体{entity_domain} vs 模型{model_domain}"]

    # 比较service
    entity_service = entity['service']
    model_service = model['service']
    if entity_service != model_service:
        return None, [f"服务不同: 实体{entity_service} vs 模型{model_service}"]

    # 比较service_data
    entity_data = entity.get('service_data', {})
    model_data = model.get('service_data', {})

    if entity_data == model_data:
        return True, []

    # 比较参数
    diffs = []
    type_only_diffs = []
    all_keys = set(entity_data.keys()) | set(model_data.keys())

    for key in all_keys:
        e_val = entity_data.get(key)
        m_val = model_data.get(key)
        if e_val != m_val:
            e_type = type(e_val).__name__
            m_type = type(m_val).__name__
            if str(e_val) == str(m_val) and e_type != m_type:
                type_only_diffs.append(f"参数{key}类型不同: 实体{e_type}={e_val} vs 模型{m_type}={m_val}")
            else:
                diffs.append(f"参数{key}值不同: 实体{e_val} vs 模型{m_val}")

    # 合并差异
    all_diffs = type_only_diffs + diffs

    # 如果只有类型差异（参数值语义相同只是类型不同）
    if not diffs and type_only_diffs:
        return False, all_diffs

    # 存在其他实质性差异
    return None, all_diffs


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
    entity_str = row_data['实体']
    model_output = row_data['模型输出']

    # 解析实体和模型输出
    entity = parse_entity_str(entity_str)
    model = parse_entity_str(model_output)

    # 从实体中获取工具名称: domain.entityId
    # 如果实体为空，尝试从模型输出获取
    tool_name = ''
    if entity:
        domain = entity['domain'].strip()
        entity_id = entity['entityId'].strip()
        if domain and entity_id:
            tool_name = f"{domain}.{entity_id}"
    elif model:
        domain = model['domain'].strip()
        entity_id = model['entityId'].strip()
        if domain and entity_id:
            tool_name = f"{domain}.{entity_id}"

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
        entity_str=entity_str,
        model_output=model_output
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

    # 由脚本自己计算is_var_same，不依赖模型输出
    is_same, diffs = compare_entity_and_model(entity, model)

    return {
        'dialog_id': dialog_id,
        'check_idx': check_idx,
        'is_add': is_add,
        'reason': reason,
        'is_var_same': is_same
    }

    # 由脚本自己计算is_var_same，不依赖模型输出
    is_same, diffs = compare_entity_and_model(entity, model)

    result = {
        'dialog_id': dialog_id,
        'is_var_same': is_same,
        'check_results': check_results
    }

    return result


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
                        'reason': f'异常: {e}',
                        'is_var_same': False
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

        # 添加 2*check_count + 1 列（模型判断、原因、is_var_same）
        for i in range(check_count):
            df[f'模型判断{i+1}'] = df['dialog_id'].map(lambda x: None)
            df[f'原因{i+1}'] = df['dialog_id'].map(lambda x: None)
        df['is_var_same'] = df['dialog_id'].map(lambda x: None)

        for dialog_id, check_results in grouped_results.items():
            idx_list = df[df['dialog_id'] == dialog_id].index.tolist()
            if idx_list:
                # 按 check_idx 排序
                check_results.sort(key=lambda x: x['check_idx'])
                for i, check_result in enumerate(check_results):
                    df.loc[idx_list[0], f'模型判断{i+1}'] = check_result['is_add']
                    df.loc[idx_list[0], f'原因{i+1}'] = check_result['reason']
                # is_var_same 只取第一次检查的结果
                df.loc[idx_list[0], 'is_var_same'] = check_results[0]['is_var_same']

        df.to_excel(output_path, sheet_name=sheet_name, index=False)
        logger.info(f"结果已保存: {output_path}")

    # 统计（基于第一次检查的结果）
    first_check_results = [r for r in results if r['check_idx'] == 0]
    add_count = sum(1 for r in first_check_results if r['is_add'] == '加')
    not_add_count = sum(1 for r in first_check_results if r['is_add'] == '不加')
    var_same_count = sum(1 for r in first_check_results if r.get('is_var_same') == True)

    logger.info(f"检查完成！")
    logger.info(f"  总任务数: {len(results)}")
    logger.info(f"  每条检查次数: {check_count}")
    logger.info(f"  加(第1次检查): {add_count} ({100*add_count/len(first_check_results):.1f}%)")
    logger.info(f"  不加(第1次检查): {not_add_count} ({100*not_add_count/len(first_check_results):.1f}%)")
    logger.info(f"  参数完全一致(is_var_same=True): {var_same_count}")

    return results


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
