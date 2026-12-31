#!/usr/bin/env python3
"""
模糊语义-数据生成-固定方向脚本

基于实体功能总结 Excel 中的主实体，按 3 个方向分组生成模糊语义 Query：
1. 设备类型相同方向（如"灯"：客厅灯、卧室灯）
2. 位置相同方向（groupby areaName）
3. 品牌相同方向（groupby manufactureName）

输入：实体功能总结 Excel（含"主实体"标记，含"对应实体id"和"功能"列）

输出：jsonl，每行包含 query + labels + reason + direction + group_key
"""

import json
import logging
import os
import random
import re
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import pandas as pd

# 添加 Z_DATA_GEN 到路径
sys.path.insert(0, "/opt/nas/s/cloud-llm/lwy/Z_DATA_GEN")
from third_AI import call_ai_api

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            os.path.join(os.path.dirname(__file__), f"ambiguous_fixed_gen_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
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


# ==================== 输入输出 ====================

EXCEL_PATH = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260824/按照设备聚类工具定义/实体功能总结_20260824_233348_修改过.xlsx"
OUTPUT_DIR = "/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260824/模糊语义类数据"

# 每条训练数据中 need_retrieval_tools 的候选实体数量
RETRIEVAL_TOOLS_SIZE = 20


# 设备类型映射（从 deviceName 提取核心类型）
DEVICE_TYPE_MAP = {
    '客厅灯': '灯', '卧室灯': '灯',
    '扫地机': '扫地机', 'K3全效空气净化器': '空气净化器',
    '养生壶': '养生壶', '洗干一体机': '洗干一体机',
    '洗碗机': '洗碗机', '空调': '空调',
    '海信冰箱': '冰箱', '米家智能香氛机': '香氛机',
    '小米智能插座': '插座', 'Xiaomi中枢网关': '网关',
    '米家智能小饭煲2': '小饭煲', '风扇': '风扇',
}

# 方向说明
DIRECTION_DESC = {
    '设备类型': '候选设备具有相同的设备类型或类别。用户仅提及该类型时，可能无法确定具体目标设备。',
    '位置': '候选设备位于相同的位置。用户仅提及该位置时，可能无法确定具体目标设备。',
    '品牌': '候选设备具有相同的品牌。用户仅提及该品牌时，可能无法确定具体目标设备。',
}

# 每个方向的 Query 约束（避免 Query 中包含可区分设备的信息）
QUERY_CONSTRAINTS = {
    '设备类型': """Query 必须包含这组设备共同的类型或类别描述。
不得包含候选设备之间不同的位置、品牌、完整名称、型号或其他可唯一定位的信息。
Query 只需覆盖 labels 中至少两个具有共同操作能力的设备，不要求覆盖候选组内全部设备。""",

    '位置': """Query 必须包含这组设备共同的位置描述。
不得包含候选设备之间不同的设备类型、品牌、完整名称、型号或其他可唯一定位的信息。
Query 只需覆盖 labels 中至少两个具有共同操作能力的设备，不要求覆盖该位置下的全部设备。""",

    '品牌': """Query 必须包含这组设备共同的品牌描述。
不得包含候选设备之间不同的位置、设备类型、完整名称、型号或其他可唯一定位的信息。
Query 只需覆盖 labels 中至少两个具有共同操作能力的设备，不要求覆盖该品牌下的全部设备。""",
}




# ==================== 提示词模板 ====================

PROMPT_TEMPLATE = """你是一个智能家居模糊语义 Query 生成助手。

任务：
给定一组在同一维度上具有共同属性的候选设备，生成一条真实用户可能说出的模糊控制指令。

候选列表按物理设备展示，每台设备下可能有一个或多个主实体。
每个主实体都有独立的 entityId 和功能描述；同一设备下的多个主实体功能可能不同，不能互相替代。

你需要根据每个主实体自身的功能描述，从至少两个不同设备中找出支持同一种可执行操作的主实体，再围绕该共同操作生成模糊 Query。

模糊维度：
{direction}

共同属性：
{group_key}

维度说明：
{desc}

候选设备：
{devices_desc}

当前维度约束：
{constraints}

已生成的历史 Query（允许为空；避免生成完全重复的表达）：
{history_queries}

生成要求：
1. 每个 entityId 对应一个独立主实体，必须根据该主实体自身的功能描述，判断其是否能够响应 Query。
2. 同一设备下的多个主实体功能不同、不可互相替代。
3. 必须从至少两个不同设备中，找出支持同一种可执行操作的主实体。
4. labels 必须且只能包含实际能够独立响应该 Query 的主实体 entityId。
5. labels 去重后至少包含 2 个 entityId，且必须来自至少 2 个不同 deviceName。
6. 不得仅使用同一设备下的多个 entityId 构成 labels。
7. 不得将不支持该操作的主实体加入 labels。
8. Query 必须使用当前模糊维度要求的共同属性，且不得加入能够唯一定位某一设备的信息。
9. 不得编造设备未提供的功能、状态、位置、品牌、名称、型号或其他属性。
10. Query 应自然、简洁、口语化，像真实用户的智能家居控制表达。
11. Query 不得包含 entityId、设备序号、候选设备列表、解释性文本或歧义说明。
12. 同一组多次生成时，优先选择不同的共同操作或不同的自然表达，避免与历史 Query 完全重复。
13. 如果找不到至少两个设备共同支持的自然、明确且可执行的操作，不得编造。此时按“无有效结果”的格式输出。
14. 必须参考已生成的历史 Query 保证多样性：优先选择历史中未出现的共同操作或不同的表达方式；可通过同义词替换（如“设备”“家居”“家电”“电器”“智能设备/家居/家电/电器” 等等）、调整语序或使用不同句式来丰富表达，避免与历史 Query 重复或语义高度相似。

输出格式：
只输出一个 JSON 对象，不要使用 Markdown 代码块，不要输出任何额外内容。

正常结果：
{{
  "query": "用户的模糊控制指令",
  "labels": ["可响应该指令的entityId1", "可响应该指令的entityId2"],
  "reason": "该指令仅包含共同属性和共同操作，无法唯一确定具体设备"
}}

无有效结果：
{{
  "query": "",
  "labels": [],
  "reason": "候选设备中不存在至少两个设备共同支持的自然且明确的可执行操作"
}}

请生成模糊 Query："""





# ==================== 数据加载 ====================

def safe_str(value):
    """安全转字符串，处理 NaN/None"""
    if pd.isna(value):
        return ""
    return str(value).strip()


def load_main_entities(excel_path):
    """
    从 Excel 读取主实体（功能总结含"主实体"标记）

    Returns:
        main_entities: [{deviceName, areaName, manufactureName, entityId, 功能}]
    """
    df = pd.read_excel(excel_path)
    main_df = df[df['功能'].astype(str).str.contains('主实体')]

    main_entities = []
    for _, row in main_df.iterrows():
        entity_id = safe_str(row['对应实体id'])
        device_name = safe_str(row['deviceName'])

        if not entity_id or not device_name:
            logger.warning(f"跳过无效实体：deviceName={device_name!r}, entityId={entity_id!r}")
            continue

        main_entities.append({
            'deviceName': device_name,
            'areaName': safe_str(row['areaName']),
            'manufactureName': safe_str(row['manufactureName']),
            'entityId': entity_id,
            '功能': safe_str(row['功能']),
        })

    return main_entities


def load_all_entity_ids(excel_path):
    """
    读取 Excel 中的全量有效实体 ID。

    包含：
    - 主实体 ID；
    - 非主实体 ID。

    仅用于构造 need_retrieval_tools 的负例候选池，
    不参与分组、Query 生成和 labels 校验。
    """
    df = pd.read_excel(excel_path)

    all_entity_ids = set()

    for _, row in df.iterrows():
        entity_id = safe_str(row["对应实体id"])

        if entity_id:
            all_entity_ids.add(entity_id)

    return list(all_entity_ids)


def group_by_direction(main_entities):
    """
    按 3 个方向分组
    Returns:
        groups: [{direction, group_key, entities}]
    """
    groups = []
    # 方向1：设备类型相同（至少 2 个不同设备）
    type_groups = defaultdict(list)
    for e in main_entities:
        device_type = DEVICE_TYPE_MAP.get(e['deviceName'], e['deviceName'])
        type_groups[device_type].append(e)
    for device_type, entities in type_groups.items():
        if len(set(e['deviceName'] for e in entities)) >= 2:
            groups.append({
                'direction': '设备类型',
                'group_key': device_type,
                'entities': entities,
            })
    # 方向2：位置相同（至少 2 个不同设备）
    area_groups = defaultdict(list)
    for e in main_entities:
        area_groups[e['areaName']].append(e)
    for area, entities in area_groups.items():
        if not area:
            continue
        if len(set(e['deviceName'] for e in entities)) >= 2:
            groups.append({
                'direction': '位置',
                'group_key': area,
                'entities': entities,
            })
    # 方向3：品牌相同（至少 2 个不同设备）
    mfr_groups = defaultdict(list)
    for e in main_entities:
        mfr_groups[e['manufactureName']].append(e)
    for mfr, entities in mfr_groups.items():
        if not mfr:
            continue
        if len(set(e['deviceName'] for e in entities)) >= 2:
            groups.append({
                'direction': '品牌',
                'group_key': mfr,
                'entities': entities,
            })
    return groups


def format_devices_desc(entities):
    """格式化一组设备描述，给 LLM（同一设备可能有多个主实体）"""
    # 按 deviceName 分组，同一设备的多个主实体归到一起
    device_entities = defaultdict(list)
    for e in entities:
        device_entities[e['deviceName']].append(e)

    parts = []
    device_idx = 0
    for device_name, device_list in device_entities.items():
        device_idx += 1
        first = device_list[0]
        parts.append(f"设备{device_idx}：{device_name}（{first['areaName']}，{first['manufactureName']}）")
        for entity_idx, e in enumerate(device_list, 1):
            parts.append(f"  主实体{entity_idx} entityId: {e['entityId']}")
            parts.append(f"    功能：{e['功能']}")
    return "\n".join(parts)


def build_need_retrieval_tools(
    labels,
    group_entities,
    all_entity_ids,
    target_size=20,
):
    """
    构造训练数据中的检索候选实体列表。

    规则：
    1. 必须保留全部 labels；
    2. 干扰实体仅从当前 group 之外的所有实体中抽取；
    3. 当前 group 内未命中的实体不作为干扰项；
    4. 所有 entityId 不重复；
    5. 总数固定为 target_size；
    6. 最终随机打乱顺序。
    """
    # 保持 labels 原顺序并去重
    labels = list(dict.fromkeys(labels))

    if len(labels) > target_size:
        logger.warning(
            f"labels 数量超过候选池目标大小："
            f"labels={len(labels)}, target_size={target_size}"
        )
        return None

    # 当前 group 内的全部主实体 ID。
    # 其中既包括 labels，也包括 group 内未命中的主实体。
    group_main_entity_ids = {
        entity["entityId"]
        for entity in group_entities
    }

    # 负例候选池 = 全量实体 ID - 当前 group 内全部主实体 ID
    negative_candidate_ids = list(
        set(all_entity_ids) - group_main_entity_ids
    )

    negative_count = target_size - len(labels)

    if len(negative_candidate_ids) < negative_count:
        logger.warning(
            f"负例候选不足，无法构造固定长度候选池："
            f"target_size={target_size}, "
            f"labels={len(labels)}, "
            f"group_main_entity_count={len(group_main_entity_ids)}, "
            f"negative_candidate_count={len(negative_candidate_ids)}, "
            f"negative_count={negative_count}"
        )
        return None

    # 从允许的全量实体中无放回抽取负例
    negative_ids = random.sample(
        negative_candidate_ids,
        negative_count,
    )

    # labels 必定保留，再随机打乱候选顺序
    need_retrieval_tools = labels + negative_ids
    random.shuffle(need_retrieval_tools)

    return need_retrieval_tools


# ==================== 生成 ====================

def generate_ambiguous_query(
    direction,
    desc,
    devices_desc,
    entities,
    group_key,
    all_entity_ids,
    retrieval_tools_size=20,
    history=None,
    history_lock=None,
    windows=20,
    max_retries=10,
    model_name=None,
):
    """生成一个模糊 Query，能匹配到一组里的多个设备"""
    if model_name is None:
        model_name = DEFAULT_MODEL

    # 读取历史 Query（按组隔离，key = (direction, group_key)）
    if history is not None and history_lock is not None:
        with history_lock:
            history_queries = list(history.get((direction, group_key), [])[-windows:])
    else:
        history_queries = []

    prompt = PROMPT_TEMPLATE.format(
        direction=direction,
        group_key=group_key,
        desc=desc,
        constraints=QUERY_CONSTRAINTS[direction],
        devices_desc=devices_desc,
        history_queries=json.dumps(history_queries, ensure_ascii=False) if history_queries else "[]",
    )

    # 这组里所有设备的 entityId 集合（用于校验）
    valid_entity_ids = set(e['entityId'] for e in entities)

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

            query = str(data.get("query", "")).strip()
            reason = str(data.get("reason", "")).strip()
            labels = data.get("labels", [])

            # 模型确认不存在可覆盖至少两个设备的共同操作：正常跳过
            if not query and labels == []:
                return {
                    "query": "",
                    "reason": reason or "候选设备不存在有效共同操作",
                    "labels": [],
                    "direction": direction,
                    "group_key": group_key,
                    "skip": True,
                    "model_name": model_name,
                    "times": time_cost,
                    "status": status_code,
                    "created_at": datetime.now().isoformat(),
                }

            # 非法空 query：继续重试
            if not query:
                logger.warning(f"query 为空，重试")
                if attempt < max_retries:
                    continue
                return None

            # 校验 labels 是列表
            if not isinstance(labels, list):
                logger.warning(f"labels 不是列表，重试")
                if attempt < max_retries:
                    continue
                return None

            # 保持原顺序去重
            raw_labels = list(labels)
            labels = list(dict.fromkeys(labels))

            # 校验 labels 去重后至少 2 个
            if len(labels) < 2:
                logger.warning(
                    f"labels 去重后不足 2 个，重试："
                    f"query={query!r}, raw_labels={raw_labels!r}, labels={labels!r}"
                )
                if attempt < max_retries:
                    continue
                return None

            # 校验每个 label 是字符串且在这组里
            if not all(isinstance(label, str) and label in valid_entity_ids for label in labels):
                logger.warning(
                    f"labels 校验失败（entityId 不对应组内设备），重试："
                    f"query={query!r}, labels={labels!r}, "
                    f"valid_entity_ids={sorted(valid_entity_ids)}"
                )
                if attempt < max_retries:
                    continue
                return None

            # 校验 labels 至少覆盖两台不同设备。
            # 同一设备下的多个主实体，不能单独构成“多设备模糊语义”。
            entity_to_device = {
                e["entityId"]: e["deviceName"]
                for e in entities
            }

            label_devices = {
                entity_to_device[label]
                for label in labels
            }

            if len(label_devices) < 2:
                logger.warning(
                    f"labels 仅来自同一设备，不构成有效多设备模糊语义，重试："
                    f"query={query!r}, labels={labels}, "
                    f"devices={sorted(label_devices)}"
                )
                if attempt < max_retries:
                    continue
                return None

            # 构造检索训练候选池：
            # labels + 当前 group 外随机抽取的负例。
            need_retrieval_tools = build_need_retrieval_tools(
                labels=labels,
                group_entities=entities,
                all_entity_ids=all_entity_ids,
                target_size=retrieval_tools_size,
            )

            if need_retrieval_tools is None:
                logger.warning(
                    f"无法构造 need_retrieval_tools，重试："
                    f"query={query!r}, labels={labels}"
                )
                if attempt < max_retries:
                    continue
                return None

            # 更新历史 Query（按组隔离）
            if history is not None and history_lock is not None:
                with history_lock:
                    if (direction, group_key) not in history:
                        history[(direction, group_key)] = []
                    history[(direction, group_key)].append(query)
                    if len(history[(direction, group_key)]) > windows:
                        history[(direction, group_key)] = history[(direction, group_key)][-windows:]

            return {
                "query": query,
                "reason": reason,
                "labels": labels,
                "need_retrieval_tools": need_retrieval_tools,
                "direction": direction,
                "group_key": group_key,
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


def generate_group_queries(
    group,
    all_entity_ids,
    retrieval_tools_size,
    queries_per_group,
    windows,
    model_name,
):
    """
    对同一分组串行生成多条 Query，
    保证后一条能看到前面已生成的历史 Query。
    """
    direction = group["direction"]
    group_key = group["group_key"]
    desc = DIRECTION_DESC.get(direction, direction)
    devices_desc = format_devices_desc(group["entities"])

    history = {}
    history_lock = threading.Lock()
    results = []

    for _ in range(queries_per_group):
        result = generate_ambiguous_query(
            direction=direction,
            desc=desc,
            devices_desc=devices_desc,
            entities=group["entities"],
            group_key=group_key,
            all_entity_ids=all_entity_ids,
            retrieval_tools_size=retrieval_tools_size,
            history=history,
            history_lock=history_lock,
            windows=windows,
            max_retries=3,
            model_name=model_name,
        )
        results.append(result)

    return group, results


def generate_all(
    excel_path,
    output_jsonl,
    queries_per_group=5,
    max_workers=10,
    windows=20,
    model_name=None,
):
    """批量生成模糊语义 Query"""
    # 读取主实体
    logger.info(f"读取主实体: {excel_path}")
    main_entities = load_main_entities(excel_path)
    logger.info(f"共 {len(main_entities)} 个主实体")

    # 全量实体 ID（主实体 + 非主实体）。
    # 仅用于构造 need_retrieval_tools 的负例候选池。
    # 分组、Query 生成、labels 依旧只使用 main_entities。
    all_entity_ids = load_all_entity_ids(excel_path)

    logger.info(
        f"共 {len(all_entity_ids)} 个全量唯一实体 ID（主实体 + 非主实体）"
    )

    # 3 个方向分组
    groups = group_by_direction(main_entities)
    logger.info(f"共 {len(groups)} 组")
    logger.info(f"历史 Query 窗口大小: {windows}")

    # 打印分组结果
    print(f"\n{'='*70}")
    print(f"分组结果（共 {len(groups)} 组）")
    print(f"{'='*70}")
    for i, g in enumerate(groups, 1):
        print(f"\n第{i}组 | 方向={g['direction']} | group_key={g['group_key']}")
        for e in g['entities']:
            print(f"  - {e['deviceName']}（{e['areaName']}，{e['manufactureName']}）")
            print(f"    entityId: {e['entityId']}")
    print(f"{'='*70}\n")

    for g in groups:
        entity_names = [e['deviceName'] for e in g['entities']]
        logger.info(f"  [{g['direction']}] {g['group_key']}: {entity_names}")

    os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)

    total_success = 0
    total_failed = 0
    total_skipped = 0

    with open(output_jsonl, "w", encoding="utf-8") as f_out:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 组间并发，组内串行（每组一个任务，内部串行生成 queries_per_group 条）
            futures = {
                executor.submit(
                    generate_group_queries,
                    g,
                    all_entity_ids,
                    RETRIEVAL_TOOLS_SIZE,
                    queries_per_group,
                    windows,
                    model_name,
                ): g
                for g in groups
            }

            for future in as_completed(futures):
                g = futures[future]
                try:
                    _, results = future.result()
                    for result in results:
                        if result is None:
                            total_failed += 1
                            print(f"[失败] [{g['direction']}] {g['group_key']}")
                            continue
                        if result.get("skip"):
                            total_skipped += 1
                            logger.info(f"[跳过] [{g['direction']}] {g['group_key']}: {result['reason']}")
                            continue
                        f_out.write(json.dumps(result, ensure_ascii=False) + "\n")
                        f_out.flush()
                        total_success += 1
                except Exception as e:
                    total_failed += queries_per_group
                    print(f"[异常] [{g['direction']}] {g['group_key']}: {e}")

    logger.info(f"\n生成完成！")
    logger.info(f"  成功: {total_success}")
    logger.info(f"  失败: {total_failed}")
    logger.info(f"  跳过（无共同操作）: {total_skipped}")
    logger.info(f"  输出文件: {output_jsonl}")


if __name__ == "__main__":
    model_name = "doubao-seed-2.0-pro"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_jsonl = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260824/模糊语义类数据/模糊语义数据_固定方向_{timestamp}_{model_name}.jsonl"

    generate_all(
        excel_path=EXCEL_PATH,
        output_jsonl=output_jsonl,
        queries_per_group=30,
        max_workers=10,
        model_name=model_name,
    )
