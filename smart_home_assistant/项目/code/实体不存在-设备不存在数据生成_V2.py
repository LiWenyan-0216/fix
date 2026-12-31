#!/usr/bin/env python3
"""
实体不存在-设备不存在数据生成脚本 V2

基于系统支持的设备列表，生成"设备不在系统支持设备中"的Query测试数据。
例如：系统支持"海信冰箱"，但生成"打开小米冰箱"（小米冰箱不存在）

输入：devices_info.xlsx，包含系统支持的设备列表
输出：jsonl 文件，每行包含生成的不存在设备的Query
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
            os.path.join(os.path.dirname(__file__), f"device_not_exist_gen_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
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
你是一个智能家居设备查询测试数据生成助手。你的任务是基于系统支持的设备列表，生成 {num_queries} 条用于测试"设备不存在"场景的查询。

## 系统支持的设备列表
{device_list}

## 任务说明
生成用户查询，这些查询要求操作**不在系统支持列表中**的设备。查询必须：
1. 明确指向一个**不存在**的设备（设备名称、品牌、位置等组合后不在支持列表中）
2. 设备必须是合理的智能家居设备，但不能是系统支持的设备
3. 查询要自然、口语化，像真实用户的表达
4. 每条查询必须包含至少一项设备识别信息（位置、品牌、类型等）

## 设备不存在的示例
- 系统支持"海信冰箱"，但用户查询："打开小米冰箱"（小米冰箱不存在）
- 系统支持"K3全效空气净化器"，但用户查询："关闭卧室的戴森空气净化器"（戴森空气净化器不存在）
- 系统支持"扫地机"，但用户查询："让客厅的irobot扫地机器人开始清扫"（irobot扫地机器人不存在）

## 生成规则
1. 每条查询必须明确指向一个不存在的设备
2. 不存在的设备必须是合理的智能家居设备
3. 每条查询必须包含至少一项设备识别信息（位置、品牌、类型等）
4. 查询的功能必须是合理的智能家居功能
5. 查询要多样化，避免重复句式
6. 每条查询必须是单行字符串，禁止换行

## 输出格式
必须严格输出JSON数组：
```json
[
  {{
    "query": "用户查询文本",
    "non_existent_device": "不存在的设备名称",
    "explanation": "为什么该设备不存在的说明"
  }},
  ...
]
```

## 输出要求
1. 数组必须包含恰好 {num_queries} 个元素
2. 每个元素必须包含 query、non_existent_device、explanation 三个字段
3. query 必须是单行字符串
4. 只能输出JSON数组，不得输出任何额外内容

请生成 {num_queries} 条设备不存在的查询："""


PROMPT_TEMPLATE_V2 = """你是智能家居设备查询测试数据生成助手。请基于以下系统支持的设备列表，生成 {num_queries} 条“设备不存在”的用户 Query。

## 系统支持的设备列表
{device_list}

说明：设备列表中每一行是一条完整设备记录，格式为：
设备名称: xxx ; 位置: xxx ; 品牌: xxx

## 核心规则
用户 Query 中可以包含设备名称、位置、品牌中的任意一种或多种信息，不要求三者同时出现。
但必须保证：**Query 中出现的全部设备信息组合后，不能匹配设备列表中的任何一条设备记录。**

具体来说：
- 如果 Query 只写设备名称或类型，例如“打开冰箱”，只要系统中存在冰箱，就视为设备存在，禁止生成。
- 如果 Query 包含“设备 + 位置”，例如“打开书房冰箱”，只有系统中不存在位于书房的冰箱时，才可以生成。
- 如果 Query 包含“设备 + 品牌”，例如“打开小米冰箱”，只有系统中不存在小米品牌冰箱时，才可以生成。
- 如果 Query 包含“设备 + 位置 + 品牌”，三者组合必须不能匹配同一条设备记录。
- 判断时不能跨行拼接设备信息；只能看某一条完整记录是否能匹配 Query 中的全部信息。
- 设备名称需要按常见类型理解，例如“冰箱”可以匹配“海信冰箱”，“空气净化器”可以匹配“K3全效空气净化器”。

## 示例

如果设备列表中有：
设备名称: 海信冰箱 ; 位置: 厨房 ; 品牌: Hisense
设备名称: 扫地机 ; 位置: 客厅 ; 品牌: Dreametech™

禁止生成：
- 打开冰箱
- 打开厨房的冰箱
- 打开海信冰箱
- 启动客厅扫地机

可以生成：
- 打开小米冰箱
- 打开书房的冰箱
- 启动卧室扫地机
- 关闭客厅的戴森空气净化器

## 生成要求

1. 生成恰好 {num_queries} 条 Query。
2. 每条 Query 必须是自然、口语化的智能家居控制指令。
3. 每条 Query 至少包含设备名称或设备类型；可选包含位置、品牌。
4. 操作能力要符合设备类型，例如灯可开关和调亮，空调可调温，扫地机可开始清扫。
5. 避免重复设备和重复句式。
6. Query 必须为单行文本。
7. 不要生成“打开那个设备”这类信息不明确的 Query。

## 输出格式

只能输出 JSON 数组，不要输出其他内容：

[
  {{
    "query": "用户查询文本",
    "non_existent_device": "Query 指向的不存在设备",
    "explanation": "说明 Query 中的设备、位置、品牌等信息组合为何无法匹配设备列表"
  }}
]

请生成 {num_queries} 条设备不存在的 Query："""


PROMPT_TEMPLATE_V3 = """你是智能家居设备查询测试数据生成助手。请基于以下系统支持的设备列表，生成 {num_queries} 条“设备不存在”的用户 Query。

## 系统支持的设备列表
{device_list}

说明：设备列表中每一行是一条完整设备记录，格式为：
设备名称: xxx ; 位置: xxx ; 品牌: xxx

## 已生成的历史 Query
{history_queries}

生成的 Query 不得与历史 Query 重复，优先选择历史 Query 未涉及的设备组合。

## 核心规则
用户 Query 中可以包含设备名称、位置、品牌中的任意一种或多种信息，不要求三者同时出现。
但必须保证：**Query 中出现的全部设备信息组合后，不能匹配设备列表中的任何一条设备记录。**

具体来说：
- 如果 Query 只写设备名称或类型，例如“打开冰箱”，只要系统中存在冰箱，就视为设备存在，禁止生成。
- 如果 Query 包含“设备 + 位置”，例如“打开书房冰箱”，只有系统中不存在位于书房的冰箱时，才可以生成。
- 如果 Query 包含“设备 + 品牌”，例如“打开小米冰箱”，只有系统中不存在小米品牌冰箱时，才可以生成。
- 如果 Query 包含“设备 + 位置 + 品牌”，三者组合必须不能匹配同一条设备记录。
- 判断时不能跨行拼接设备信息；只能看某一条完整记录是否能匹配 Query 中的全部信息。
- 设备名称需要按常见类型理解，例如“冰箱”可以匹配“海信冰箱”，“空气净化器”可以匹配“K3全效空气净化器”。

## 示例
如果设备列表中有：
设备名称: 海信冰箱 ; 位置: 厨房 ; 品牌: Hisense
设备名称: 扫地机 ; 位置: 客厅 ; 品牌: Dreametech™

禁止生成：打开冰箱、打开厨房的冰箱、打开海信冰箱、启动客厅扫地机等
可以生成：打开小米冰箱、打开书房的冰箱、启动卧室扫地机、关闭客厅的戴森空气净化器等

## 生成要求

1. 生成恰好 {num_queries} 条 Query。
2. 每条 Query 必须是自然、口语化的智能家居控制指令。
3. 每条 Query 至少包含设备名称或设备类型；可选包含位置、品牌。
4. 操作能力要符合设备类型，例如灯可开关和调亮，空调可调温，扫地机可开始清扫。
5. 避免重复设备和重复句式。
6. Query 必须为单行文本。
7. 不要生成“打开那个设备”这类信息不明确的 Query。

## 输出格式

只能输出 JSON 数组，不要输出其他内容：

[
  {{
    "query": "用户查询文本",
    "non_existent_device": "Query 指向的不存在设备",
    "explanation": "说明 Query 中的设备、位置、品牌等信息组合为何无法匹配设备列表"
  }}
]

请生成 {num_queries} 条设备不存在的 Query："""

# 餐厅、阳台、玄关、走廊、衣帽间、储物间、洗衣房、地下室、车库、庭院、露台、儿童房、老人房、客房、主卧、次卧、独立洗手间
PROMPT_TEMPLATE_V4 = """你是智能家居设备查询测试数据生成助手。请基于以下系统支持的设备列表，生成 {num_queries} 条“设备不存在”的用户 Query。

## 系统支持的设备列表
{device_list}

说明：
- 设备列表中每一行是一条完整设备记录，格式为：
  设备名称: xxx ; 位置: xxx ; 品牌: xxx
- 设备名称中可能包含品牌、型号或系列名，例如“K3全效空气净化器”。
- 设备类型是从设备名称中识别出的通用类别，用于按语义匹配设备。例如：名称“海信冰箱”中，“海信”为品牌，“冰箱”为设备类型；名称“K3全效空气净化器”中，“K3全效”为型号/产品信息，“空气净化器”为设备类型。
- 位置代表设备在家中、房屋内所在的可能合理具体区域，例如厨房、卧室等。

## 已生成的历史 Query
{history_queries}

生成的 Query 不得与历史 Query 重复或高度相似，优先选择历史 Query 未涉及的设备类型或设备组合。

## 生成规则
生成 Query 必须包含设备类型，可选包含位置、品牌、型号、系列名或产品名等附加信息。

基础组合仅有以下五种：
1. 设备类型
2. 设备类型 + 品牌
3. 设备类型 + 位置
4. 设备类型 + 位置 + 品牌
5. 设备类型 + 位置 + 品牌 + 型号、系列名或产品名等附加信息

生成时遵循以下规则：
- 生成仅带有“设备类型”的 Query 时：该设备类型必须不在系统支持的设备列表中。例如列表中存在任意冰箱，“打开冰箱”就禁止生成。
- 生成仅带有“设备类型 + 品牌”的 Query 时：该设备类型与品牌的组合必须不在同一条设备记录中；设备类型、品牌本身可存在，也可不存在。
- 生成“设备类型 + 位置”的 Query 时：该设备类型与位置的组合必须不在同一条设备记录中；设备类型、位置本身可存在，也可不存在。
- 生成“设备类型 + 位置 + 品牌”的 Query 时：三者的组合必须不在同一条设备记录中；设备类型、位置、品牌本身可存在，也可不存在。
- **型号、系列名或产品名等附加信息不是可自由生成字段，不得擅自添加。**
- 只有当设备列表中存在某条设备记录，且该记录的设备名称本身包含型号、系列名或产品名等附加信息时，才允许生成包含附加信息的 Query。
- 生成包含附加信息的 Query 时，Query 中的设备类型、位置、品牌必须与该条记录完全一致；仅允许将该条记录中已有的附加信息替换为一个不一致的附加信息，以构造不存在设备。
- 若设备名称中不包含型号、系列名或产品名等附加信息，则该设备不得生成任何带型号、系列名或产品名的 Query。
- 不得基于设备类型、品牌或位置自行臆造型号、系列名、产品名或其他设备名称附加信息。
- 不允许跨设备记录组合信息。Query 中的设备类型、位置、品牌、型号等信息必须能在同一条记录中同时匹配，才属于已存在设备。
- 不要生成“打开那个设备”这类设备信息不明确的 Query。
- 不得生成实际存在的设备记录控制指令。
- 设备、品牌、位置等表述应尽量多样化，可使用同义词替换、不同语序及不同句式表达等，避免重复。
- 操作表达应多样化。避免反复使用“打开、关闭、启动”等开关类操作；应结合设备能力，穿插使用调节参数、模式转换、设置档位、执行任务等操作。

## 示例
假如设备列表中有：
设备名称: 海信冰箱 ; 位置: 厨房 ; 品牌: Hisense
设备名称: K3全效空气净化器 ; 位置: 客厅 ; 品牌: Xiaomi
设备名称: 扫地机 ; 位置: 客厅 ; 品牌: Dreametech™

禁止生成：打开冰箱、把厨房的冰箱调到 4 度、打开 Hisense 冰箱、启动客厅扫地机、让客厅的小米空气净化器切换到自动模式、将客厅的小米 K3全效空气净化器调至睡眠模式、打开厨房的海信 X1冰箱等。

可以生成：智能马桶开启、拉开客厅的窗帘、将卧室加湿器的湿度设为 55%、把书房投影仪切换到影院模式、让卫生间的智能马桶开启除臭功能、把厨房烤箱预热到 180 度、打开小米冰箱、启动卧室扫地机进行清扫、让客厅的戴森空气净化器进入睡眠模式、将客厅的小米 K4空气净化器的风速调到高档 等

说明：
- 智能马桶、窗帘、加湿器、投影仪和烤箱均不在设备列表中，因此相关 Query 可以生成。
- “小米冰箱”“卧室扫地机”“客厅的戴森空气净化器”均无法匹配任一完整设备记录，因此可以生成。
- “K4”可以生成，是因为“K3全效空气净化器”这条记录本身含有“K3”附加信息，且 Query 中“空气净化器 + 客厅 + Xiaomi”与该记录一致，仅附加信息不一致。
- “X1冰箱”禁止生成，是因为“海信冰箱”不含型号、系列名或产品名等附加信息。

## 输出要求
1. 输出恰好 {num_queries} 条 Query。
2. 每条 Query 必须是自然、口语化的智能家居控制指令。
3. 避免重复设备组合和句式。
4. Query 必须为单行文本。
5. 生成的 Query 尽量均衡覆盖生成规则中的五种类型；第五种类型仅在设备列表存在名称附加信息时使用。
6. 输出前逐条校验：凡是包含型号、系列名或产品名等附加信息的 Query，必须能对应设备列表中同一条名称含附加信息的设备记录；否则不得输出。

## 输出格式

只能输出 JSON 数组，不要输出其他内容：

[
  {{
    "query": "用户查询文本",
    "non_existent_device": "Query 指向的不存在设备",
    "explanation": "说明 Query 中的设备、位置、品牌、型号等信息为何无法匹配任一完整设备记录"
  }}
]

请生成 {num_queries} 条设备不存在的 Query："""




PROMPT_TEMPLATE = """你是智能家居设备查询测试数据生成助手。请基于以下系统支持的设备列表，生成 {num_queries} 条“设备不存在”的用户 Query。

## 系统支持的设备列表
{device_list}

说明：
- 设备列表中每一行是一条完整设备记录，格式为：
  设备名称: xxx ; 位置: xxx ; 品牌: xxx
- 设备名称中可能包含品牌、型号或系列名，例如“K3全效空气净化器”。
- 设备类型是从设备名称中识别出的通用类别，用于按语义匹配设备。例如：名称“海信冰箱”中，“海信”为品牌，“冰箱”为设备类型；名称“K3全效空气净化器”中，“K3全效”为型号/产品信息，“空气净化器”为设备类型。
- 位置代表设备在家中、房屋内所在的可能合理具体区域，例如厨房、卧室等。

## 已生成的历史 Query
{history_queries}

生成的 Query 不得与历史 Query 重复或高度相似，优先选择历史 Query 未涉及的设备类型或设备组合。

## 生成规则
生成 Query 必须包含设备类型，可选包含位置、品牌、型号、系列名或产品名等附加信息。

基础组合仅有以下五种：
1. 设备类型
2. 设备类型 + 品牌
3. 设备类型 + 位置
4. 设备类型 + 位置 + 品牌
5. 设备类型 + 位置 + 品牌 + 型号、系列名或产品名等附加信息

生成时遵循以下规则：
- 生成仅带有“设备类型”的 Query 时：该设备类型必须不在系统支持的设备列表中。例如列表中存在任意冰箱，“打开冰箱”就禁止生成。
- 生成仅带有“设备类型 + 品牌”的 Query 时：该设备类型与品牌的组合必须不在同一条设备记录中；设备类型、品牌本身可存在，也可不存在。
- 生成“设备类型 + 位置”的 Query 时：该设备类型与位置的组合必须不在同一条设备记录中；设备类型、位置本身可存在，也可不存在。
- 生成“设备类型 + 位置 + 品牌”的 Query 时：三者的组合必须不在同一条设备记录中；设备类型、位置、品牌本身可存在，也可不存在。
- **生成时优先选择第 1 至第 4 类组合，优先使用设备列表全部记录中从未出现过的设备类型、位置和品牌的合理单独要素而非字段组合；仅在需要生成第 5 类配额时，才生成包含型号、系列名或产品名等附加信息的 Query。**
- **型号、系列名或产品名等附加信息不是可自由生成字段，不得擅自添加。**
- 只有当设备列表中存在某条设备记录，且该记录的设备名称本身包含型号、系列名或产品名等附加信息时，才允许生成包含附加信息的 Query。
- 生成包含附加信息的 Query 时，Query 中的设备类型、位置、品牌必须与该条记录完全一致；仅允许将该条记录中已有的附加信息替换为一个不一致的附加信息，以构造不存在设备。
- 若设备名称中不包含型号、系列名或产品名等附加信息，则该设备不得生成任何带型号、系列名或产品名的 Query。
- 不得基于设备类型、品牌或位置自行臆造型号、系列名、产品名或其他设备名称附加信息。
- 不允许跨设备记录组合信息。Query 中的设备类型、位置、品牌、型号等信息必须能在同一条记录中同时匹配，才属于已存在设备。
- 不要生成“打开那个设备”这类设备信息不明确的 Query。
- 不得生成实际存在的设备记录控制指令。
- 设备、品牌、位置等表述应尽量多样化，可使用同义词替换、不同语序及不同句式表达等，避免重复。
- 操作表达应多样化。避免反复使用“打开、关闭、启动”等开关类操作；应结合设备能力，穿插使用调节参数、模式转换、设置档位、执行任务等操作。

## 示例
假如设备列表中有：
设备名称: 海信冰箱 ; 位置: 厨房 ; 品牌: Hisense
设备名称: K3全效空气净化器 ; 位置: 客厅 ; 品牌: Xiaomi
设备名称: 扫地机 ; 位置: 客厅 ; 品牌: Dreametech™

禁止生成：打开冰箱、把厨房的冰箱调到 4 度、打开 Hisense 冰箱、启动客厅扫地机、让客厅的小米空气净化器切换到自动模式、将客厅的小米 K3全效空气净化器调至睡眠模式、打开厨房的海信 X1冰箱等。

可以生成：智能马桶开启、拉开客厅的窗帘、将卧室加湿器的湿度设为 55%、把书房投影仪切换到影院模式、让卫生间的智能马桶开启除臭功能、把厨房烤箱预热到 180 度、打开小米冰箱、启动卧室扫地机进行清扫、让客厅的戴森空气净化器进入睡眠模式、将客厅的小米 K4空气净化器的风速调到高档 等

说明：
- 智能马桶、窗帘、加湿器、投影仪和烤箱均不在设备列表中，因此相关 Query 可以生成。
- “小米冰箱”“卧室扫地机”“客厅的戴森空气净化器”均无法匹配任一完整设备记录，因此可以生成。
- “K4”可以生成，是因为“K3全效空气净化器”这条记录本身含有“K3”附加信息，且 Query 中“空气净化器 + 客厅 + Xiaomi”与该记录一致，仅附加信息不一致。
- “X1冰箱”禁止生成，是因为“海信冰箱”不含型号、系列名或产品名等附加信息。

## 输出要求
1. 输出恰好 {num_queries} 条 Query。
2. 每条 Query 必须是自然、口语化的智能家居控制指令。
3. 避免重复设备组合和句式。
4. Query 必须为单行文本。
5. 生成的 Query 应优先覆盖第 1 至第 4 种类型，且第 1 至第 4 种类型之间尽量均衡。第五种类型仅在设备列表存在名称附加信息时使用，且数量不得超过历史 Query 数量的 10%。
6. 输出前逐条校验：凡是包含型号、系列名或产品名等附加信息的 Query，必须能对应设备列表中同一条名称含附加信息的设备记录；否则不得输出。

## 输出格式

只能输出 JSON 数组，不要输出其他内容：

[
  {{
    "query": "用户查询文本",
    "non_existent_device": "Query 指向的不存在设备",
    "explanation": "说明 Query 中的设备、位置、品牌、型号等信息为何无法匹配任一完整设备记录"
  }}
]

请生成 {num_queries} 条设备不存在的 Query："""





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


def generate_device_not_exist_queries(
    device_list: str,
    num_queries_per_call: int = 5,
    total_queries: int = None,
    max_retries: int = 3,
    model_name: str = None,
    output_file=None,
    file_lock=None,
    history: dict = None,
    history_lock: threading.Lock = None,
    windows: int = 20,
) -> list:
    """
    生成设备不存在的查询，支持多轮调用凑够总数，边生成边写入

    Args:
        device_list: 系统支持的设备清单（格式化后的字符串）
        num_queries_per_call: 每次 LLM 调用生成的查询数量
        total_queries: 总共需要生成的查询数量，None 表示只调用一次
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

    # 如果没指定 total_queries，只调用一次
    if total_queries is None:
        total_queries = num_queries_per_call

    all_records = []
    round_num = 0

    while len(all_records) < total_queries:
        round_num += 1
        # 本轮需要生成的数量（最后一轮可能不需要那么多）
        remaining = total_queries - len(all_records)
        batch_size = min(num_queries_per_call, remaining)

        # 读取历史 Query
        if history is not None and history_lock is not None:
            with history_lock:
                history_queries = list(history.get("all", [])[:windows])
        else:
            history_queries = []

        prompt = PROMPT_TEMPLATE.format(
            device_list=device_list,
            num_queries=batch_size,
            history_queries=json.dumps(history_queries, ensure_ascii=False) if history_queries else "[]",
        )

        success = False
        for attempt in range(1, max_retries + 1):
            try:
                content, _, time_cost, status_code = call_ai_api(prompt, model_name, MODEL_CONFIG[model_name])
                logger.info(f"第 {round_num} 轮第 {attempt} 次尝试，耗时 {time_cost:.2f}s")

                # 解析 JSON
                content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())

                if not content:
                    logger.error(f"第 {round_num} 轮第 {attempt} 次 API 返回空内容")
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
                    if "query" in item and "non_existent_device" in item and "explanation" in item:
                        result = {
                            "query": item["query"],
                            "non_existent_device": item["non_existent_device"],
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

                # 更新历史 Query
                if history is not None and history_lock is not None and batch_records:
                    with history_lock:
                        if "all" not in history:
                            history["all"] = []
                        # 提取新生成的 query
                        new_queries = [record["query"] for record in batch_records]
                        history["all"].extend(new_queries)
                        # 截断到窗口大小（保留最新的）
                        if len(history["all"]) > windows:
                            history["all"] = history["all"][-windows:]

                success = True
                break

            except Exception as e:
                logger.warning(f"第 {round_num} 轮第 {attempt} 次调用异常: {e}")
                if attempt >= max_retries:
                    logger.error(f"第 {round_num} 轮重试 {max_retries} 次后仍失败")

        # 如果本轮失败，跳出循环避免死循环
        if not success:
            logger.error(f"第 {round_num} 轮失败，停止生成")
            break

    return all_records


def generate_all_device_not_exist_queries(
    input_excel: str,
    output_jsonl: str,
    total_queries: int = 50,
    num_queries_per_call: int = 5,
    max_workers: int = 10,
    model_name: str = None,
    windows: int = 20,
):
    """
    批量生成设备不存在的查询

    Args:
        input_excel: 输入 Excel 文件路径（系统支持的设备列表）
        output_jsonl: 输出 JSONL 文件路径
        total_queries: 总共生成的查询数量
        num_queries_per_call: 每次 LLM 调用生成的查询数量
        max_workers: 最大线程数
        model_name: 使用的模型名称，None 表示使用 DEFAULT_MODEL
        windows: 历史 Query 窗口大小，保留最近的 N 条 Query
    """
    # 读取设备清单
    logger.info(f"读取设备清单: {input_excel}")
    device_list = load_device_list(input_excel)
    logger.info(f"设备清单加载完成，共 {len(device_list.split(chr(10)))} 个设备")
    logger.info(f"总共生成 {total_queries} 条查询，每次调用生成 {num_queries_per_call} 条")
    logger.info(f"预计调用 {total_queries // num_queries_per_call} 次")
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

    # 动态分配每个任务的数量，确保总数精确等于 total_queries
    task_sizes = []
    remaining = total_queries
    while remaining > 0:
        task_size = min(num_queries_per_call, remaining)
        task_sizes.append(task_size)
        remaining -= task_size

    num_tasks = len(task_sizes)

    with open(output_jsonl, "w", encoding="utf-8") as f_out:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交多个任务，每个任务生成 task_size 条
            futures = [
                executor.submit(
                    generate_device_not_exist_queries,
                    device_list,
                    task_size,  # 每次调用生成 task_size 条
                    task_size,  # 每个任务总共生成 task_size 条
                    3,  # max_retries
                    model_name,
                    f_out,  # 传递文件对象
                    file_lock,  # 传递文件锁
                    history,  # 传递历史 Query 字典
                    history_lock,  # 传递历史 Query 线程锁
                    windows,  # 传递窗口大小
                )
                for task_size in task_sizes
            ]

            for i, future in enumerate(as_completed(futures), 1):
                try:
                    results = future.result()
                    if results:
                        # 数据已经在 generate_device_not_exist_queries 中实时写入
                        total_success += len(results)
                        logger.info(f"[{i}/{num_tasks}] 任务完成，生成 {len(results)} 条查询")
                    else:
                        total_failed += 1
                        logger.warning(f"[{i}/{num_tasks}] 任务失败")
                except Exception as e:
                    total_failed += 1
                    logger.error(f"[{i}/{num_tasks}] 任务异常: {e}")

    # 统计
    logger.info(f"生成完成！")
    logger.info(f"  成功生成查询数: {total_success}")
    logger.info(f"  失败次数: {total_failed}")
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
    input_file = r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260821_设备生成/devices_info.xlsx"
    output_file = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260823_设备生成/实体不存在-设备不存在-生成数据/device_not_exist_data_{model_name}_7.jsonl"

    # 执行生成
    generate_all_device_not_exist_queries(
        input_excel=input_file,
        output_jsonl=output_file,
        total_queries=1000,
        num_queries_per_call=5,
        max_workers=20,
        model_name=model_name,
        windows=20,
    )
