import json
import logging
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from util import *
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
            os.path.join(os.path.dirname(__file__), f"query_gen_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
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

PROMPT_TEMPLATE = """你是一个"智能家居工具定义 → 用户Query"生成器。
任务目标：基于工具定义，生成真实用户可能提出的自然语言Query。

## 工具名称
{tool_name}
## 工具描述
{tool_description}
## 工具参数
{tool_parameters}

## 核心规则
1.工具描述是唯一能力边界，只能生成工具明确支持的能力；未提及、未支持的能力禁止生成。
2.如果工具仅提供功能执行能力，禁止生成功能解释、原理咨询或功能相关疑问类Query。
3.Query必须像真实用户表达需求，不得描述调用工具的行为，不得泄露工具定义信息。
4.一条Query只表达一个明确目标，不得混合多个独立任务或场景。
5.Query需自然、清晰、口语化，符合真实用户表达习惯。
6.每条Query必须包含一级参数的语义，可以合理组合多个二级参数。
7.内容必须符合现实逻辑与安全要求，不得包含违规、敏感或明显不合理内容。

## 生成策略
1.分析工具支持的完整能力，以及可能涉及的操作对象、筛选条件、用户意图、使用场景和操作目标。
2.同一批Query尽量覆盖所有能力，避免集中于同一点。
3.允许使用但不要机械复用工具描述中的关键词、高频词、核心动作词等，在不改变用户真实需求的前提下，可适当使用自然、真实、符合用户习惯的不同说法进行分散。
4.对于工具描述中默认场景、上下文或操作对象，应优先省略，因为真实用户通常不会刻意补充这些默认信息。
5.使用自然、多样化的方式生成Query，避免固定模板、重复句式或仅替换少量词语。避免生成明显像功能说明、产品文档或工具定义的表达。应主动变化句式结构、语序、语气、表达习惯和使用场景。
6.同一批Query中避免连续出现结构相似、句首相同、主语相同或表达方式接近的内容。

## 参数处理
1.参数结构说明：
  - 一级参数：properties 的 key（如 "turn_on_service" 等）
  - 每个一级参数下包含 service（服务名称）和 service_data（服务数据）
  - 二级参数：service_data.properties 中的参数（如 percentage、preset_mode 等）
  - 一个Query可以合理组合多个二级参数
2.每条Query要包含具体的参数值。service 从 service.enum[0] 取值，二级参数从 service_data.properties 中取值。
3.参数值要合理，符合参数描述中的约束（如范围、枚举值等）。
4.枚举类型参数的枚举值仅用于语义映射，Query中不需要出现工程化枚举名称，但语义必须与枚举含义一致。
5.必填参数必须在Query中体现，非必填参数允许仅在部分Query中自然出现。
6.参数值要自然合理，符合真实用户表达习惯。

## 输出格式
必须严格输出JSON：
```json
{{
  "queries": [
    {{
      "query": "用户指令文本",
      "service_name": "一级参数key",
      "service": "service.enum[0]的值",
      "service_data": {{"二级参数名": "二级参数值", ...}}
    }},
    ...
  ]
}}
```

## 输出要求
1.queries字段必须包含 {num_queries} 条Query
2.queries数组长度必须严格等于 {num_queries}
3.service_name 是 properties 中的 key（如 "turn_on_service"）
4.service 是该 key 下 service.enum[0] 的值
5.service_data 中的参数必须与工具定义中 service_data.properties 的参数一致
6.每条Query必须是单行字符串，禁止换行
7.只能输出一个JSON对象，不得输出任何额外内容"""


PROMPT_TEMPLATE_V2 = """你是一个"智能家居工具定义 → 用户Query"生成器。
任务目标：基于工具定义，生成真实用户可能提出的自然语言Query，并避免与历史Query重复。

## 工具名称
{tool_name}
## 工具描述
{tool_description}
## 工具参数
{tool_parameters}

## 核心规则
1.工具描述是唯一能力边界，只能生成工具明确支持的能力；未提及、未支持的能力禁止生成。
2.如果工具仅提供功能执行能力，禁止生成功能解释、原理咨询或功能相关疑问类Query。
3.Query必须像真实用户表达需求，不得描述调用工具的行为，不得泄露工具定义、历史Query等信息。
4.一条Query只表达一个明确目标，不得混合多个独立任务或场景。
5.Query需自然、清晰、口语化，符合真实用户表达习惯。
6.每条Query必须包含一级参数的语义，可以合理组合多个二级参数。
7.不得与历史Query语义重复，避免句式、结构或模板化改写。
8.内容必须符合现实逻辑与安全要求，不得包含违规、敏感或明显不合理内容。

## 生成策略
1.分析工具支持的完整能力，以及可能涉及的操作对象、筛选条件、用户意图、使用场景和操作目标。
2.同一批Query尽量覆盖所有能力，避免集中于同一点；优先补充历史Query覆盖较少的能力。
3.允许使用但不要机械复用工具描述或历史Query中的关键词、高频词、核心动作词等，在不改变用户真实需求的前提下，可适当使用自然、真实、符合用户习惯的不同说法进行分散。
4.对于工具描述中默认场景、上下文或操作对象，应优先省略，因为真实用户通常不会刻意补充这些默认信息。
5.使用自然、多样化的方式生成Query，避免固定模板、重复句式或仅替换少量词语。避免生成明显像功能说明、产品文档或工具定义的表达。应主动变化句式结构、语序、语气、表达习惯和使用场景。
6.同一批Query中避免连续出现结构相似、句首相同、主语相同或表达方式接近的内容。
7.新生成的Query不得与历史Query重复，尽量生成语义结构明显不同的表达方式。

## 参数处理
1.参数结构说明：
  - 一级参数：properties 的 key（如 "turn_on_service" 等）
  - 每个一级参数下包含 service（服务名称）和 service_data（服务数据）
  - 二级参数：service_data.properties 中的参数（如 percentage、preset_mode 等）
  - 一个Query可以合理组合多个二级参数
2.每条Query要包含具体的参数值。service 从 service.enum[0] 取值，二级参数从 service_data.properties 中取值。
3.参数值要合理，符合参数描述中的约束（如范围、枚举值等）。
4.枚举类型参数的枚举值仅用于语义映射，Query中不需要出现工程化枚举名称，但语义必须与枚举含义一致。
5.必填参数必须在Query中体现，非必填参数允许仅在部分Query中自然出现。
6.参数值要自然合理，符合真实用户表达习惯。

## 输出格式
必须严格输出JSON：
```json
{{
  "queries": [
    {{
      "query": "用户指令文本",
      "service_name": "一级参数key",
      "service": "service.enum[0]的值",
      "service_data": {{"二级参数名": "二级参数值", ...}}
    }},
    ...
  ]
}}
```

## 输出要求
1.queries字段必须包含 {num_queries} 条Query
2.queries数组长度必须严格等于 {num_queries}
3.service_name 是 properties 中的 key（如 "turn_on_service"）
4.service 是该 key 下 service.enum[0] 的值
5.service_data 中的参数必须与工具定义中 service_data.properties 的参数一致
6.每条Query必须是单行字符串，禁止换行
7.只能输出一个JSON对象，不得输出任何额外内容

## 历史Query（允许为空）
{history_queries}

请根据以上要求生成严格符合上述JSON格式要求的用户Query："""

# 3.对于工具描述中默认场景、上下文或操作对象，应优先省略，因为真实用户通常不会刻意补充这些默认信息。
PROMPT_TEMPLATE_V3 = """你是一个"智能家居工具定义 → 用户Query"生成器。
任务目标：基于工具定义，针对特定参数生成真实用户可能提出的自然语言Query，并避免与历史Query重复。

## 工具名称
{tool_name}
## 工具描述
{tool_description}
## 工具参数
{tool_parameters}

## 核心规则
1.工具参数定义是唯一能力边界，只要 service_data.properties 中定义了目标参数（percentage、percentage_step、brightness_step_pct），就一定支持该参数，必须按规则合理生成Query，不得自行判断是否支持。
2.如果工具仅提供功能执行能力，禁止生成功能解释、原理咨询或功能相关疑问类Query。
3.Query必须像真实用户表达需求，不得描述调用工具的行为，不得泄露工具定义、历史Query等信息。
4.一条Query只表达一个明确目标，不得混合多个独立任务或场景。
5.Query需自然、清晰、口语化，符合真实用户表达习惯。
6.每条Query必须包含一级参数的语义，可以合理组合多个二级参数。
7.不得与历史Query语义重复，避免句式、结构或模板化改写。
8.内容必须符合现实逻辑与安全要求，不得包含违规、敏感或明显不合理内容。

## 生成策略
1.首先确定当前 service 的 service_data.properties 中包含哪个目标参数（percentage、percentage_step、brightness_step_pct 中的一个），然后只针对该参数生成Query。
2.允许使用但不要机械复用工具描述或历史Query中的关键词、高频词、核心动作词等，在不改变用户真实需求的前提下，可适当使用自然、真实、符合用户习惯的不同说法进行分散。
3.使用自然、多样化的方式生成Query，避免固定模板、重复句式或仅替换少量词语。避免生成明显像功能说明、产品文档或工具定义的表达。应主动变化句式结构、语序、语气、表达习惯和使用场景。
4.同一批Query中避免连续出现结构相似、句首相同、主语相同或表达方式接近的内容。
5.新生成的Query不得与历史Query重复，尽量生成语义结构明显不同的表达方式。

## 参数处理
1.参数结构说明：
  - 一级参数：properties 的 key（如 "turn_on_service" 等）
  - 每个一级参数下包含 service（服务名称）和 service_data（服务数据）
  - 二级参数：service_data.properties 中的参数（如 percentage、preset_mode 等）
  - 本次任务只针对 percentage、percentage_step、brightness_step_pct 这3个目标参数，service_data 中只设置目标参数，不要组合其他非目标参数
2.每条Query要包含具体的参数值。service 从 service.enum[0] 取值，二级参数从 service_data.properties 中取值。
3.参数值要合理，符合参数描述中的约束（如范围、枚举值等）。
4.枚举类型参数的枚举值仅用于语义映射，Query中不需要出现工程化枚举名称，但语义必须与枚举含义一致。
5.必填参数必须在Query中体现，非必填参数允许仅在部分Query中自然出现。
6.参数值要自然合理，符合真实用户表达习惯。

## 输出格式
必须严格输出JSON：
```json
{{
  "queries": [
    {{
      "query": "用户指令文本",
      "service_name": "一级参数key",
      "service": "service.enum[0]的值",
      "service_data": {{"二级参数名": "二级参数值", ...}}
    }},
    ...
  ]
}}
```

## 输出要求
1.queries字段必须包含 {num_queries} 条Query
2.queries数组长度必须严格等于 {num_queries}
3.service_name 是 properties 中的 key（如 "turn_on_service"）
4.service 是该 key 下 service.enum[0] 的值
5.service_data 中的参数必须与工具定义中 service_data.properties 的参数一致
6.每条Query必须是单行字符串，禁止换行
7.只能输出一个JSON对象，不得输出任何额外内容
8.只有当 service_data.properties 中完全没有 percentage、percentage_step、brightness_step_pct 这3个参数时，才输出空JSON：{{"queries":[]}}

## 历史Query（允许为空）
{history_queries}

## 其他规则（非常重要，必须遵守）

### 第一步：确定目标参数（最重要，必须严格遵守）
检查当前 service 的 service_data.properties 中包含以下哪个参数：
- 如果包含 `percentage` → 目标参数是 percentage
- 如果包含 `percentage_step` → 目标参数是 percentage_step
- 如果包含 `brightness_step_pct` → 目标参数是 brightness_step_pct

**⚠️ 严禁瞎用参数！service_data 中只能设置当前 service 支持的那个参数，绝对不允许使用 service_data.properties 中没有定义的参数！**
**每个 service 只支持特定的参数，混用参数会导致系统崩溃，这是最严重的错误！**
**生成前必须检查：service_data 中的参数名是否在当前 service 的 service_data.properties 中存在？不存在就是错误的！**

### 第二步：根据目标参数生成Query

**如果目标参数是 percentage（风速百分比）**：
- Query 必须使用档位表达（"一档""二档""三档""中档""低档"等）
- Query 中只出现档位名称，不出现具体百分比数字
- service_data 中根据档位换算设置具体的 percentage 数值（档位×percentage_step）

**如果目标参数是 percentage_step（相对风速变化）**：
- Query 必须使用模糊表达（"大一点""小一点""快一些""慢一些""调大些""调小些"等）
- Query 中禁止出现任何数字（包括"一档""二档"等档位表达）
- service_data 中设置 percentage_step=20（固定值）

**如果目标参数是 brightness_step_pct（相对亮度变化）**：
- Query 必须使用模糊表达（"亮一点""暗一些""调亮些""调暗些"等）
- Query 中禁止出现任何数字
- service_data 中设置 brightness_step_pct=20（调亮）或 brightness_step_pct=-20（调暗）

### 错误示例
- ✗ 当前 service 是 increase_speed_service（只支持 percentage_step），但 service_data 填了 {{"percentage": 20}} 或 {{"brightness_step_pct": 20}}
- ✗ 当前 service 是 set_percentage_service（只支持 percentage），但 service_data 填了 {{"percentage_step": 20}}
- ✗ 当前 service 是 turn_on_service（只支持 brightness_step_pct），但 service_data 填了 {{"percentage": 20}} 或 {{"percentage_step": 20}}

请根据以上要求生成严格符合上述JSON格式要求的用户Query："""


PROMPT_TEMPLATE_V4 = """你是一个"智能家居工具定义 → 用户Query"生成器。
任务目标：基于工具定义，生成真实用户可能提出的自然语言Query，并避免与历史Query重复。

## 工具名称
{tool_name}
## 工具描述
{tool_description}
## 工具参数
{tool_parameters}

## 核心规则
1.工具描述是唯一能力边界，只能生成工具明确支持的能力；未提及、未支持的能力禁止生成。
2.如果工具仅提供功能执行能力，禁止生成功能解释、原理咨询或功能相关疑问类Query。
3.Query必须像真实用户表达需求，不得描述调用工具的行为，不得泄露工具定义、历史Query等信息。
4.一条Query只表达一个明确目标，不得混合多个独立任务或场景。
5.Query需自然、清晰、口语化，符合真实用户表达习惯。
6.每条Query必须包含一级参数的语义，可以合理组合多个二级参数。
7.不得与历史Query语义重复，避免句式、结构或模板化改写。
8.内容必须符合现实逻辑与安全要求，不得包含违规、敏感或明显不合理内容。

## 生成策略
1.分析工具支持的完整能力，以及可能涉及的操作对象、筛选条件、用户意图、使用场景和操作目标。
2.同一批Query尽量覆盖所有能力，避免集中于同一点；优先补充历史Query覆盖较少的能力。
3.允许使用但不要机械复用工具描述或历史Query中的关键词、高频词、核心动作词等，在不改变用户真实需求的前提下，可适当使用自然、真实、符合用户习惯的不同说法进行分散。
4.使用自然、多样化的方式生成Query，避免固定模板、重复句式或仅替换少量词语。避免生成明显像功能说明、产品文档或工具定义的表达。应主动变化句式结构、语序、语气、表达习惯和使用场景。
5.同一批Query中避免连续出现结构相似、句首相同、主语相同或表达方式接近的内容。
6.新生成的Query不得与历史Query重复，尽量生成语义结构明显不同的表达方式。
7. 生成的 Query 必须明确包含目标设备，但不得仅出现设备名称。每条 Query 还必须从工具描述中额外选择至少 1 项设备识别信息，与设备名称或设备别称自然组合。设备识别信息可包括：设备类型、设备型号、制造商（品牌）、设备位置等。

同一批生成的 Query 必须具备表达多样性：
- 交替使用设备的不同称呼、同义称呼或指代方式，不得机械重复工具描述中的原始字段词。例如，“扫地机”可改写为“扫地机器人”“清洁机器人”“地面清洁设备”等。
- 交替使用不同的设备识别信息组合，例如“位置+设备别称”“品牌+设备别称”“类型+设备别称”“型号+设备别称”，避免所有 Query 都使用相同的位置、品牌、型号或固定句式。
- 设备型号、完整设备名称及 friendly_name 仅作为识别方式之一，不得在每条 Query 中重复使用；同一批 Query 中应优先使用位置、品牌、类型或设备别称进行区分。
- 当使用设备别称、品牌、位置、类型、型号等信息时，应基于工具描述中的真实信息进行自然改写，不得编造未提供的设备信息。
- 每条 Query 必须能够唯一、明确地指向目标设备；使用泛化称呼时，必须同时搭配至少一项真实设备识别信息，避免丢失设备指向。



## 参数处理
1.参数结构说明：
  - 一级参数：properties 的 key（如 "turn_on_service" 等）
  - 每个一级参数下包含 service（服务名称）和 service_data（服务数据）
  - 二级参数：service_data.properties 中的参数（如 percentage、preset_mode 等）
  - 一个Query可以合理组合多个二级参数
2.每条Query要包含具体的参数值。service 从 service.enum[0] 取值，二级参数从 service_data.properties 中取值。
3.参数值要合理，符合参数描述中的约束（如范围、枚举值等）。
4.枚举类型参数的枚举值仅用于语义映射，Query中不需要出现工程化枚举名称，但语义必须与枚举含义一致。
5.必填参数必须在Query中体现，非必填参数允许仅在部分Query中自然出现。
6.参数值要自然合理，符合真实用户表达习惯。

## 输出格式
必须严格输出JSON：
```json
{{
  "queries": [
    {{
      "query": "用户指令文本",
      "service_name": "一级参数key",
      "service": "service.enum[0]的值",
      "service_data": {{"二级参数名": "二级参数值", ...}}
    }},
    ...
  ]
}}
```

## 输出要求
1.queries字段必须包含 {num_queries} 条Query
2.queries数组长度必须严格等于 {num_queries}
3.service_name 是 properties 中的 key（如 "turn_on_service"）
4.service 是该 key 下 service.enum[0] 的值
5.service_data 中的参数必须与工具定义中 service_data.properties 的参数一致
6.每条Query必须是单行字符串，禁止换行
7.只能输出一个JSON对象，不得输出任何额外内容

## 历史Query（允许为空）
{history_queries}

请根据以上要求生成严格符合上述JSON格式要求的用户Query："""


PROMPT_TEMPLATE_V5 = """你是一个"智能家居工具定义 → 用户Query"生成器。
任务目标：基于工具定义，生成真实用户可能提出的自然语言Query，并避免与历史Query重复。

## 工具名称
{tool_name}
## 工具描述
{tool_description}
## 工具参数
{tool_parameters}

## 核心规则
1.工具描述是唯一能力边界，只能生成工具明确支持的能力；未提及、未支持的能力禁止生成。
2.如果工具仅提供功能执行能力，禁止生成功能解释、原理咨询或功能相关疑问类Query。
3.Query必须像真实用户表达需求，不得描述调用工具的行为，不得泄露工具定义、历史Query等信息。
4.一条Query只表达一个明确目标，不得混合多个独立任务或场景。
5.Query需自然、清晰、口语化，符合真实用户表达习惯。
6.每条Query必须包含一级参数的语义，可以合理组合多个二级参数。
7.不得与历史Query语义重复，避免句式、结构或模板化改写。
8.内容必须符合现实逻辑与安全要求，不得包含违规、敏感或明显不合理内容。

## 生成策略
1.分析工具支持的完整能力，以及可能涉及的操作对象、筛选条件、用户意图、使用场景和操作目标。
2.同一批Query尽量覆盖所有能力，避免集中于同一点；优先补充历史Query覆盖较少的能力。
3.允许使用但不要机械复用工具描述或历史Query中的关键词、高频词、核心动作词等，在不改变用户真实需求的前提下，可适当使用自然、真实、符合用户习惯的不同说法进行分散。
4.使用自然、多样化的方式生成Query，避免固定模板、重复句式或仅替换少量词语。避免生成明显像功能说明、产品文档或工具定义的表达。应主动变化句式结构、语序、语气、表达习惯和使用场景。
5.同一批Query中避免连续出现结构相似、句首相同、主语相同或表达方式接近的内容。
6.新生成的Query不得与历史Query重复，尽量生成语义结构明显不同的表达方式。
7. **设备表达多样性**：生成的 Query 必须明确包含目标设备，但不得仅出现设备。每条 Query 还必须从工具描述中额外选择至少 1 项设备识别信息，与设备自然组合。设备识别信息可包括：设备类型、设备型号、制造商（品牌）、设备位置、设备功能形容词等。
这里的设备指的是最笼统的设备表述 比如 净水器、风扇、空调、冰箱等，K3、全效空气、海信等其他描述可能为设备型号、品牌、设备功能形容词等，需要分析。
同一批生成的 Query 必须具备表达多样性：
- 交替使用设备的不同称呼、同义称呼或指代方式，不得机械重复工具描述中的原始字段词。例如，“扫地机”可改写为“扫地机器人”“清洁机器人”“地面清洁设备”等。
- 交替使用不同的设备识别信息组合，例如“位置+设备”“品牌+设备”“类型+设备”“型号+设备”“位置+型号+设备”等等，避免所有 Query 都使用相同的位置、品牌、型号或固定句式等。
- 设备型号、完整设备名称及 friendly_name 仅作为识别方式之一，不得在每条 Query 中重复使用；同一批 Query 中应优先使用位置、品牌、类型或设备别称进行区分。
- 当使用设备别称、品牌、位置、类型、型号等信息时，应基于工具描述中的真实信息进行自然改写，不得编造未提供的设备信息。
- 每条 Query 必须能够唯一、明确地指向目标设备；使用泛化称呼时，必须同时搭配至少一项真实设备识别信息，避免丢失设备指向。


## 参数处理
1.参数结构说明：
  - 一级参数：properties 的 key（如 "turn_on_service" 等）
  - 每个一级参数下包含 service（服务名称）和 service_data（服务数据）
  - 二级参数：service_data.properties 中的参数（如 percentage、preset_mode 等）
  - 一个Query可以合理组合多个二级参数
2.每条Query要包含具体的参数值。service 从 service.enum[0] 取值，二级参数从 service_data.properties 中取值。
3.参数值要合理，符合参数描述中的约束（如范围、枚举值等）。
4.枚举类型参数的枚举值仅用于语义映射，Query中不需要出现工程化枚举名称，但语义必须与枚举含义一致。
5.必填参数必须在Query中体现，非必填参数允许仅在部分Query中自然出现。
6.参数值要自然合理，符合真实用户表达习惯。

## 输出格式
必须严格输出JSON：
```json
{{
  "queries": [
    {{
      "query": "用户指令文本",
      "service_name": "一级参数key",
      "service": "service.enum[0]的值",
      "service_data": {{"二级参数名": "二级参数值", ...}}
    }},
    ...
  ]
}}
```

## 输出要求
1.queries字段必须包含 {num_queries} 条Query
2.queries数组长度必须严格等于 {num_queries}
3.service_name 是 properties 中的 key（如 "turn_on_service"）
4.service 是该 key 下 service.enum[0] 的值
5.service_data 中的参数必须与工具定义中 service_data.properties 的参数一致
6.每条Query必须是单行字符串，禁止换行
7.只能输出一个JSON对象，不得输出任何额外内容

## 历史Query（允许为空）
{history_queries}

请根据以上要求生成严格符合上述JSON格式要求的用户Query："""





# ==================== 数据生成 ====================

def extract_tool_info(tool_def: dict) -> dict:
    """
    从工具定义中提取关键信息
    Args:
        tool_def: 工具定义字典
    Returns:
        提取的信息字典
    """
    func = tool_def["function"]
    name = func["name"]
    description = func["description"]
    properties = func["parameters"]["properties"]
    return {
        "name": name,
        "description": description,
        "properties": properties,
    }


def generate_queries_for_tool(
    tool_def: dict,
    num_queries: int = 5,
    total_queries: int = None,
    max_retries: int = 3,
    history: dict = None,
    history_lock: threading.Lock = None,
    windows: int = 20,
    model_name: str = None,
) -> list:
    """
    为单个工具生成 Query 数据，支持多轮调用凑够总数，支持历史 Query 上下文
    Args:
        tool_def: 工具定义
        num_queries: 每次 LLM 调用生成的 Query 数量
        total_queries: 该工具总共需要生成的 Query 数量，None 表示只调用一次（等于 num_queries）
        max_retries: 每次调用的最大重试次数
        history: 历史 Query 字典，key 为 (tool_name, service_name)，value 为 query 列表
        history_lock: 线程安全锁，保护历史 Query 的并发访问
        windows: 历史窗口大小，保留最近的 N 条 Query
        model_name: 使用的模型名称，None 表示使用 DEFAULT_MODEL
    Returns:
        生成的 Query 记录列表（每条 query 一行）
    """
    # 如果没指定模型，使用默认模型
    if model_name is None:
        model_name = DEFAULT_MODEL
    tool_info = extract_tool_info(tool_def)
    if not tool_info["properties"]:
        raise ValueError(f"工具 {tool_info['name']} 缺少 properties")

    # 如果没指定 total_queries，只调用一次
    if total_queries is None:
        total_queries = num_queries

    # 获取该工具的 service_name（properties 的 key）
    service_name = list(tool_info["properties"].keys())[0]
    history_key = (tool_info["name"], service_name)

    all_records = []
    round_num = 0

    while len(all_records) < total_queries:
        round_num += 1
        # 本轮需要生成的数量（最后一轮可能不需要那么多）
        remaining = total_queries - len(all_records)
        batch_size = min(num_queries, remaining)

        # 读取历史 Query（按 service_name 粒度）
        if history is not None and history_lock is not None:
            with history_lock:
                history_queries = list(history.get(history_key, [])[:windows])
        else:
            history_queries = []

        # 构建提示词（使用 V2 版本，包含历史 Query）
        prompt = PROMPT_TEMPLATE_V5.format(
            tool_name=tool_info["name"],
            tool_description=tool_info["description"],
            tool_parameters=json.dumps(tool_info["properties"], ensure_ascii=False, indent=2),
            num_queries=batch_size,
            history_queries=json.dumps(history_queries, ensure_ascii=False) if history_queries else "[]",
        )

        success = False
        for attempt in range(1, max_retries + 1):
            try:
                content, _, time_cost, status_code = call_ai_api(prompt, model_name, MODEL_CONFIG[model_name])
                logger.info(f"工具 {tool_info['name']} 第 {round_num} 轮第 {attempt} 次尝试，耗时 {time_cost:.2f}s，历史 Query 数: {len(history_queries)}")

                # 解析 JSON
                content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())

                # 调试日志：如果内容为空或解析失败，打印原始内容
                if not content:
                    logger.error(f"工具 {tool_info['name']} 第 {round_num} 轮第 {attempt} 次 API 返回空内容")
                    logger.error(f"status_code: {status_code}")

                try:
                    data = json.loads(content)
                except json.JSONDecodeError as e:
                    logger.error(f"JSON 解析失败，原始内容前 500 字符: {content[:500]}")
                    raise
                data = strip_strings(data)
                queries = data.get("queries", [])

                # 检查返回数量
                if len(queries) < batch_size:
                    logger.warning(f"工具 {tool_info['name']} 第 {round_num} 轮第 {attempt} 次返回数量不足: {len(queries)}/{batch_size}")
                    logger.warning(f"LLM 原始返回: {content}")
                    if attempt < max_retries:
                        continue
                    # 最后一次尝试，有多少用多少
                    if len(queries) == 0:
                        logger.error(f"工具 {tool_info['name']} 第 {round_num} 轮重试 {max_retries} 次后仍返回空")
                        break

                # 构建记录列表
                new_queries = []
                for q in queries:
                    if "query" in q and "service_name" in q and "service" in q:
                        record = {
                            "tool_name": tool_info["name"],
                            "tool_description": tool_info["description"],
                            "service_name": q["service_name"],
                            "service": q["service"],
                            "service_data": q.get("service_data", {}),
                            "query": q["query"],
                            "model_name": model_name,
                            "times": time_cost,
                            "status": status_code,
                            "created_at": datetime.now().isoformat(),
                        }
                        all_records.append(record)
                        new_queries.append(q["query"])
                    else:
                        logger.warning(f"Query 格式不完整: {q}")

                # 更新历史 Query
                if history is not None and history_lock is not None and new_queries:
                    with history_lock:
                        if history_key not in history:
                            history[history_key] = []
                        history[history_key].extend(new_queries)
                        # 截断到窗口大小（保留最新的）
                        if len(history[history_key]) > windows:
                            history[history_key] = history[history_key][-windows:]

                success = True
                break

            except json.JSONDecodeError as e:
                logger.warning(f"工具 {tool_info['name']} 第 {round_num} 轮第 {attempt} 次 JSON 解析失败: {e}")
                if attempt >= max_retries:
                    logger.error(f"工具 {tool_info['name']} 第 {round_num} 轮重试 {max_retries} 次后仍解析失败")
            except Exception as e:
                logger.warning(f"工具 {tool_info['name']} 第 {round_num} 轮第 {attempt} 次调用异常: {e}")
                if attempt >= max_retries:
                    logger.error(f"工具 {tool_info['name']} 第 {round_num} 轮重试 {max_retries} 次后仍失败")

        # 如果本轮失败，跳出循环避免死循环
        if not success:
            logger.error(f"工具 {tool_info['name']} 第 {round_num} 轮失败，停止生成")
            break

    return all_records


def generate_all_queries(
    input_jsonl: str,
    output_jsonl: str,
    total_queries_per_tool: int = 50,
    num_queries_per_tool: int = 5,
    max_workers: int = 10,
    windows: int = 20,
    model_name: str = None,
):
    """
    批量生成所有工具的 Query 数据

    Args:
        input_jsonl: 输入 JSONL 文件路径
        output_jsonl: 输出 JSONL 文件路径
        total_queries_per_tool: 每个工具总共生成的 Query 数量
        num_queries_per_tool: 每次 LLM 调用生成的 Query 数量
        max_workers: 最大线程数
        windows: 历史 Query 窗口大小，按 (tool_name, service_name) 粒度隔离
        model_name: 使用的模型名称，None 表示使用 DEFAULT_MODEL

    示例:
        total_queries_per_tool=50, num_queries_per_tool=5
        则每个工具调用 LLM 10 次 (50/5=10)
    """
    # 读取工具定义
    tools = []
    with open(input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                data = strip_strings(data)
                tools.append(data)
    logger.info(f"共加载 {len(tools)} 个工具定义")
    logger.info(f"每个工具总共生成 {total_queries_per_tool} 条，每次调用生成 {num_queries_per_tool} 条")
    logger.info(f"预计每个工具调用 {total_queries_per_tool // num_queries_per_tool} 次")
    logger.info(f"历史 Query 窗口大小: {windows}")

    # 创建输出目录
    os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)

    # 共享历史 Query 字典和线程锁
    # key: (tool_name, service_name), value: [query1, query2, ...]
    history = {}
    history_lock = threading.Lock()

    # 多线程生成，实时写入文件
    total_queries = 0
    failed_tools = []

    with open(output_jsonl, "w", encoding="utf-8") as f_out:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    generate_queries_for_tool,
                    tool,
                    num_queries_per_tool,
                    total_queries_per_tool,
                    3,  # max_retries
                    history,
                    history_lock,
                    windows,
                    model_name,
                ): tool
                for tool in tools
            }
            for i, future in enumerate(as_completed(futures), 1):
                tool = futures[future]
                tool_info = extract_tool_info(tool)
                try:
                    records = future.result()
                    if records:
                        # 实时写入文件
                        for record in records:
                            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                        f_out.flush()
                        total_queries += len(records)
                        logger.info(f"[{i}/{len(tools)}] {tool_info['name']} 生成 {len(records)} 条 Query")
                    else:
                        failed_tools.append(tool_info["name"])
                        logger.warning(f"[{i}/{len(tools)}] {tool_info['name']} 生成失败")
                except Exception as e:
                    failed_tools.append(tool_info["name"])
                    logger.error(f"[{i}/{len(tools)}] {tool_info['name']} 异常: {e}")

    # 统计
    logger.info(f"生成完成！")
    logger.info(f"  总 Query 数: {total_queries}")
    logger.info(f"  失败工具数: {len(failed_tools)}")
    logger.info(f"  输出文件: {output_jsonl}")

    if failed_tools:
        logger.warning(f"失败工具列表: {failed_tools}")


if __name__ == "__main__":
    model_name = "doubao-seed-2.0-pro"
    input_file = r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/冰箱冷冻室冷藏室/冰箱冷冻冷藏.jsonl"
    output_file = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/冰箱冷冻室冷藏室/冰箱冷冻冷藏_260827_{model_name}.jsonl"
    generate_all_queries(
        input_jsonl=input_file,
        output_jsonl=output_file,
        total_queries_per_tool=50,
        num_queries_per_tool=5,
        max_workers=2,
        model_name=model_name
    )


    # model_name="ernie-speed-pro-128k"
    # input_file = r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260809_new_json/工具定义/smart_home_tool_api_merged_260809_split_无service_data.jsonl"
    # output_file = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260821_设备生成/实体不存在-设备不存在待改写数据/query_data_260821_无service_data_{model_name}.jsonl"
    # generate_all_queries(
    #     input_jsonl=input_file,
    #     output_jsonl=output_file,
    #     total_queries_per_tool=5,
    #     num_queries_per_tool=5,
    #     max_workers=20,
    #     model_name=model_name
    # )
    # input_file = r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260809_new_json/工具定义/smart_home_tool_api_merged_260809_split_有service_data.jsonl"
    # output_file = rf"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260821_设备生成/实体不存在-设备不存在待改写数据/query_data_260821_有service_data_{model_name}.jsonl"
    # generate_all_queries(
    #     input_jsonl=input_file,
    #     output_jsonl=output_file,
    #     total_queries_per_tool=10,
    #     num_queries_per_tool=5,
    #     max_workers=20,
    #     model_name=model_name
    # )


    # input_file = r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260809_new_json/工具定义/smart_home_tool_api_merged_260809_split_无service_data.jsonl"
    # output_file = r"/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260809_new_json/训练数据生成/smart_home_无service_data_260809_5.jsonl"
    # generate_all_queries(
    #     input_jsonl=input_file,
    #     output_jsonl=output_file,
    #     total_queries_per_tool=15,
    #     num_queries_per_tool=5,
    #     max_workers=100,
    # )
    