# Z_DATA_GEN — Query 数据生成系统

基于多模式、多模型的并发 query 生成与改写系统。支持三阶段流程（生成 → 改写 → 示例改写）、灵活的分配策略、工具过滤、外部数据源合并，以及各阶段独立的统计报告。

---

## 目录

- [整体架构](#整体架构)
- [核心概念](#核心概念)
- [入口函数 generate_queries_concurrent 参数详解](#入口函数-generate_queries_concurrent-参数详解)
- [count 语义对照表](#count-语义对照表)
- [model 语义详解](#model-语义详解)
- [模型选择统一规则](#模型选择统一规则)
- [如何跳过某个阶段](#如何跳过某个阶段)
- [输出文件](#输出文件)
- [使用示例](#使用示例)

---

## 整体架构

系统分为三个阶段，每个阶段都采用**三步分配**架构，统计/输出/StateManager 完全独立：

```
┌────────────────────────────────────────────────────────────────┐
│                   generate_queries_concurrent                   │
├──────────────────┬───────────────────┬─────────────────────────┤
│  1. 生成阶段      │  2. 改写阶段        │  3. 示例改写阶段          │
│  (data_mode=     │  (P5/P6等)        │  (P4等)                 │
│   "generate")    │                   │                         │
│  每工具生成N条    │  数据源:第一阶段选取 │  数据源:全部工具的        │
│                  │  +外部数据         │  examples 字段           │
├──────────────────┼───────────────────┼─────────────────────────┤
│ Step1: 正数count  │ Step1: 正数百分比   │ Step1: 正数百分比        │
│       +空集均分   │       +空集均分    │       +空集均分          │
│       →正数权重模型│       →正数权重模型 │       →正数权重模型      │
├──────────────────┼───────────────────┼─────────────────────────┤
│ Step2: -1模式    │ Step2: -1模式      │ Step2: -1模式           │
│       →正数权重模型│       →正数权重模型 │       →正数权重模型      │
├──────────────────┼───────────────────┼─────────────────────────┤
│ Step3: -1模式    │ Step3: -1模式      │ Step3: -1模式           │
│       →-1权重模型│       →-1权重模型  │       →-1权重模型        │
│       /全局兜底   │       /全局兜底    │       /全局兜底          │
└──────────────────┴───────────────────┴─────────────────────────┘
```

- **生成阶段**：每个工具独立生成 `queries_per_tool` 条，按 `gen_mode_config` 分配模式与模型
- **改写阶段**：从生成结果按比例选取 query（+可选外部数据源），走改写三步分配
- **示例改写阶段**：数据源为全部工具自带的 `examples` 字段，每条 example 作为独立 query 走改写三步分配

---

## 核心概念

### 模式 (mode)

在 `config/generate_config.json` 中定义，每个模式对应一个 prompt 模板，通过 `stage` 字段区分所属阶段：

| stage | 用途 | 默认模式 |
|-------|------|---------|
| `generation` | 生成阶段 | P1, P2, P3 |
| `example_rewrite` | 示例改写阶段 | P4 |
| `rewrite` | 改写阶段 | P5, P6 |

### 三步分配

生成阶段和改写/示例改写阶段遵循相同的三步分配架构，区别仅在 count 语义（固定条数 vs 百分比）：

| 步骤 | 筛选条件 | 模型选择 |
|------|---------|---------|
| Step1 | count 含正数 或 空集 | 正数权重模型精确分配；无正数则优先-1模型，再全局 |
| Step2 | count 含 -1 且有正数权重模型 | 正数权重模型精确分配 |
| Step3 | count 含 -1 且无正数权重模型 | 优先-1模型，既没有正数也没有-1用全局 |

---

## 入口函数 generate_queries_concurrent 参数详解

```python
def generate_queries_concurrent(
    tools_path: str,
    queries_per_tool: int,
    batch_size: int = 5,
    windows: int = 5,
    output_jsonl_path: str = "output/async_output.jsonl",
    sheet_name: str = "Sheet1",
    gen_mode_config: dict = None,
    example_rewrite_mode_config: dict = None,
    rewrite_mode_config: dict = None,
    third_ai_config_path: str = None,
    global_tools: list = None,
    max_workers: int = 4,
    need_rewrite_path: str = None,
    data_mode: str = "generate",
    first_stage_ratio: float = 0.65,
    rewrite_batch_size: int = 3,
    rewrite_queries_per_query: int = 3,
):
```

---

### 1. tools_path

工具定义文件路径。按扩展名自动识别：

| 扩展名 | 格式 |
|--------|------|
| `.json` | JSON 数组 |
| `.jsonl` | JSONL（每行一个工具） |
| `.xlsx` / `.xls` | Excel（需配合 `sheet_name`） |

**工具对象格式**：
```json
{
    "name": "weather_query",
    "description": "查询指定城市的天气信息",
    "inputSchema": {"type": "object", "properties": {...}, "required": [...]},
    "examples": [{"query": "北京今天天气怎么样"}],
    "other_ctrl": ""
}
```

**强校验**：每个工具必须有非空的 `name` 和 `description`。

**注意**：改写/示例改写阶段通过 `tool_name` 查找工具定义，**不支持重名工具**。

---

### 2. queries_per_tool

每个工具的生成目标条数（仅生成阶段使用）。

**约束**：所有模式 `count` 中的正数（固定数量）之和不能超过此值。

---

### 3. batch_size

每轮 LLM 调用生成的 query 数量（仅生成阶段）。

**优先级**：`gen_mode_config` 中模式自带的 `batch_size` > 此全局 `batch_size`。

---

### 4. windows

历史 query 窗口大小。生成阶段和改写/示例改写阶段都使用：

- **生成阶段**：按 `(tool_name, mode)` 隔离，每次生成时将最近 `windows` 条已生成的 query 作为上下文
- **改写/示例改写阶段**：按 `(tool_name, mode, original_query)` 隔离，每轮改写时将最近 `windows` 条已改写的 query 作为上下文，防止多轮改写时重复

设为 0 不使用历史窗口。配合 `rewrite_queries_per_query > rewrite_batch_size` 的多轮改写时，建议 `windows` ≥ `rewrite_queries_per_query - rewrite_batch_size` 以覆盖所有已生成结果。

---

### 5. output_jsonl_path

生成数据的输出 JSONL 文件路径。自动创建父目录。

**派生文件**（自动生成）：

| 文件 | 阶段 | 说明 |
|------|------|------|
| `<base>.jsonl` | 生成 | 生成数据 |
| `<base>_prompt_map.jsonl` | 生成 | prompt 去重映射 |
| `<base>_statistics.xlsx` | 生成 | 生成阶段统计 |
| `<base>_rewrite.jsonl` | 改写 | 改写数据 |
| `<base>_rewrite_prompt_map.jsonl` | 改写 | 改写 prompt 去重映射 |
| `<base>_rewrite_statistics.xlsx` | 改写 | 改写阶段统计 |
| `<base>_examples.jsonl` | 示例改写 | 提取的 examples 数据源 |
| `<base>_example_rewrite.jsonl` | 示例改写 | 示例改写数据 |
| `<base>_example_rewrite_prompt_map.jsonl` | 示例改写 | 示例改写 prompt 去重映射 |
| `<base>_example_rewrite_statistics.xlsx` | 示例改写 | 示例改写阶段统计 |

---

### 6. sheet_name

Excel 工具文件的 sheet 名称。仅 `tools_path` 为 `.xlsx`/`.xls` 时生效。

---

### 7. gen_mode_config

生成阶段的模式配置字典。key 必须是 `stage="generation"` 的模式。

**默认行为**：`None` 或 `{}` 时，自动加载所有 `stage="generation"` 的模式。

**模式配置结构**：
```python
{
    "P1": {
        "count": {2},                              # 集合，分配策略
        "model": {"Qwen-3.5plus": 2, "doubao": 1}, # 字典，模型权重
        "tools": ["weather_query", "calculator"],  # 列表，工具过滤
        "batch_size": 10                           # 可选，覆盖全局 batch_size
    },
    "P2": None,  # None 等同于 {}（默认配置）
}
```

详见 [count 语义对照表](#count-语义对照表) 和 [model 语义详解](#model-语义详解)。

---

### 8. example_rewrite_mode_config

示例改写阶段的模式配置字典。key 必须是 `stage="example_rewrite"` 的模式。

**默认行为**：`None` 或 `{}` 时，自动加载所有 `stage="example_rewrite"` 的模式（即 P4）。

**count 语义**：同改写阶段，正数=百分比，空集=均分，`{0}`=不参与，`-1`=兜底。

**数据源**：系统自动遍历全部工具的 `examples` 字段，每条 example 展开成一条 record（含 `query`/`tool_name`/`parent_jsonl_name`），落盘到 `<base>_examples.jsonl`，然后走改写三步分配。

---

### 9. rewrite_mode_config

改写阶段的模式配置字典。key 必须是 `stage="rewrite"` 的模式。

**默认行为**：`None` 或 `{}` 时，自动加载所有 `stage="rewrite"` 的模式（即 P5、P6）。

**count 语义**：正数=百分比，空集=均分，`{0}`=不参与，`-1`=兜底。

---

### 10. third_ai_config_path

第三方 AI 模型配置文件路径。`None` 时使用 `config/third_AI_config.json`。

**配置格式**：
```json
{
    "Qwen-3.5plus": {"mode": "HISP", "key": "3ae17c095f4a4addb274aa195e7271ea"},
    "doubao": {"mode": "HISP", "key": "aa3399477883433f9f1552f7d54325cc"},
    "Qwen3.7-Plus":{"mode": "HONOR_OPENAI", "model":"Qwen3.7-Plus", "url": "https://model-aigw-b.digital.hihonor.com/honor-llm/v1/chat/completions", "headers":{}},
    "gpt-5.4":{"mode": "HONOR_OPENAI", "model":"gpt-5.4", "url":"https://model-aigw-b.digital.hihonor.com/gpt-5.4/v1/chat/completions"}
}
```

**校验**：所有 `model` 字典里的模型名必须在此配置中存在。

---

### 11. global_tools

全局工具白名单。`None` 表示不限制。

**工具过滤优先级**（从高到低）：
1. `gen_mode_config` 中模式自带的 `tools`（模式级别）
2. `global_tools`（全局级别）
3. 全部工具（默认）

**注意**：仅影响生成阶段。改写/示例改写阶段通过数据的 `tool_name` 字段确定工具，不受此参数限制。

---

### 12. max_workers

并发线程池最大线程数。Scheduler 全程只创建一次，但每个阶段（及阶段内的每步分配）调用 `run_phase` 时各启动一个线程池，共用此 `max_workers` 配置。

---

### 13. need_rewrite_path

外部改写数据源路径（JSONL 格式）。每行是一条 record，至少包含 `tool_name` 和 `query` 字段。

**与 data_mode 的关系**：

| data_mode | need_rewrite_path | 改写数据源 |
|-----------|------------------|-----------|
| `"generate"` | `None` | 仅从第一阶段按 `first_stage_ratio` 选取 |
| `"generate"` | 有值 | 第一阶段选取 + 外部数据 |
| `"rewrite"` | **必填** | 仅用外部数据（跳过生成阶段） |

---

### 14. data_mode

| 值 | 生成阶段 | 改写阶段 | 示例改写阶段 | need_rewrite_path |
|----|---------|---------|------------|-------------------|
| `"generate"` | 执行 | 执行 | 执行 | 可选 |
| `"rewrite"` | 跳过 | 执行 | 执行 | **必填** |

---

### 15. first_stage_ratio

生成模式下，从第一阶段生成结果中选取多少比例的 query 作为改写数据源。

**计算**：`select_count = int(总生成数 * first_stage_ratio)`

---

### 16. rewrite_batch_size

改写/示例改写阶段，**每轮 LLM 请求**生成的 query 数量（填入 prompt 的 `$${BATCH_SIZE}$$` 槽位）。

**优先级**：模式配置自带的 `per_round_size` > 此全局 `rewrite_batch_size`。

**补齐机制**：一次 LLM 调用返回不足时循环补齐（直到达到 `rewrite_queries_per_query` 的总量目标）。重试耗尽还没凑够，有多少写多少。

---

### 17. rewrite_queries_per_query

改写/示例改写阶段，**每条原始 query 改写出的总条数**（循环终止目标）。

**与 `rewrite_batch_size` 的关系**：

| 参数 | 职责 | 默认值 |
|------|------|--------|
| `rewrite_queries_per_query` | 每条 query 的总量目标（控制循环多少轮） | 3 |
| `rewrite_batch_size` | 每轮 LLM 请求量（填入 `$${BATCH_SIZE}$$`） | 3 |

两者默认相等（旧行为：一轮就完成）。当 `rewrite_queries_per_query > rewrite_batch_size` 时，会多轮调用 LLM 补齐总量，配合 `windows` 历史窗口可防重复。

**示例**：
```python
# 每条原始 query 改写出 50 条，每轮请求 5 条 → 约 10 轮
rewrite_queries_per_query=50,
rewrite_batch_size=5,
windows=50,  # 历史窗口覆盖所有已生成 query，防重复
```

**优先级**：模式配置自带的 `batch_size` 覆盖 `rewrite_queries_per_query`（总量），模式配置自带的 `per_round_size` 覆盖 `rewrite_batch_size`（每轮量）。

---

## count 语义对照表

生成阶段和改写/示例改写阶段的 `count` 语义**不同**：

| count 值 | 生成阶段含义 | 改写/示例改写阶段含义 |
|----------|------------|-------------------|
| 正整数 | 固定条数（如 `{2}` = 每工具 2 条） | 百分比（如 `{30}` = 选取 30%） |
| `{0}` | 均分剩余 | **不参与**（比例为 0） |
| `set()` 空集 | 默认均分 | 默认均分 |
| `{-1}` | 随机兜底 | 随机兜底 |
| 混合 | 组合（如 `{2, -1}` = 固定 2 + 兜底） | 组合（如 `{30, -1}` = 30% + 兜底） |

**生成阶段约束**：正数之和 ≤ `queries_per_tool`
**改写/示例改写阶段约束**：正数（百分比）之和 ≤ 100

> **注意**：空集 `set()` 和 `{0}` 在改写阶段语义相反——空集是"均分剩余"，`{0}` 是"比例为0不参与"。利用 `{0}` 可以跳过某个模式。

---

## model 语义详解

`model` 字典定义模型权重：

```python
"model": {
    "Qwen-3.5plus": 2,    # 正数权重
    "doubao": -1,         # 负数权重（-1）
    "other_model": 0      # 0 不参与（等同于不写）
}
```

| 权重值 | 含义 | 参与的步骤 |
|--------|------|-----------|
| 正整数（如 2） | 精确权重，按权重比例分配 | Step1、Step2 |
| 负整数（如 -1） | 随机模型候选 | Step3 |
| 0 | 不参与 | 不参与 |

**正数权重**：使用最大余数法（`_largest_remainder_allocation`）按权重比例精确分配。例如 `{"A": 2, "B": 1}` 分配 9 条 → A 得 6 条，B 得 3 条。

---

## 模型选择统一规则

三个阶段遵循相同的模型选择规则：

```
有正数权重 → 按正数权重精确分配（Step1/Step2）
    ↓ 没有
有 -1 权重模型 → 随机选 -1 模型（Step3）
    ↓ 既没有正数也没有 -1
用全局所有模型随机选（Step3 全局兜底）
```

---

## 如何跳过某个阶段

### 跳过生成阶段

`data_mode="rewrite"`（需配合 `need_rewrite_path` 必填）。

### 跳过改写阶段（P5/P6）

`data_mode="generate"` + `first_stage_ratio=0` + `need_rewrite_path=None` → 改写数据源为空，自动跳过。

### 跳过示例改写阶段（P4）

`example_rewrite_mode_config={"P4": {"count": {0}}}` → P4 比例为 0，不参与任何分配步骤，0 产出。

> 注意：`{}`（空集）是"均分全部"，`{0}` 才是"禁用"。

---

## 输出文件

以 `output_jsonl_path = "output/result.jsonl"` 为例，record 字段结构：

```json
{
    "query": "生成的query文本",
    "tool_name": "weather_query",
    "tool_description": "工具描述",
    "mode": "P1",
    "model_name": "Qwen-3.5plus",
    "stage": "phase1_weighted",
    "parent_query": null,
    "parent_jsonl_name": null,
    "round_index": 0,
    "retry_count": 0,
    "times": 0.5,
    "status": 200,
    "prompt_hash": "abc123",
    "created_at": "2026-07-15T17:48:00"
}
```

- **生成阶段**：`parent_query` 和 `parent_jsonl_name` 为 `null`
- **改写阶段**：`parent_query` = 被改写的原始 query，`parent_jsonl_name` = 来源文件名
- **示例改写阶段**：`parent_query` = 工具的 example 原文，`parent_jsonl_name` = 工具定义文件名

---

## 使用示例

### 示例 1：完整三阶段（默认配置）

```python
from data_gen import generate_queries_concurrent

generate_queries_concurrent(
    tools_path="data/tools.xlsx",
    queries_per_tool=50,
    output_jsonl_path="output/result.jsonl",
    gen_mode_config={"P1": {}, "P2": {}, "P3": {}},  # 生成 P1-P3 均分
    example_rewrite_mode_config={},                    # 示例改写 P4（默认加载）
    rewrite_mode_config={},                            # 改写 P5/P6（默认加载）
    max_workers=50,
)
```

### 示例 2：生成 + 固定/均分/兜底

```python
generate_queries_concurrent(
    tools_path="data/tools.json",
    queries_per_tool=50,
    gen_mode_config={
        "P1": {"count": {10}},             # 固定 10 条
        "P2": {"count": {0}},              # 均分剩余 40 条
        "P3": {"count": {-1}},             # 随机兜底
    },
    output_jsonl_path="output/result.jsonl",
)
```

### 示例 3：模型权重分配

```python
generate_queries_concurrent(
    tools_path="data/tools.json",
    queries_per_tool=30,
    gen_mode_config={
        "P1": {"model": {"Qwen-3.5plus": 2, "doubao": 1}},  # 2:1 权重
    },
    output_jsonl_path="output/result.jsonl",
)
```

### 示例 4：改写百分比 + 兜底

```python
generate_queries_concurrent(
    tools_path="data/tools.xlsx",
    queries_per_tool=50,
    output_jsonl_path="output/result.jsonl",
    gen_mode_config={"P1": {}},
    rewrite_mode_config={
        "P5": {"count": {30}},             # 30% 走 P5
        "P6": {"count": {-1}},             # 剩余兜底走 P6
    },
    first_stage_ratio=0.8,                 # 选取 80% 生成数据做改写
    max_workers=50,
)
```

### 示例 5：外部数据源 + 生成

```python
generate_queries_concurrent(
    tools_path="data/tools.xlsx",
    queries_per_tool=50,
    output_jsonl_path="output/result.jsonl",
    gen_mode_config={"P1": {}, "P2": {}},
    rewrite_mode_config={"P5": {}, "P6": {}},
    need_rewrite_path="data/external.jsonl",
    first_stage_ratio=0.5,
    max_workers=50,
)
```

### 示例 6：纯改写模式（跳过生成）

```python
generate_queries_concurrent(
    tools_path="data/tools.json",
    queries_per_tool=0,
    output_jsonl_path="output/result.jsonl",
    gen_mode_config={"P1": {}},            # 不会执行，但需合法
    rewrite_mode_config={"P5": {}, "P6": {}},
    data_mode="rewrite",                   # 跳过生成阶段
    need_rewrite_path="data/external.jsonl",  # 必填
    rewrite_batch_size=5,
)
```

### 示例 7：跳过示例改写（P4）

```python
generate_queries_concurrent(
    tools_path="data/tools.json",
    queries_per_tool=50,
    output_jsonl_path="output/result.jsonl",
    gen_mode_config={"P1": {}, "P2": {}},
    rewrite_mode_config={"P5": {}, "P6": {}},
    example_rewrite_mode_config={"P4": {"count": {0}}},  # P4 不参与
    max_workers=50,
)
```

### 示例 8：工具过滤

```python
generate_queries_concurrent(
    tools_path="data/tools.json",
    queries_per_tool=30,
    output_jsonl_path="output/result.jsonl",
    gen_mode_config={
        "P1": {"tools": ["weather_query"]},            # P1 只用 weather_query
        "P2": {"tools": ["calculator", "translator"]},  # P2 用这两个
    },
    global_tools=["weather_query", "calculator"],       # 其他模式只用这两个
)
```

### 示例 9：多轮改写防重复

```python
generate_queries_concurrent(
    tools_path="data/tools.json",
    queries_per_tool=50,
    output_jsonl_path="output/result.jsonl",
    gen_mode_config={"P1": {}},
    rewrite_mode_config={"P5": {}},
    rewrite_queries_per_query=50,   # 每条原始 query 改写出 50 条
    rewrite_batch_size=5,           # 每轮 LLM 请求 5 条 → 约 10 轮
    windows=50,                     # 历史窗口覆盖所有已生成 query，防重复
    max_workers=50,
)
```
