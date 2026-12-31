# rerank 四个目录说明

这四个目录是**同一套「重排推理」代码的四个版本**，每个目录里都是 6 个文件：
`api_keys.py`、`rank_gpt.py`、`rank_listwise_os_llm.py`、`rankllm.py`、`reranker.py`、`__init__.py`。

它们是评估脚本 `run_rank_llm*.py` 的**底层重排实现**（负责「给定 query + 文档列表 → 调模型 → 解析排序结果」）。

---

## 一、四个目录的关系（按时间演进）

| 目录 | 时间 | 定位 | 被谁 import |
|---|---|---|---|
| `rerank` | 最早 | ReasonRank 官方原版 | `run_rank_llm.py`、`run_rank_llm_batch_datas.py` |
| `rerank_lwy` | 03-10 | **你的版本**（加了 LWY 自定义 prompt 模式） | （早期实验用） |
| `rerank_llj` | 03-18 | 同事（llj）的版本 | `run_rank_llm_llj.py` |
| `rerank_merged_eval` | 04-13 | **最终评测版**（合并了 answer 系列 prompt） | `run_rank_llm_merged_eval.py` |

---

## 二、每个目录的差异

### 1. `rerank`（ReasonRank 原版）

- 基础实现，`PromptMode` 枚举里只有原版的几个模式：
  ```
  RANK_GPT、RANK_GPT_qwen3、RANK_GPT_reasoning 等
  ```
- 是「起点」，后面三个目录都是从这里 fork 出来的。

### 2. `rerank_lwy`（你的版本，03-10）

- 在 `rankllm.py` 的 `PromptMode` 里**新增了两个自定义模式**：
  ```python
  RANK_GPT_LWY = "rank_GPT_LWY"
  RANK_GPT_LWY_SELF = "rank_GPT_LWY_SELF"
  ```
- 在解析逻辑里也加入了这两个模式的响应解析分支。
- **这是你最早的自定义实验**——针对自己的业务/数据设计了新的 prompt 模式。

### 3. `rerank_llj`（同事版本，03-18）

- 相比 `rerank_lwy`，**去掉了** `RANK_GPT_LWY`、`RANK_GPT_LWY_SELF`（这两个是你的）。
- 基本是「回退到原版 + 同事自己的调整」。

### 4. `rerank_merged_eval`（最终评测版，04-13）

- **论文最终评测用的版本**。
- 相比 `rerank_lwy`：
  - `from data import` 改成了 `from data_merged_eval import`（换数据模块）
  - 去掉了 `RANK_GPT_LWY`、`RANK_GPT_LWY_SELF`
  - **新增了「answer」系列 prompt 模式**（对应论文「推理 + 最终答案」的输出格式）：
    ```python
    RANK_GPT_reasoning_answer
    RANK_GPT_qwen3_answer
    RANK_GPT_reasoning_answer_v2
    RANK_GPT_reasoning_answer_v3
    ```
  - 加了 `RANK_GPT_qwen3_answer` / `reasoning_answer` 的解析逻辑（260319，LWY 标注）

---

## 三、它们是怎么「起作用」的（调用链）

```
评估 shell（0_run_rank_llm_lsh_bright_batch_datas*.sh）
   │
   ▼ 调用
run_rank_llm_batch_datas.py（或 _merged_eval.py）
   │  import
   ▼
rerank_merged_eval/（或 rerank/rerank_llj）
   ├── rankllm.py               # PromptMode 枚举 + 排序结果解析
   ├── rank_listwise_os_llm.py  # listwise 重排逻辑
   ├── rank_gpt.py              # GPT 调用封装
   ├── reranker.py              # Reranker 抽象
   └── api_keys.py              # API key
```

**核心在 `rankllm.py`**：
1. 根据 `PromptMode` 选择用哪个 prompt 模板（listwise_prompt_r1_*.toml）
2. 调用 LLM 得到响应
3. 解析响应里的 `<answer>` 排序结果

所以「用了哪个 rerank 目录」，决定了**模型输出格式怎么解析、prompt 怎么选**。

---

## 四、论文用的是哪个

**论文最终评测用的是 `rerank_merged_eval`**，对应评估脚本 `run_rank_llm_merged_eval.py`。

原因：它有 `_answer` 系列 prompt 模式，支持论文里「多视角推理 + 最终排序」的输出格式（`<multi_perspective_analysis>...</multi_perspective_analysis><answer>...</answer>`）。

---

## 五、一句话总结

```
rerank         = ReasonRank 原版（起点）
rerank_lwy     = 你 fork 的版本（加了 LWY 自定义模式，早期实验）
rerank_llj     = 同事 fork 的版本（去掉你的模式）
rerank_merged_eval = 最终版（合并 answer 系列，论文评测用）
```

**你改的核心在 `rerank_lwy`（加了 LWY 模式）和 `rerank_merged_eval`（加了 answer 系列解析，260319 标注）。**
