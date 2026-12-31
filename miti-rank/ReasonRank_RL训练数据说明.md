# ReasonRank RL 训练数据说明（train / val parquet）

> 用于 MERIT-Rank 的 RL（GRPO / P-GRPO）阶段，verl 可直接读取的 parquet 格式。
> 数据版本：2026-04-28（文件名含 `260428` / `260417`）。

---

## 一、文件与条数

```
/opt/nas/p/liwenyan/0_ReasonRank/data/260428/train_merged_15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt.parquet
/opt/nas/p/liwenyan/0_ReasonRank/data/260428/val_p1p2_multi_perspective_thinks_rl_fixed_260417_lwycheck0428_v1_ranking_mpt.parquet
```

| 文件 | 条数 | 大小 | 列数 |
|---|---|---|---|
| **train** | **15,761** | 79 MB | 17 |
| **val** | **50** | 420 KB | 16（少 `dialog_id`） |

---

## 二、字段定义

| 字段 | 类型 | 含义 |
|---|---|---|
| `prompt` | list[dict] | 2 条消息：`{"role":"system"}` + `{"role":"user"}` |
| `label` | str | 标准排序，形如 `[16] > [20] > [1] > ...`（括号内是候选**序号**，1~20） |
| `initial_list` | list[str] | 初始召回文档的**真实 id**，共 20 个 |
| `final_list` | list[str] | 重排后的文档 id |
| `relevant_docids` | list[str] | 相关文档的真实 id |
| `dataset` | str | 来源数据集名 |
| `data_source` | str | 固定 `ranking_multi_perspective_thinks` |
| `ability` | str | 同 `data_source` |
| `reward_model` | dict | `{"ground_truth": 排序字符串, "style": "rule"}` |
| `extra_info` | dict | `initial_list / final_list / relevant_docids / split / index` |
| `dialog_id` | float | 序号（1.0 起，仅 train 有） |

> ⚠️ **`label` 与 `relevant_docids` 的对应关系**：`label` 里是序号，第 N 位对应 `initial_list[N-1]`。
> 例：`label` 第 16 位 → `initial_list[15] = "3750242"` → 就是 `relevant_docids` 里的那个 id。

---

## 三、train 第 1 条（真实数据，prompt 内容已截断）

```json
{
  "prompt": [
    {
      "role": "system",
      "content": "You are RankLLM, an intelligent assistant that ranks passages by their relevance to a given query. You are given:  - a query,  - a list of passages. Your task is to generate multiple perspectives of analysis for the passages, integrate them, and produce the most reliable ranking of the passages.\n\nInternal steps you should follow:\n  1. Understand the query and infer the user's underlying information need.\n  2. Read all passages and assess how each relates to the query.\n  3. Generate multiple perspectives of analysis for each passage, considering aspects like query intent, topic relevance, and information coverage.\n  4. Integrate these perspectives and form your own final reasoning for ranking the passages.\n  5. Based on this internal reasoning, rank all passages from most to least relevant.\n\nOutput format requirement (must strictly follow):\n  1. <multi_perspective_analysis>perspective A + perspective B</multi_perspective_analysis>\n  2.  thinking ... So final order: [id] > [id] > ... </think>\n  3. <answer>[id] > [id] > ...</answer>\n...（中间省略）...\nExample format:\n<multi_perspective_analysis>\nPerspective A: This is the first multi-perspective analysis.\nPerspective B: This is the second multi-perspective analysis.\n</multi_perspective_analysis>\n\nDetailed reasoning process integrating Perspective A and B... So final order: [3] > [7] > [1] > [12]\n<answer>[3] > [7] > [1] > [12] > ...</answer>"
    },
    {
      "role": "user",
      "content": "I will provide a search query and 20 passages. Each passage is labeled with a numeric identifier 1–20.\n\nSearch query: where is a elephant habitat.\nPassages:[1] Elephant Habitat. 1  Elephants make home in a variety of habitats including tropical and subtropical zones. 2  Their habitat ranges from dry deciduous forests, savannas (such as mixed woodland and grassland mosaics), semi-deserts, and evergreen rainforests...\n[2] Elephant Natural Habitat. Elephants are able to survive in a variety of different locations be\n…（中间省略 18 篇）…\n...3) An <answer>...</answer> section containing only one line with the final ranking of all 20 passages in descending order of relevance."
    }
  ],
  "label": "[16] > [20] > [1] > [8] > [19] > [11] > [10] > [12] > [5] > [7] > [9] > [2] > [4] > [6] > [13] > [3] > [14] > [15] > [17] > [18]",
  "initial_list": [
    "5808333", "5808327", "1621013", "4744575", "2613513",
    "3750241", "6301344", "6301348", "3957162", "3750246",
    "6301346", "5808329", "764768", "1621012", "5808331",
    "3750242", "5808330", "5643469", "6301340", "764771"
  ],
  "final_list": [
    "3750242", "764771", "5808333", "6301348", "6301340",
    "6301346", "3750246", "5808329", "2613513", "6301344",
    "3957162", "5808327", "4744575", "3750241", "764768",
    "1621013", "1621012", "5808331", "5808330", "5643469"
  ],
  "relevant_docids": ["3750242"],
  "dataset": "msmarco",
  "data_source": "ranking_multi_perspective_thinks",
  "ability": "ranking_multi_perspective_thinks",
  "reward_model": {
    "ground_truth": "[16] > [20] > [1] > [8] > [19] > [11] > [10] > [12] > [5] > [7] > [9] > [2] > [4] > [6] > [13] > [3] > [14] > [15] > [17] > [18]",
    "style": "rule"
  },
  "extra_info": {
    "final_list": ["3750242", "764771", "5808333", "6301348", "6301340", "6301346", "3750246", "5808329", "2613513", "6301344", "3957162", "5808327", "4744575", "3750241", "764768", "1621013", "1621012", "5808331", "5808330", "5643469"],
    "index": 0,
    "initial_list": ["5808333", "5808327", "1621013", "4744575", "2613513", "3750241", "6301344", "6301348", "3957162", "3750246", "6301346", "5808329", "764768", "1621012", "5808331", "3750242", "5808330", "5643469", "6301340", "764771"],
    "relevant_docids": ["3750242"],
    "split": "train"
  },
  "dialog_id": 1.0
}
```

**这条样本的解读**：
- query = `where is a elephant habitat.`，20 篇候选
- 唯一相关文档 `3750242`，在 `initial_list` 里排第 16 位
- `label` 首位是 `[16]` → 正是这个相关文档，即"应排第一"
- `final_list` 首位也是 `3750242`，说明重排后已把它提到第一

---

## 四、val 第 1 条（真实数据，prompt 内容已截断）

```json
{
  "prompt": [
    {
      "role": "system",
      "content": "You are RankLLM, an intelligent assistant that ranks passages by their relevance to a given query. ...\n（与 train 完全相同的格式要求）...\nExample format:\n<multi_perspective_analysis>\nPerspective A: ...\nPerspective B: ...\n</multi_perspective_analysis>\n\nDetailed reasoning process... So final order: [3] > [7] > [1] > [12]\n<answer>[3] > [7] > [1] > [12] > ...</answer>"
    },
    {
      "role": "user",
      "content": "I will provide a search query and 20 passages. Each passage is labeled with a numeric identifier 1–20.\n\nSearch query: Rationalize the denominator of $\\frac{5}{2+\\sqrt{6}}$. The answer can be written as $\\frac{A\\sqrt{B}+C}{D}$, where $A$, $B$, $C$, and $D$ are integers, $D$ is positive, and $B$ is not divisible by the square of any prime. If the greatest common divisor of $A$, $C$, and $D$ is 1, find $A+B+C+D$..\nPassages:[1] \\section{Roots of Quadratic with Rational Coefficients of form r plus s Root 2}\nTags: Quadratic Equations\n\n\\begin{theorem}\nConsider the quadratic equation:\n:$(1): \\quad a^2 x + b x + c = 0$\nwhere $a, b, c$ are rational.\n…（中间省略 19 篇）…\n3) An <answer>...</answer> section containing only one line with the final ranking of all 20 passages in descending order of relevance."
    }
  ],
  "label": "[9] > [1] > [14] > [12] > [5] > [20] > [3] > [6] > [7] > [4] > [10] > [13] > [15] > [17] > [19] > [2] > [18] > [8] > [11] > [16]",
  "initial_list": [
    "20773", "21235", "17951", "15904", "13999",
    "15990", "22282", "20158", "1674", "21236",
    "22234", "17653", "14747", "23582", "17050",
    "20205", "22223", "21850", "21554", "15576"
  ],
  "final_list": [
    "1674", "20773", "23582", "17653", "13999",
    "15576", "17951", "15990", "22282", "15904",
    "21236", "14747", "17050", "22223", "21554",
    "21235", "21850", "20158", "22234", "20205"
  ],
  "relevant_docids": ["20773", "1674"],
  "dataset": "math-theorem",
  "data_source": "ranking_multi_perspective_thinks",
  "ability": "ranking_multi_perspective_thinks",
  "reward_model": {
    "ground_truth": "[9] > [1] > [14] > [12] > [5] > [20] > [3] > [6] > [7] > [4] > [10] > [13] > [15] > [17] > [19] > [2] > [18] > [8] > [11] > [16]",
    "style": "rule"
  },
  "extra_info": {
    "final_list": ["1674", "20773", "23582", "17653", "13999", "15576", "17951", "15990", "22282", "15904", "21236", "14747", "17050", "22223", "21554", "21235", "21850", "20158", "22234", "20205"],
    "index": 0,
    "initial_list": ["20773", "21235", "17951", "15904", "13999", "15990", "22282", "20158", "1674", "21236", "22234", "17653", "14747", "23582", "17050", "20205", "22223", "21850", "21554", "15576"],
    "relevant_docids": ["20773", "1674"],
    "split": "train"
  }
}
```

**这条样本的解读**：
- query 是一道**数学定理题**（分母有理化求 A+B+C+D）
- **2 篇相关文档**：`20773`（initial 第 1 位）和 `1674`（initial 第 9 位）
- `label` 首位 `[9]` → 先排 `1674`（把原本第 9 位的提到第一），第二 `[1]` → 再排 `20773`
- 这是**多相关文档**的典型样本：排序要同时兼顾两篇

---

## 五、train 数据集分布（15,761 条）

| dataset | 条数 |
|---|---|
| TREC-DL-TOP100 | 6,301 |
| LWY_260330 | 2,739 |
| msmarco | 1,546 |
| stackoverflow | 870 |
| biology | 866 |
| math-qa | 863 |
| leetcode | 816 |
| math-theorem | 786 |
| economics | 393 |
| earth_science | 283 |
| robotics | 225 |
| sustainable_living | 73 |

**统计特征**：
- 候选文档数：最少 1 / 中位 20 / 最多 20
- 相关文档数：最少 **0** / 中位 3 / 最多 20

> 有 `relevant_docids` 为空的样本（`label` 仍给出排序），计算奖励时需特殊处理。

---

## 六、val 特征

- **50 条全部来自 `math-theorem`**（单域，不代表全量泛化）
- `extra_info.split` 写的是 `"train"`（复制过来未改），但文件本身是验证集

---

## 七、与 SFT 数据的区别

| | SFT 数据（`.json`） | RL 数据（`.parquet`，本文档） |
|---|---|---|
| 字段 | `system / instruction / output` | `prompt / label / initial_list / final_list / relevant_docids / reward_model` |
| `output` / `label` | 完整推理链（多视角 + 综合 + 排序） | **只有标准排序**，推理由模型自己生成 |
| 消费方 | LLaMA-Factory | verl（GRPO / PPO） |
| 奖励 | 无（监督学习） | `reward_model.style = "rule"`，按 NDCG / RBO 计算 |
