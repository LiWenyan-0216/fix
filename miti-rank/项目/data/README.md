# 单条示例说明

本目录下每个文件只保留**原始数据集的第 1 条样本**，用于快速查看数据格式，不用于训练。

## 原始数据（同级目录 `../`）

| 文件 | 原始条数 | 格式 |
|---|---|---|
| reasonrank_sft-data.json | 6,778 | JSON 数组 |
| reasonrank_sft-data_7B_8B_DS_multi_thinks_sft_260401.json | 6,778 | JSON 数组 |
| reasonrank_sft-data_multi_thinks_sft_260401.json | 6,778 | JSON 数组 |
| reasonrank_sft-data_p1_DeepSeek_V3_final.json | 6,778 | JSON 数组 |
| reasonrank_sft-data_p2_DeepSeek_V3_final.json | 6,778 | JSON 数组 |
| reasonrank_sft_data_multi_thinks_final_think_DS_260410_sft.json | 6,778 | JSON 数组 |
| reasonrank_sft_multi_perspective_thinks_260413.json | 6,778 | JSON 数组 |
| reasonrank_sft_train_混淆20负例_260309_V1.jsonl | 61,715 | JSONL |
| reasonrank_sft_train_混淆20负例_260309_sys_V1.jsonl | 61,715 | JSONL |
| reasonrank_tfrank_multi_thinks_final_think_DS_260410_sft.json | 9,489 | JSON 数组 |
| reasonrank_tfrank_sft_multi_perspective_thinks_260413.json | 9,480 | JSON 数组 |
| train_tfrank_p1p2_multi_thinks_sft_260407.json | 9,473 | JSON 数组 |
| training_data_all_13k_sft_260325.json | 13,549 | JSON 数组 |
| training_data_all_trans_multi_thinks_sft_260324.jsonl | 13,549 | JSONL |
| training_data_all_trans_multi_thinks_sft_260325.json | 13,549 | JSON 数组 |

## 统一字段

每条记录都是 LLM 训练样本格式：

```json
{
  "system": "…",       // 系统提示词
  "instruction": "…",  // 输入（query + 候选文档）
  "output": "…"        // 输出（多视角推理 + 排序结果）
}
```

对应 `LLaMA-Factory/data/dataset_info.json` 里的列映射：

```json
"columns": {"prompt": "instruction", "response": "output", "system": "system"}
```
