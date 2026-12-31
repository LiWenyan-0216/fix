# 项目：MERIT-Rank —— 基于多视角推理与渐进式强化学习的文本重排序

**2026.03 — 2026.09**

荣耀终端 | 大模型算法工程师 | 核心实验负责人、论文第三作者

论文：Think Thrice Before Reranking: Multi-perspective Evidence and Reasoning Integration for Text Reranking（AAAI 2027 录用，Poster）
https://arxiv.org/abs/2609.20131

技术栈：Qwen2.5/Qwen3 系列（4B/7B/8B/14B/32B）、SFT、GRPO 强化学习、DeepSeek-R1（数据合成）、ms-swift

项目背景：现有大模型推理式重排序方法主要依赖单一推理轨迹，导致排序结果容易受到错误推理的影响，且难以充分建模语义匹配、用户意图及文本证据等多维相关性信号。为提升复杂检索场景下的排序精度与泛化能力，探索多视角协同推理与渐进式强化学习方法，并通过多规模模型训练、对比实验及消融实验，评估其有效性与推理效率。



个人职责：
1. 

## 一、项目背景

基于推理的 listwise 重排已成为文本重排的主流范式，但现有方法依赖**单条推理轨迹**：推理链一旦中途出错，错误会沿自回归传播到最终排序；且单条轨迹只能覆盖 query–doc 相关性的部分信号（语义匹配、意图满足、证据支撑），无法全面建模多面相关性。

## 二、方案与个人职责

1. **多轨迹推理空间（MTRS）**：参与设计「语义对齐 / 意图满足 / 证据支撑」三个互补视角，让同一模型生成多条互补推理轨迹，缓解单轨迹误差传播与视角单一问题。
2. **多轨迹联合重排器**：将多视角推理与排序聚合统一到**单个模型**内联合建模（避免传统 ensemble 的多模型开销），先生成各视角的推理+中间排序，再综合出最终排序。
3. **PRPO 渐进式排序策略优化**：设计「SFT → 阶段一 GRPO → 阶段二 GRPO」的课程式训练框架，先建立稳定推理格式，再逐步引入排序策略优化。
4. **数据合成与评测**：基于 DeepSeek-R1 生成多视角推理数据，经「推理校验 + 排序校验」双路过滤，构建 21,032 条训练数据（10k SFT + 11k RL）；完成 SFT、GRPO、评测与消融实验。

## 三、项目成果

1. **效果**：在 BRIGHT 评测集上，**4B 模型 NDCG@10 达 36.6，超过 ReasonRank-7B（35.7）和 ERANK-32B（32.8）**；7B 达 37.1，32B 达 40.3；TREC / BEIR 上 7B 达 74.1 / 56.4。
2. **效率**：仅用 3 个滑窗即达 35.81，对标 ReasonRank 9 个滑窗的 35.74，**推理 token 与延迟显著更低**。
3. **发表**：论文第三作者，实验（数据合成、SFT、GRPO、评测、消融）均由本人完成，发表于 arXiv（2609.20131）。


LiWenyan-0216/fix/miti-rank/项目/data/reasonrank_sft-data.json 是 reasonrank的原始数据，输出是 <think></think> <answer></answer>，6778条

LiWenyan-0216/fix/miti-rank/项目/data/reasonrank_sft_train_混淆20负例_260309_V1.jsonl 这个是将 reasonrank 的输出结构套用到我们的业务上 61715 条

LiWenyan-0216/fix/miti-rank/项目/data/reasonrank_sft_train_混淆20负例_260309_sys_V1.jsonl
LiWenyan-0216/fix/miti-rank/项目/data/reasonrank_sft_train_混淆20负例_260309_V1.jsonl 区别就是 提示词有一点点不一样


LiWenyan-0216/fix/miti-rank/项目/data/training_data_all_trans_multi_thinks_sft_260324.jsonl 扩展出了 多个推理轨迹但是这个推理轨迹是给到模型输入，而不是模型输出，而且输出中think只输出OK,相当于模型输出不输出think，这个是中间摸索阶段的模式最后没有采用这种模式，另一个轨迹是豆包生成的，13549 条

LiWenyan-0216/fix/miti-rank/项目/data/training_data_all_trans_multi_thinks_sft_260325.json 和training_data_all_trans_multi_thinks_sft_260324.jsonl 结构一致，区别就是轨迹不同，13549 条

LiWenyan-0216/fix/miti-rank/项目/data/training_data_all_13k_sft_260325.json 格式和 reasonrank_sft-data.json 一样，输出是 <think></think> <answer></answer>，是想把 rl 的数据也先sft一遍，13549 条

LiWenyan-0216/fix/miti-rank/项目/data/reasonrank_sft-data_p1_DeepSeek_V3_final.json
LiWenyan-0216/fix/miti-rank/项目/data/reasonrank_sft-data_p2_DeepSeek_V3_final.json ，分别按照两种思维方式生的思维链，单推理轨迹，6778 条

LiWenyan-0216/fix/miti-rank/项目/data/reasonrank_sft-data_multi_thinks_sft_260401.json 结合DS的p1p2生成的多推理轨迹输入进模型，6778 条


LiWenyan-0216/fix/miti-rank/项目/data/reasonrank_sft-data_7B_8B_DS_multi_thinks_sft_260401.json  多视角轨迹是 7B 8B 生成的，6778 条

2715+6778=9493-20(放到rl的val了是不是)

LiWenyan-0216/fix/miti-rank/项目/data/train_tfrank_p1p2_multi_thinks_sft_260407.json p1p2提示词 输入多轨迹，9473 条，6k+3k 另外3k是从tfrank抽取的就是那个 msmarco


LiWenyan-0216/fix/miti-rank/项目/data/reasonrank_sft_data_multi_thinks_final_think_DS_260410_sft.json 输入多视角但是输出有think了 ，6778 条

LiWenyan-0216/fix/miti-rank/项目/data/reasonrank_tfrank_multi_thinks_final_think_DS_260410_sft.json 输入多视角但是输出有think了 ，9473 条


LiWenyan-0216/fix/miti-rank/项目/data/reasonrank_sft_multi_perspective_thinks_260413.json 最终多视角输出，6778 条


LiWenyan-0216/fix/miti-rank/项目/data/reasonrank_tfrank_sft_multi_perspective_thinks_260413.json 最终多视角输出，9473 条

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