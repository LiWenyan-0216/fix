# Qwen3.5-35B-A3B 全量微调训练脚本参数说明

## 一、环境配置

| 变量/配置 | 值 | 说明 |
|---|---|---|
| SWANLAB_API_HOST | http://10.69.16.45:8000/api | SwanLab 实验追踪服务地址 |
| SWANLAB_WEB_HOST | http://10.69.16.45:8000 | SwanLab Web 界面地址 |
| SWANLAB_API_KEY | XW6TNDRdVsuOdxxWJHtfx | SwanLab API 密钥 |
| CUDA_PATH | /opt/nas/s/clk/cuda-12.2 | CUDA 安装路径 |
| CUDNN_ROOT | conda 环境内 nvidia/cudnn | cuDNN 库路径 |
| WORKDIR | /opt/nas/s/clk/ms-swift-4.1.2 | ms-swift 框架工作目录 |

## 二、模型与数据

| 变量/配置 | 值 | 说明 |
|---|---|---|
| MODELPATH | /opt/tools/resource/easy_model/model/Qwen3.5-35B-A3B | 基座模型路径 |
| DATAPATH | /opt/nas/p/liwenyan/0_smart_home_assistant/data/20260723_v1/train_dataset_tool_call.jsonl | 训练数据集路径 |
| OUTPUTDIR | /opt/nas/p/liwenyan/0_smart_home_assistant/output_models/smart_home_assistant_agent_260724_V1 | 模型输出目录 |
| project_name | smart_home_assistant_agent | SwanLab 项目名 |
| exp_name | smart_home_assistant_agent_260724_V1 | SwanLab 实验名 |

### 训练数据集

| 序号 | 文件 | 说明 |
|---|---|---|
| 1 | train_dataset_tool_call.jsonl | HA 设备控制训练集（assistant content 已包裹 `

## 三、分布式配置

| 配置 | 值 | 说明 |
|---|---|---|
| hoststr | agent-life-agent-new-1 slots=8, agent-life-agent-new-3 slots=8 | 2 台机器，每台 8 张 GPU |
| 总 GPU 数 | **16 张** | 2 节点 x 8 卡 |
| master_port | 6877 | 主节点通信端口 |
| torchrun 参数 | `--nproc_per_node=$nproc_per_node --nnodes=$nnodes --node_rank=$node_rank --master_addr=$master_addr` | 由 attrun 自动注入 |

### NCCL 通信优化

| 参数 | 值 | 说明 |
|---|---|---|
| NCCL_IB_TIMEOUT | 22 | InfiniBand 超时时间（指数级，2^22 us ≈ 4s） |
| NCCL_IB_TC | 160 | IB Traffic Class，值越大优先级越低 |
| NCCL_NET_GDR_LEVEL | 2 | GPUDirect RDMA 级别，2 = 启用 |
| NCCL_ALGO | Ring | 集合通信算法，Ring 适合跨节点 |
| NCCL_P2P_DISABLE | 0 | 不禁用 P2P |
| NCCL_P2P_LEVEL | NVL | P2P 使用 NVLink |

## 四、训练参数

| 参数 | 值 | 说明 |
|---|---|---|
| --model | $MODELPATH | 基座模型路径 |
| --tuner_type | **full** | **全量微调**（非 LoRA） |
| --loss_scale | **last_round+hermes** | loss 计算策略：仅对最后一轮 + hermes 格式计算 loss |
| --dataset | $DATAPATH | 训练数据路径 |
| --load_from_cache_file | true | 使用缓存的数据文件，加速加载 |
| --agent_template | qwen3_5 | Agent 模板类型，匹配 Qwen3.5 格式 |
| --torch_dtype | bfloat16 | 训练精度，bf16 |

## 五、并行策略

| 参数 | 值 | 说明 |
|---|---|---|
| --pipeline_model_parallel_size | **2** | 流水线并行度 = 2，模型按层切分到 2 组 GPU |
| --expert_model_parallel_size | **8** | MoE 专家并行度 = 8，专家分布在 8 张卡上 |
| --sequence_parallel | true | 序列并行，降低激活显存 |

### 并行拓扑（16 卡）

```
节点1 (8卡)          节点2 (8卡)
┌──────────┐        ┌──────────┐
│ PP=0     │        │ PP=1     │
│ EP=0~7   │◄──────►│ EP=0~7   │
│ (8卡)    │  IB    │ (8卡)    │
└──────────┘        └──────────┘

PP = Pipeline Parallel (流水线并行, 切层)
EP = Expert Parallel (专家并行, 切MoE专家)
```

## 六、MoE 优化

| 参数 | 值 | 说明 |
|---|---|---|
| --moe_permute_fusion | true | 融合 permute 操作，减少 kernel 启动开销 |
| --moe_grouped_gemm | true | 使用 grouped GEMM 加速专家计算 |
| --moe_shared_expert_overlap | true | 共享专家与路由专家计算重叠 |
| --moe_aux_loss_coeff | 1e-6 | 辅助损失系数，控制专家负载均衡 |

## 七、Batch Size 与训练轮数

| 参数 | 值 | 说明 |
|---|---|---|
| --micro_batch_size | **2** | 每张 GPU 每次处理 2 条样本 |
| --global_batch_size | **64** | 全局 batch size = 64 |
| --num_train_epochs | **6** | 训练 6 个 epoch |

> 有效梯度累积步数 = global_batch_size / (micro_batch_size x 总GPU数) = 64 / (2 x 16) = 2

## 八、显存优化

| 参数 | 值 | 说明 |
|---|---|---|
| --recompute_granularity | full | 全量激活重计算 |
| --recompute_method | uniform | 均匀重计算策略 |
| --recompute_num_layers | 1 | 每 1 层做一次重计算 |
| --packing | false | 不做序列 packing |
| --max_length | 16384 | 最大序列长度 16K tokens |
| PYTORCH_CUDA_ALLOC_CONF | expandable_segments:True | 允许 CUDA 内存分配器扩展段，减少碎片 |

## 九、优化器与学习率

| 参数 | 值 | 说明 |
|---|---|---|
| --lr | **1e-5** | 初始学习率 |
| --lr_warmup_fraction | 0.05 | 前 5% 步数做 warmup |
| --min_lr | 1e-6 | 最小学习率（衰减到此值） |
| --cross_entropy_loss_fusion | true | 交叉熵 loss 融合计算，加速 |

## 十、保存与评估

| 参数 | 值 | 说明 |
|---|---|---|
| --save_strategy | epoch | 每个 epoch 保存一次 |
| --save_safetensors | true | 使用 safetensors 格式保存 |
| --no_save_optim | true | 不保存优化器状态，节省磁盘 |
| --no_save_rng | true | 不保存 RNG 状态，节省磁盘 |

## 十一、其他

| 参数 | 值 | 说明 |
|---|---|---|
| --add_non_thinking_prefix | true | 为非 thinking 内容添加前缀 |
| --dataloader_num_workers | 8 | 数据加载线程数 |
| --dataset_num_proc | 8 | 数据处理进程数 |
| --attention_backend | flash | 使用 Flash Attention |
| --report_to | swanlab | 实验追踪上报到 SwanLab |

## 十二、关键设计总结

| 维度 | 选择 |
|---|---|
| 微调方式 | 全量微调 (full) |
| 并行策略 | 流水线并行(PP=2) + 专家并行(EP=8) |
| 硬件规模 | 2 节点 x 8 卡 = 16 GPU |
| 训练精度 | bfloat16 |
| Loss 策略 | last_round + hermes（只对关键轮次计算 loss） |
| 显存策略 | 激活重计算 + Flash Attention + 序列并行 |
| 数据规模 | 4 份数据集混合 |
| 训练轮数 | 6 epochs |
| 全局 Batch Size | 64 |
