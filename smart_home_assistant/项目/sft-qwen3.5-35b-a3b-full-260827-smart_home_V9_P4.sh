# !/bin/bash
set -euxo pipefail

export SWANLAB_API_HOST=http://10.69.16.45:8000/api
export SWANLAB_WEB_HOST=http://10.69.16.45:8000
export SWANLAB_API_KEY=XW6TNDRdVsuOdxxWJHtfx


export CUDA_PATH=/opt/nas/s/clk/cuda-12.2
export PATH=$CUDA_PATH/bin:$PATH
export CUDNN_ROOT=/opt/nas/p/conda/envs/llj_swift/lib/python3.12/site-packages/nvidia/cudnn
export CPLUS_INCLUDE_PATH=$CUDNN_ROOT/include:${CPLUS_INCLUDE_PATH:-}
export LIBRARY_PATH=$CUDNN_ROOT/lib:${LIBRARY_PATH:-}
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:$CUDNN_ROOT/lib:$LD_LIBRARY_PATH
timestamp=$(date +"%Y%m%d_%H%M%S")

WORKDIR=/opt/nas/s/clk/ms-swift-4.1.2
cd $WORKDIR

project_name=smart_home_assistant_agent_V9_P4
exp_name=smart_home_assistant_agent_V9_P4_260827
MODELPATH=/opt/tools/resource/easy_model/model/Qwen3.5-35B-A3B
DATAPATH="/opt/nas/p/liwenyan/0_smart_home_assistant/data/20260827/训练集合并/smart_home_train_dataset_260827_V8_P4.jsonl"

OUTPUTDIR=/opt/nas/s/cloud-llm/lwy/0_smart_home_assistant/260827/$exp_name
mkdir -p $OUTPUTDIR

# export MEGATRON_LM_PATH=/opt/nas/p/decision/life_domain/clk/ms-swift-main/examples/train/agent/slc/Megatron-LM
export MODELSCOPE_CACHE='/opt/nas/s/clk/MODELSCOPE'


export NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME
export NCCL_IB_GID_INDEX=$NCCL_IB_GID_INDEX
export NCCL_IB_HCA=$NCCL_IB_HCA
export NCCL_IB_DISABLE=$NCCL_IB_DISABLE

export NCCL_DEBUG=WARN
export TORCH_DISTRIBUTED_DEBUG=DETAIL

export NCCL_IB_TIMEOUT=22
export NCCL_IB_TC=160
export NCCL_NET_GDR_LEVEL=2
export NCCL_ALGO=Ring
export NCCL_P2P_DISABLE=0
export NCCL_P2P_LEVEL=NVL
num_train_epochs=3

hoststr="agent-phone2-agent-0 slots=8, agent-phone2-agent-1 slots=8"

# --loss_scale last_round+hermes 只对最后一轮的工具调用部分计算 loss

PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
attrun --hoststr="$hoststr" \
    torchrun --nproc_per_node=\$nproc_per_node \
    --nnodes=\$nnodes --node_rank=\$node_rank \
    --master_addr=\$master_addr \
    --master_port=6877 \
    swift/cli/_megatron/sft.py \
    --model $MODELPATH \
    --tuner_type full \
    --loss_scale last_round+hermes \
    --dataset $DATAPATH \
    --load_from_cache_file true \
    --split_dataset_ratio 0.01 \
    --agent_template qwen3_5 \
    --torch_dtype bfloat16 \
    --save_safetensors true \
    --add_non_thinking_prefix true \
    --pipeline_model_parallel_size 2 \
    --expert_model_parallel_size 8 \
    --moe_permute_fusion true \
    --moe_grouped_gemm true \
    --moe_shared_expert_overlap true \
    --moe_aux_loss_coeff 1e-6 \
    --micro_batch_size 1 \
    --global_batch_size 64 \
    --packing false \
    --finetune true \
    --freeze_llm false \
    --freeze_vit true \
    --freeze_aligner true \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --num_train_epochs ${num_train_epochs} \
    --cross_entropy_loss_fusion true \
    --lr 1e-5 \
    --lr_warmup_fraction 0.05 \
    --min_lr 1e-6 \
    --output_dir $OUTPUTDIR \
    --eval_steps 200 \
    --save_strategy epoch \
    --max_length 16384 \
    --dataloader_num_workers 8 \
    --dataset_num_proc 8 \
    --no_save_optim true \
    --no_save_rng true \
    --sequence_parallel true \
    --attention_backend flash \
    --report_to swanlab \
    --swanlab_project $project_name \
    --swanlab_exp_name $exp_name $@ 2>&1 | tee $OUTPUTDIR/${exp_name}_${timestamp}.log
