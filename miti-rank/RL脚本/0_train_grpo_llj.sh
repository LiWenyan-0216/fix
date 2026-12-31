set -x
export VLLM_ATTENTION_BACKEND=XFORMERS
export HYDRA_FULL_ERROR=1
workspace_dir=$(grep "WORKSPACE_DIR" ../config.py | cut -d "'" -f 2)
project_dir=$(grep "PROJECT_DIR" ../config.py | cut -d "'" -f 2)

# ,'wandb'
# data.train_batch_size=16 \
# trainer.n_gpus_per_node=8 \

LOG_DIR="/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260313_ZH" # 从 trainer.default_local_dir 获取
EXPERIMENT_NAME="grpo" # 从 trainer.experiment_name 获取
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
log_file="${LOG_DIR}/training_${EXPERIMENT_NAME}_${TIMESTAMP}.log"

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=/opt/nas/p/liwenyan/0_ReasonRank/data/reasonrank_data_rl/train.parquet \
    data.val_files=/opt/nas/p/liwenyan/0_ReasonRank/data/reasonrank_data_rl/val.parquet \
    data.train_batch_size=16 \
    data.max_prompt_length=20480 \
    data.max_response_length=3072 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260309_ZH/Qwen3-8B-base-reasonrank_sft-data-lwy_20260309_190144/model/checkpoint-212 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=40 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.max_num_batched_tokens=23552 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=40 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name='reasonrank' \
    trainer.experiment_name='grpo' \
    trainer.default_local_dir=/opt/nas/p/liwenyan/0_ReasonRank/trained_models/lwy_20260313_ZH/Qwen3-8B-base-reasonrank_sft-data-lwy_20260309_190144_RL \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=250000 \
    trainer.test_freq=100 \
    trainer.total_epochs=1 $@ \
    2>&1 | tee ${log_file}




