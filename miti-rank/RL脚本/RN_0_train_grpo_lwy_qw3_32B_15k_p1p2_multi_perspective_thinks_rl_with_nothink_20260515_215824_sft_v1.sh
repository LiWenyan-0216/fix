set -x
# export VLLM_ATTENTION_BACKEND=XFORMERS
export HYDRA_FULL_ERROR=1

# 定义 verl 的根目录
VERL_BASE_DIR="/opt/nas/p/liwenyan/0_ReasonRank_new/ReasonRank/verl"
# 使用 pushd 切换到 verl 根目录
# pushd 会将当前目录保存到目录堆栈，并切换到指定目录
# > /dev/null 用于抑制 pushd 和 popd 的输出
echo "Changing directory to: ${VERL_BASE_DIR}"
pushd "${VERL_BASE_DIR}" > /dev/null || { echo "Failed to change directory to ${VERL_BASE_DIR}"; exit 1; }
# bash /opt/nas/p/liwenyan/0_ReasonRank_new/ReasonRank/verl/0_train_grpo_lwy_qw3_32B_15k_p1p2_multi_perspective_thinks_rl_with_nothink_20260515_215824_sft_v1.sh

ROOT_DIR=/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models
RUN_DATE=$(date +"%Y%m%d")
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
# RUN_TAG=lwy_${RUN_DATE}_new_ZH
RUN_TAG=lwy_20260524_new_ZH

######################################修改部分#######################################
MODEL_NAME=Qwen3-32B-with_nothink_20260515_215824_742_sft-15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt_260522_2159
MODEL_PATH=/opt/nas/s/cloud-llm/lwy/reasonrank_new/trained_models/lwy_merged_20260518_ZH/Qwen3-32B-lora-6k_multi_perspective_thinks_sft_7epoch_nothink_20260515_215824_merged_20260518_155429/model/merge_20260518_155429/Qwen3-32B-lora-6k_multi_perspective_thinks_sft_7epoch_nothink_20260515_215824_merged_20260518_155429_ckpt742
save_freq=150
# trainer.remove_previous_ckpt_in_save ：是否删除存档目录中的先前检查点。默认值为 False。
remove_previous_ckpt_in_save=True
gpu_memory_utilization=0.6
train_files=/opt/nas/p/liwenyan/0_ReasonRank/data/260428/train_merged_15k_rl_p1p2_multi_perspective_thinks_fixed_lwycheck_260428_v1_ranking_mpt.parquet
val_files=/opt/nas/p/liwenyan/0_ReasonRank/data/260428/val_p1p2_multi_perspective_thinks_rl_fixed_260417_lwycheck0428_v1_ranking_mpt.parquet
actor_fsdp_config_param_offload=True
actor_fsdp_config_optimizer_offload=True
total_epochs=1
rollout_n=8
train_batch_size=16
test_freq=100
data_filter_overlong_prompts=True
data_truncation='error'
log_prob_micro_batch_size_per_gpu=2

#     +trainer.remove_previous_ckpt_in_save=${remove_previous_ckpt_in_save} \
#####################################################################################

BASE_DIR=${ROOT_DIR}/${RUN_TAG}/${MODEL_NAME}
LOG_DIR=${BASE_DIR}/log
mkdir -p "${LOG_DIR}"
log_file=${LOG_DIR}/${MODEL_NAME}_${TIMESTAMP}.log
MODEL_DIR=${BASE_DIR}/model
mkdir -p "${MODEL_DIR}"
EVAL_DIR=${BASE_DIR}/eval
mkdir -p "${EVAL_DIR}"


export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=${train_files} \
    data.val_files=${val_files} \
    data.train_batch_size=${train_batch_size} \
    data.max_prompt_length=20480 \
    data.max_response_length=3072 \
    data.filter_overlong_prompts=${data_filter_overlong_prompts} \
    data.truncation=${data_truncation} \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    actor_rollout_ref.model.use_shm=True \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.lora_alpha=32 \
    actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.actor.optim.lr=1e-5 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=8 \
    actor_rollout_ref.actor.fsdp_config.param_offload=${actor_fsdp_config_param_offload} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${actor_fsdp_config_optimizer_offload} \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${log_prob_micro_batch_size_per_gpu} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=8 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=${gpu_memory_utilization} \
    actor_rollout_ref.rollout.n=${rollout_n} \
    actor_rollout_ref.rollout.max_num_batched_tokens=23552 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${log_prob_micro_batch_size_per_gpu} \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name='reasonrank' \
    trainer.experiment_name='grpo' \
    trainer.default_local_dir=${MODEL_DIR} \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=${save_freq} \
    trainer.test_freq=${test_freq} \
    trainer.total_epochs=${total_epochs} \
    trainer.resume_mode=auto $@ \
    2>&1 | tee ${log_file}


# 使用 popd 返回到脚本最初执行的目录
echo "Returning to original directory."
popd > /dev/null

sleep 1d
