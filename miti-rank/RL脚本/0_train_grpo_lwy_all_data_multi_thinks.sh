set -x
export VLLM_ATTENTION_BACKEND=XFORMERS
export HYDRA_FULL_ERROR=1

# 定义 verl 的根目录
VERL_BASE_DIR="/opt/nas/p/liwenyan/0_ReasonRank/RensonRank/verl"
# 使用 pushd 切换到 verl 根目录
# pushd 会将当前目录保存到目录堆栈，并切换到指定目录
# > /dev/null 用于抑制 pushd 和 popd 的输出
echo "Changing directory to: ${VERL_BASE_DIR}"
pushd "${VERL_BASE_DIR}" > /dev/null || { echo "Failed to change directory to ${VERL_BASE_DIR}"; exit 1; }


ROOT_DIR=/opt/nas/p/liwenyan/0_ReasonRank/trained_models
RUN_DATE=$(date +"%Y%m%d")
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RUN_TAG=lwy_${RUN_DATE}_ZH

######################################修改部分#######################################
# ,'wandb'
MODEL_NAME=Qwen2.5-7B-Instruct-RL_WITHOUT_SFT-_13k_multi_thinks
MODEL_PATH=/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
save_freq=150
# trainer.remove_previous_ckpt_in_save ：是否删除存档目录中的先前检查点。默认值为 False。
remove_previous_ckpt_in_save=True
#####################################################################################

BASE_DIR=${ROOT_DIR}/${RUN_TAG}/${MODEL_NAME}_${TIMESTAMP}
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
    data.train_files=/opt/nas/p/liwenyan/0_ReasonRank/data/260326/split/training_data_all_13k_multi_thinks_rl_260326_train_le_p90.parquet \
    data.val_files=/opt/nas/p/liwenyan/0_ReasonRank/data/260326/split/training_data_all_13k_multi_thinks_rl_260326_eval_le_p90.parquet \
    data.train_batch_size=16 \
    data.max_prompt_length=20480 \
    data.max_response_length=3072 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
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
    trainer.default_local_dir=${MODEL_DIR} \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=${save_freq} \
    trainer.test_freq=100 \
    +trainer.remove_previous_ckpt_in_save=${remove_previous_ckpt_in_save} \
    trainer.total_epochs=1 $@ \
    2>&1 | tee ${log_file}


# 使用 popd 返回到脚本最初执行的目录
echo "Returning to original directory."
popd > /dev/null





# set -x
# export VLLM_ATTENTION_BACKEND=XFORMERS
# export HYDRA_FULL_ERROR=1

# # 定义 verl 的根目录
# VERL_BASE_DIR="/opt/nas/p/liwenyan/0_ReasonRank/RensonRank/verl"
# # 使用 pushd 切换到 verl 根目录
# # pushd 会将当前目录保存到目录堆栈，并切换到指定目录
# # > /dev/null 用于抑制 pushd 和 popd 的输出
# echo "Changing directory to: ${VERL_BASE_DIR}"
# pushd "${VERL_BASE_DIR}" > /dev/null || { echo "Failed to change directory to ${VERL_BASE_DIR}"; exit 1; }


# ROOT_DIR=/opt/nas/p/liwenyan/0_ReasonRank/trained_models
# RUN_DATE=$(date +"%Y%m%d")
# TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
# RUN_TAG=lwy_${RUN_DATE}_ZH

# ######################################修改部分#######################################
# # ,'wandb'
# MODEL_NAME=Qwen2.5-7B-Instruct-RL_WITHOUT_SFT-_13k_multi_thinks
# MODEL_PATH=/opt/nas/p/liwenyan_Tool_N1/model/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
# #####################################################################################

# BASE_DIR=${ROOT_DIR}/${RUN_TAG}/${MODEL_NAME}_${TIMESTAMP}
# LOG_DIR=${BASE_DIR}/log
# mkdir -p "${LOG_DIR}"
# log_file=${LOG_DIR}/${MODEL_NAME}_${TIMESTAMP}.log
# MODEL_DIR=${BASE_DIR}/model
# mkdir -p "${MODEL_DIR}"
# EVAL_DIR=${BASE_DIR}/eval
# mkdir -p "${EVAL_DIR}"


# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# python3 -m verl.trainer.main_ppo \
#     algorithm.adv_estimator=grpo \
#     data.train_files=/opt/nas/p/liwenyan/0_ReasonRank/data/260326/output_data/training_data_all_13k_multi_thinks_rl_260326_train.parquet \
#     data.val_files=/opt/nas/p/liwenyan/0_ReasonRank/data/260326/output_data/training_data_all_13k_multi_thinks_rl_260326_eval.parquet \
#     data.train_batch_size=16 \
#     data.max_prompt_length=20480 \
#     data.max_response_length=3072 \
#     data.filter_overlong_prompts=True \
#     data.truncation='error' \
#     actor_rollout_ref.model.path=${MODEL_PATH} \
#     actor_rollout_ref.actor.optim.lr=1e-6 \
#     actor_rollout_ref.model.use_remove_padding=True \
#     actor_rollout_ref.actor.ppo_mini_batch_size=8 \
#     actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
#     actor_rollout_ref.actor.use_kl_loss=True \
#     actor_rollout_ref.actor.kl_loss_coef=0.001 \
#     actor_rollout_ref.actor.kl_loss_type=low_var_kl \
#     actor_rollout_ref.actor.entropy_coeff=0 \
#     actor_rollout_ref.model.enable_gradient_checkpointing=True \
#     actor_rollout_ref.actor.fsdp_config.param_offload=True \
#     actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
#     actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=40 \
#     actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
#     actor_rollout_ref.rollout.name=vllm \
#     actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
#     actor_rollout_ref.rollout.n=8 \
#     actor_rollout_ref.rollout.max_num_batched_tokens=23552 \
#     actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=40 \
#     actor_rollout_ref.ref.fsdp_config.param_offload=True \
#     algorithm.use_kl_in_reward=False \
#     trainer.critic_warmup=0 \
#     trainer.logger=['console'] \
#     trainer.project_name='reasonrank' \
#     trainer.experiment_name='grpo' \
#     trainer.default_local_dir=${MODEL_DIR} \
#     trainer.n_gpus_per_node=8 \
#     trainer.nnodes=1 \
#     trainer.save_freq=250000 \
#     trainer.test_freq=100 \
#     trainer.total_epochs=1 $@ \
#     2>&1 | tee ${log_file}


# # 使用 popd 返回到脚本最初执行的目录
# echo "Returning to original directory."
# popd > /dev/null