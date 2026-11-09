# 禁止 core dump 落盘：容器 core_pattern 指向 /tmp（800G 根分区），
# 8 卡训练崩溃一次即产生 8 份 ~7-17GB core，已导致根分区被打满。
ulimit -c 0
set -x

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# W&B key: export WANDB_API_KEY in your shell if you switch trainer.logger to wandb
export ACCELERATE_LOG_LEVEL=info
export HYDRA_FULL_ERROR=1

export ADV_ESTIMATOR="grpo"
export METHOD="full"
export MODEL="Qwen2.5-Math-7B"
export DATASET="math"

# 训练日志改落 /mnt：仓库所在 /ossfs 为 100G 共享配额盘且已写满，tee 会直接失败。
export LOG_ROOT="${LOG_ROOT:-/mnt/amedelastic-et117-aidc/common/binzhou.cy/logs/XRL}"
mkdir -p "${LOG_ROOT}/${ADV_ESTIMATOR}"
# tensorboard 目录默认是相对路径 tensorboard_log/...（同样落在满掉的 /ossfs），这里一并改到 /mnt。
export TENSORBOARD_DIR="${LOG_ROOT}/tensorboard/${DATASET}/${ADV_ESTIMATOR}_${METHOD}_${DATASET}_${MODEL}"
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=${ADV_ESTIMATOR} \
    data.train_files=datasets/${DATASET}/train.parquet \
    data.val_files="['datasets/math500/test.parquet','datasets/aime2024/test.parquet','datasets/amc/test.parquet','datasets/minervamath/test.parquet','datasets/olympiadbench/test.parquet']" \
    data.train_batch_size=128 \
    data.max_prompt_length=1024 \
    data.max_response_length=3072 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=/mntnlp/binzhou/${MODEL} \
    actor_rollout_ref.model.use_fused_kernels=False \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.warmup_style=cosine \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.val_before_train=True \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.logger=['console','tensorboard'] \
    trainer.project_name=${DATASET} \
    trainer.experiment_name=${ADV_ESTIMATOR}_${METHOD}_${DATASET}_${MODEL} \
    trainer.save_freq=-1 \
    trainer.test_freq=5 \
    trainer.default_local_dir=/mnt/amedelastic-et117-aidc/common/binzhou.cy/ckpt/XRL/${ADV_ESTIMATOR}/${METHOD}_${DATASET}_${MODEL} \
    trainer.validation_data_dir=/mnt/amedelastic-et117-aidc/common/binzhou.cy/ckpt/XRL/${ADV_ESTIMATOR}/${METHOD}_${DATASET}_${MODEL}/validation \
    trainer.base_format=False \
    trainer.correctness=False \
    trainer.length=False \
    trainer.entropy.enabled=False \
    trainer.entropy.minimization=True \
    trainer.entropy.correctness=False \
    trainer.total_epochs=1 \
    2>&1 | tee "${LOG_ROOT}/${ADV_ESTIMATOR}/${METHOD}_${DATASET}_${MODEL}.log"
