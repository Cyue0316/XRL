# 禁止 core dump 落盘：容器 core_pattern 指向 /tmp（800G 根分区），
# 8 卡训练崩溃一次即产生 8 份 ~7-17GB core，已导致根分区被打满。
ulimit -c 0
set -x

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ACCELERATE_LOG_LEVEL=info
export HYDRA_FULL_ERROR=1

export ADV_ESTIMATOR="grpo"
export METHOD="natural"
export MODEL="Qwen2.5-Math-1.5B"
export DATASET="gsm8k"

export SEED=${SEED:-42}
# dense checkpoints for the reference seed 42 (every step); other seeds every 10 steps
export SAVE_FREQ=$([ "$SEED" = "42" ] && echo 1 || echo 10)
export EXP_ROOT="/mnt/amedelastic-et117-aidc/common/binzhou.cy/ckpt/XRL/EXP-004"
export DATA_ROOT="/mnt/amedelastic-et117-aidc/common/binzhou.cy/dataset/gsm8k/EXP-004a"
# 2026-09-03 数据集整批迁到 ckpt/XRL/datasets（原 /ossfs/workspace/XRL/datasets 已清空）
export DATASET_HOME="/mnt/amedelastic-et117-aidc/common/binzhou.cy/ckpt/XRL/datasets"
export PROBE_ROOT="/mnt/amedelastic-et117-aidc/common/binzhou.cy/dataset/gsm8k/EXP-005"
export ARTIFACT_ROOT="${EXP_ROOT}/seeds/seed${SEED}/analysis_artifacts"
export CKPT_DIR="/mnt/amedelastic-et117-aidc/common/binzhou.cy/ckpt/XRL/gsm8k/${METHOD}/seeds/seed${SEED}/checkpoints"

# 训练日志改落 /mnt：仓库所在 /ossfs 为 100G 共享配额盘且已写满，tee 会直接失败。
export LOG_ROOT="${LOG_ROOT:-/mnt/amedelastic-et117-aidc/common/binzhou.cy/logs/XRL}"
mkdir -p "${LOG_ROOT}/${ADV_ESTIMATOR}"
# tensorboard 目录默认是相对路径 tensorboard_log/...（同样落在满掉的 /ossfs），这里一并改到 /mnt。
export TENSORBOARD_DIR="${LOG_ROOT}/tensorboard/${DATASET}/${ADV_ESTIMATOR}_exp004a_${METHOD}_${DATASET}_${MODEL}_seed${SEED}"
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=${ADV_ESTIMATOR} \
    data.train_files=${DATA_ROOT}/train.parquet \
    data.val_files=${DATASET_HOME}/gsm8k/test.parquet \
    +data.seed=${SEED} \
    data.train_batch_size=64 \
    data.max_prompt_length=1024 \
    data.max_response_length=3072 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=/mnt/amedelastic-et117-aidc/common/binzhou.cy/models/${MODEL} \
    actor_rollout_ref.model.use_fused_kernels=False \
    actor_rollout_ref.actor.optim.lr=3e-6 \
    actor_rollout_ref.actor.optim.warmup_style=cosine \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    "actor_rollout_ref.actor.checkpoint.save_contents=['model','extra']" \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.val_before_train=True \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.logger=['console','tensorboard'] \
    trainer.project_name=${DATASET} \
    trainer.experiment_name=${ADV_ESTIMATOR}_exp004a_${METHOD}_${DATASET}_${MODEL}_seed${SEED} \
    trainer.total_epochs=1 \
    trainer.save_freq=${SAVE_FREQ} \
    trainer.test_freq=10\
    trainer.resume_mode=auto \
    trainer.default_local_dir=${CKPT_DIR} \
    trainer.rollout_data_dir=${ARTIFACT_ROOT}/rollouts/train \
    trainer.validation_data_dir=${ARTIFACT_ROOT}/rollouts/validation \
    trainer.probe.enabled=True \
    trainer.probe.files=${PROBE_ROOT}/probe.parquet \
    trainer.probe.n=32 \
    trainer.probe.seed=1234 \
    trainer.probe.temperature=1.0 \
    trainer.probe.top_p=1.0 \
    trainer.probe.top_k=-1 \
    trainer.probe.every=10 \
    trainer.probe.output_dir=${ARTIFACT_ROOT}/rollouts/probe \
    trainer.base_format=False \
    trainer.correctness=False \
    trainer.length=False \
    trainer.entropy.enabled=False \
    trainer.entropy.minimization=True \
    trainer.xrl_analysis.gradient.enabled=True \
    trainer.xrl_analysis.gradient.every=10 \
    trainer.xrl_analysis.gradient.bucket_field=difficulty_layer \
    "trainer.xrl_analysis.gradient.buckets=[intractable,hard,frontier-hard,frontier-easy,easy]" \
    trainer.xrl_analysis.gradient.include_all=True \
    trainer.xrl_analysis.gradient.min_bucket_size=8 \
    trainer.xrl_analysis.gradient.artifact_dir=${ARTIFACT_ROOT} \
    hydra.run.dir=$(dirname "${ARTIFACT_ROOT}")/hydra \
    2>&1 | tee "${LOG_ROOT}/${ADV_ESTIMATOR}/exp004a_${METHOD}_${DATASET}_${MODEL}_seed${SEED}.log"
