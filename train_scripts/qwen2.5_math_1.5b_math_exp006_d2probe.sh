#!/bin/bash
# EXP-006 D2 probe (Math): instrumented short run for exact-update snapshot/replay.
# Forked from train_scripts/qwen2.5_math_1.5b_math_exp005a.sh with these deltas ONLY:
#   1) actor checkpoints save full contents (model+optimizer+extra), still save_freq=1;
#   2) trainer.xrl_analysis.update_snapshot dumps the post-advantage batch every step;
#   3) probe / gradient analysis / periodic validation are OFF (not needed for closure);
#   4) separate checkpoint/artifact roots (exp006_d2probe) — never writes exp005a paths.
#
# Training math is identical to exp005a (same data, LR schedule with
# total_training_steps=116, batching, loss contract). The run is stopped manually
# after the step-4 checkpoint lands; closure is internal to this run
# (anchor step N -> replay dumped batch -> compare checkpoint N+1), it does not
# need to reproduce exp005a weights bitwise (rollout nondeterminism).
#
# Usage:  ARM=frontier_only SEED=42 bash train_scripts/qwen2.5_math_1.5b_math_exp006_d2probe.sh

# 禁止 core dump 落盘（容器 core_pattern 指向 /tmp，8 卡崩溃会写爆根分区）。
ulimit -c 0
set -x

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ACCELERATE_LOG_LEVEL=info
export HYDRA_FULL_ERROR=1

export ADV_ESTIMATOR="grpo"
export METHOD="exp006_d2probe"
export MODEL="Qwen2.5-Math-1.5B"
export DATASET="math"
export ARM=${ARM:?need ARM=(frontier_only|natural_size_matched_frontier|easy_only|hard_only|natural_size_matched_easy|natural_size_matched_hard|natural)}
export SEED=${SEED:-42}

MNT=/mnt/amedelastic-et117-aidc/common/binzhou.cy
export EXP005_DATA="$MNT/dataset/math/EXP-005"
export DATASET_HOME="$MNT/ckpt/XRL/datasets"
export EXP_ROOT="$MNT/ckpt/XRL/EXP-006-math"
export ARTIFACT_ROOT="${EXP_ROOT}/${METHOD}/${ARM}/seeds/seed${SEED}/analysis_artifacts"
export CKPT_DIR="$MNT/ckpt/XRL/math/${METHOD}/${ARM}/seeds/seed${SEED}/checkpoints"
export SNAPSHOT_DIR="${ARTIFACT_ROOT}/update_snapshots"

export SAVE_FREQ=1

export LOG_ROOT="${LOG_ROOT:-$MNT/logs/XRL}"
mkdir -p "${LOG_ROOT}/${ADV_ESTIMATOR}"
# tensorboard 不允许落 Alluxio-FUSE /mnt（高频小写 flush 报 errno5，2026-09-03 seed42
# 崩两次的根因）；按 math 入口约定落本地 ulogfs /home/admin/logs。
export TENSORBOARD_DIR="/home/admin/logs/XRL/tensorboard/${DATASET}/${ADV_ESTIMATOR}_${METHOD}_${ARM}_${DATASET}_${MODEL}_seed${SEED}"
mkdir -p "${TENSORBOARD_DIR}"
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=${ADV_ESTIMATOR} \
    data.train_files=${EXP005_DATA}/${ARM}/train.parquet \
    data.val_files="['${DATASET_HOME}/math500/test.parquet']" \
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
    "actor_rollout_ref.actor.checkpoint.save_contents=['model','optimizer','extra']" \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.logger=['console','tensorboard'] \
    trainer.project_name=${DATASET} \
    trainer.experiment_name=${ADV_ESTIMATOR}_${METHOD}_${ARM}_${DATASET}_${MODEL}_seed${SEED} \
    trainer.total_epochs=30 \
    trainer.total_training_steps=116 \
    trainer.save_freq=${SAVE_FREQ} \
    trainer.test_freq=1000 \
    trainer.resume_mode=auto \
    trainer.default_local_dir=${CKPT_DIR} \
    trainer.rollout_data_dir=${ARTIFACT_ROOT}/rollouts/train \
    trainer.probe.enabled=False \
    trainer.base_format=False \
    trainer.correctness=False \
    trainer.length=False \
    trainer.entropy.enabled=False \
    trainer.xrl_analysis.gradient.enabled=False \
    trainer.xrl_analysis.update_snapshot.enabled=True \
    trainer.xrl_analysis.update_snapshot.every=1 \
    trainer.xrl_analysis.update_snapshot.dir=${SNAPSHOT_DIR} \
    hydra.run.dir=$(dirname "${ARTIFACT_ROOT}")/hydra \
    2>&1 | tee "${LOG_ROOT}/${ADV_ESTIMATOR}/${METHOD}_${ARM}_${DATASET}_${MODEL}_seed${SEED}.log"
