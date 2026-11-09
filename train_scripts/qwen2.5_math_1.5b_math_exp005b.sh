#!/bin/bash
# EXP-005b (Math / MATH dataset): difficulty-mixed-ratio arms (Plan §5.2).
# Fork of qwen2.5_math_1.5b_math_exp005a.sh — instrumentation identical; only the
# per-arm data (mixed region ratios) and the on-disk names change.
#
# Usage:  ARM=<arm> SEED=<seed> [TRAIN_STEPS=n] bash train_scripts/qwen2.5_math_1.5b_math_exp005b.sh
#
# Arms (frozen by scripts/prep_exp005b.py under $EXP005_DATA):
#   natural          EXP-005 natural pool copy (6,045 rows; 7,424 draws -> 1.228x)
#   easy_heavy       Easy 60% / Frontier 30% / Hard 10%   (7,424-row file = 1 epoch)
#   frontier_heavy   Easy 20% / Frontier 60% / Hard 20%
#   hard_heavy       Easy 10% / Frontier 30% / Hard 60%
#
# Budget (Plan §5.3): all arms run the SAME 116 optimizer updates at batch 64
# (rollout.n=8), so total draws = 116*64 = 7,424 for every arm. Mixed arms use a
# 7,424-row file so the RandomSampler permutation = exactly one epoch per sample ->
# per-step exposure mix == file region ratio. natural wraps to 1.228x (same as EXP-005).
#
# Probe: fixed 1,455-prompt MATH probe (n=32, per-request seed), every=16.
# Instrumentation identical to exp005a: test_freq=1, gradient difficulty_layer every=10,
# save_freq=1 model-only, strict reward, batch 64 x 116.

# 禁止 core dump 落盘（容器 core_pattern 指向 /tmp，8 卡崩溃会写爆根分区）。
ulimit -c 0
set -x
set -o pipefail   # 避免 `| tee` 吞掉 main_ppo 的真实退出码（fleet 依赖退出码判定成败）

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ACCELERATE_LOG_LEVEL=info
export HYDRA_FULL_ERROR=1

export ADV_ESTIMATOR="grpo"
export METHOD="exp005b"
export MODEL="Qwen2.5-Math-1.5B"
export DATASET="math"
export ARM=${ARM:?need ARM=(natural|easy_heavy|frontier_heavy|hard_heavy)}
export SEED=${SEED:-42}

MNT=/mnt/amedelastic-et117-aidc/common/binzhou.cy
export MODEL_PATH=${MODEL_PATH:-/home/admin/models/${MODEL}}   # 本地底座权重（modelhub symlink 曾失效，本地重下后固化）
export EXP005_DATA="$MNT/dataset/math/EXP-005b"
export DATASET_HOME="$MNT/ckpt/XRL/datasets"
export EXP_ROOT="$MNT/ckpt/XRL/EXP-005b-math"
export ARTIFACT_ROOT="${EXP_ROOT}/${ARM}/seeds/seed${SEED}/analysis_artifacts"
export CKPT_DIR="$MNT/ckpt/XRL/math/${METHOD}/${ARM}/seeds/seed${SEED}/checkpoints"

# 每个 step 存 ckpt、只存 model（不带 optimizer/extra）、每 step 做一次 eval（用户指定口径）。
# seed43/44 担心 /mnt 存量时可 SAVE_FREQ=10 覆写。
export SAVE_FREQ=${SAVE_FREQ:-1}
export TRAIN_STEPS=${TRAIN_STEPS:-116}

export LOG_ROOT="${LOG_ROOT:-$MNT/logs/XRL}"
mkdir -p "${LOG_ROOT}/${ADV_ESTIMATOR}"
# tensorboard 不允许落 Alluxio-FUSE /mnt（高频小写 flush 报 errno5，2026-09-03 seed42
# 崩两次的根因）；按 math 入口约定落本地 ulogfs /home/admin/logs。
export TENSORBOARD_DIR="/home/admin/logs/XRL/tensorboard/${DATASET}/${ADV_ESTIMATOR}_${ARM}_${DATASET}_${MODEL}_seed${SEED}"
mkdir -p "${TENSORBOARD_DIR}"
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=${ADV_ESTIMATOR} \
    data.train_files=${EXP005_DATA}/${ARM}/train.parquet \
    data.val_files="['${DATASET_HOME}/math500/test.parquet','${DATASET_HOME}/aime2024/test.parquet','${DATASET_HOME}/amc/test.parquet','${DATASET_HOME}/minervamath/test.parquet','${DATASET_HOME}/olympiadbench/test.parquet']" \
    +data.seed=${SEED} \
    data.train_batch_size=64 \
    data.max_prompt_length=1024 \
    data.max_response_length=3072 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=${MODEL_PATH} \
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
    "actor_rollout_ref.actor.checkpoint.save_contents=['model']" \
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
    trainer.experiment_name=${ADV_ESTIMATOR}_${ARM}_${DATASET}_${MODEL}_seed${SEED} \
    trainer.total_epochs=30 \
    trainer.total_training_steps=${TRAIN_STEPS} \
    trainer.save_freq=${SAVE_FREQ} \
    trainer.test_freq=1 \
    trainer.resume_mode=auto \
    trainer.default_local_dir=${CKPT_DIR} \
    trainer.rollout_data_dir=${ARTIFACT_ROOT}/rollouts/train \
    trainer.validation_data_dir=${ARTIFACT_ROOT}/rollouts/validation \
    trainer.probe.enabled=True \
    trainer.probe.files=/mnt/amedelastic-et117-aidc/common/binzhou.cy/dataset/math/EXP-005/probe.parquet \
    trainer.probe.n=32 \
    trainer.probe.seed=1234 \
    trainer.probe.temperature=1.0 \
    trainer.probe.top_p=1.0 \
    trainer.probe.top_k=-1 \
    trainer.probe.every=${PROBE_EVERY:-16} \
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
    2>&1 | tee "${LOG_ROOT}/${ADV_ESTIMATOR}/exp005b_${ARM}_${DATASET}_${MODEL}_seed${SEED}.log"