#!/usr/bin/env bash
# EXP-005a (Math / MATH dataset): single-difficulty-subset RL + natural-size-matched
# controls (Plan §5.1), forked from the existing MATH 1024-rollout difficulty labels
# (EXP-002 / math_verify, box-aware) — NO re-bucketing.
#
# Usage:  ARM=<arm> SEED=<seed> bash train_scripts/qwen2.5_math_1.5b_math_exp005a.sh
# New Base models (same frozen 1.5B difficulty split, isolated output roots):
#   MODEL_PROFILE=qwen2.5-3b|qwen2.5-math-7b|llama-3.1-8b|qwen3-8b-base \
#     ARM=<arm> SEED=<seed> bash train_scripts/qwen2.5_math_1.5b_math_exp005a.sh
# Inspect the resolved profile without training: PRINT_CONFIG_ONLY=1 MODEL_PROFILE=<profile> bash ...
#
# Arms (frozen by scripts/prep_exp005.py under $EXP005_DATA):
#   natural                          EXP-005 MATH natural baseline (full pool minus 1,455-prompt probe)
#   easy_only | frontier_only | hard_only
#   natural_size_matched_{easy,frontier,hard}
#
# Budget (Plan §5.3): all arms run the SAME 116 optimizer updates at batch 64
# (batch-size choice and update count align with the GSM8K EXP-004/EXP-005 series so
# the Math series stays comparable); smaller arms repeat-expose their pools
# (higher effective epochs), recorded in the freeze manifest.
# Reward/difficulty axis: reward_model.method=strict (ppo_trainer.yaml default);
# difficulty_layer labels are the existing MATH math_verify 1024-rollout buckets.
#
# Probe: fixed 1,455-prompt MATH probe (n=32, per-request seed), every=16; step-wise
# checkpoints (seed42 save_freq=1) allow dense offline probe补测 at any step.

# 禁止 core dump 落盘（容器 core_pattern 指向 /tmp，8 卡崩溃会写爆根分区）。
ulimit -c 0
set -x

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ACCELERATE_LOG_LEVEL=info
export HYDRA_FULL_ERROR=1

export ADV_ESTIMATOR="grpo"
export METHOD="exp005a"
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${SCRIPT_DIR}/exp005a_model_profiles.sh"
export DATASET="math"
export ARM=${ARM:?need ARM=(natural|easy_only|frontier_only|hard_only|natural_size_matched_easy|natural_size_matched_frontier|natural_size_matched_hard)}
export SEED=${SEED:-42}

MNT=/mnt/amedelastic-et117-aidc/common/binzhou.cy
# The frozen arms use Qwen2.5-Math-1.5B rollout difficulty labels. Override both
# EXP005_DATA and DIFFICULTY_SOURCE_MODEL only with a separately frozen dataset.
export EXP005_DATA=${EXP005_DATA:-"$MNT/dataset/math/EXP-005"}
export DIFFICULTY_SOURCE_MODEL=${DIFFICULTY_SOURCE_MODEL:-Qwen2.5-Math-1.5B}
export DATASET_HOME="$MNT/ckpt/XRL/datasets"
if [ "${IS_LEGACY_1P5B_PROFILE}" = true ]; then
    # Preserve every original 1.5B path for checkpoint resume and analysis.
    export EXP_ROOT=${EXP_ROOT:-"$MNT/ckpt/XRL/EXP-005-math"}
    CKPT_ROOT=${CKPT_ROOT:-"$MNT/ckpt/XRL/math"}
else
    # Never mix new-model artifacts/checkpoints with the original 1.5B runs.
    export EXP_ROOT=${EXP_ROOT:-"$MNT/ckpt/XRL/EXP-005-math/models/${MODEL}"}
    CKPT_ROOT=${CKPT_ROOT:-"$MNT/ckpt/XRL/math/models/${MODEL}"}
fi
export ARTIFACT_ROOT=${ARTIFACT_ROOT:-"${EXP_ROOT}/${ARM}/seeds/seed${SEED}/analysis_artifacts"}
export CKPT_DIR=${CKPT_DIR:-"${CKPT_ROOT}/${METHOD}/${ARM}/seeds/seed${SEED}/checkpoints"}

# 每个 step 存 ckpt、只存 model（不带 optimizer/extra）、每 step 做一次 eval（user 指定口径）。
export SAVE_FREQ=1

if [ "${PRINT_CONFIG_ONLY:-0}" = 1 ]; then
    printf 'MODEL_PROFILE=%s\nMODEL=%s\nMODEL_PATH=%s\nACTOR_LR=%s\nPPO_MICRO_BATCH_SIZE_PER_GPU=%s\nLOG_PROB_MICRO_BATCH_SIZE_PER_GPU=%s\nARM=%s\nSEED=%s\nDIFFICULTY_SOURCE_MODEL=%s\nEXP005_DATA=%s\nEXP_ROOT=%s\nCKPT_DIR=%s\n' \
        "${MODEL_PROFILE}" "${MODEL}" "${MODEL_PATH}" "${ACTOR_LR}" \
        "${PPO_MICRO_BATCH_SIZE_PER_GPU}" "${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU}" \
        "${ARM}" "${SEED}" "${DIFFICULTY_SOURCE_MODEL}" "${EXP005_DATA}" "${EXP_ROOT}" "${CKPT_DIR}"
    if ((${#MODEL_EXTRA_ARGS[@]})); then
        printf 'MODEL_EXTRA_ARG=%s\n' "${MODEL_EXTRA_ARGS[@]}"
    fi
    exit 0
fi

# Fail before creating logs or initializing Ray when required assets are absent.
for required_file in "${MODEL_PATH}/config.json" "${MODEL_PATH}/tokenizer_config.json" \
                     "${EXP005_DATA}/${ARM}/train.parquet" "${EXP005_DATA}/probe.parquet"; do
    [ -f "${required_file}" ] || { echo "Missing required file: ${required_file}" >&2; exit 1; }
done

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
    "${MODEL_EXTRA_ARGS[@]}" \
    actor_rollout_ref.model.use_fused_kernels=False \
    actor_rollout_ref.actor.optim.lr=${ACTOR_LR} \
    actor_rollout_ref.actor.optim.warmup_style=cosine \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU} \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    "actor_rollout_ref.actor.checkpoint.save_contents=['model']" \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU} \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU} \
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
    trainer.total_training_steps=116 \
    trainer.save_freq=${SAVE_FREQ} \
    trainer.test_freq=1 \
    trainer.resume_mode=auto \
    trainer.default_local_dir=${CKPT_DIR} \
    trainer.rollout_data_dir=${ARTIFACT_ROOT}/rollouts/train \
    trainer.validation_data_dir=${ARTIFACT_ROOT}/rollouts/validation \
    trainer.probe.enabled=True \
    trainer.probe.files=${EXP005_DATA}/probe.parquet \
    trainer.probe.n=32 \
    trainer.probe.seed=1234 \
    trainer.probe.temperature=1.0 \
    trainer.probe.top_p=1.0 \
    trainer.probe.top_k=-1 \
    trainer.probe.every=16 \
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
    2>&1 | tee "${LOG_ROOT}/${ADV_ESTIMATOR}/exp005a_${ARM}_${DATASET}_${MODEL}_seed${SEED}.log"