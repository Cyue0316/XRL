#!/usr/bin/env bash
# EXP-005b Math fleet: 4 mixed-ratio arms x 3 seeds = 12 runs, serial on 8 GPUs.
#
# Usage (background):
#   ulimit -c 0; nohup bash scripts/launch_exp005b_fleet.sh \
#       > /mnt/.../logs/_fleet_exp005b.log 2>&1 &
#
# Each run:  ARM=<arm> SEED=<seed> bash train_scripts/qwen2.5_math_1.5b_math_exp005b.sh
# Markers under $EXP_ROOT/<arm>/seeds/seed<N>/{RUN_DONE,RUN_FAILED}; a DONE marker
# skips the run (safe to re-launch after a crash; resume_mode=auto continues steps).
set -u

cd /workspace/binzhou.cy/XRL || { echo "[fleet] repo dir missing"; exit 1; }
MNT=/mnt/amedelastic-et117-aidc/common/binzhou.cy
EXP_ROOT="$MNT/ckpt/XRL/EXP-005b-math"
LOG_ROOT="${LOG_ROOT:-$MNT/logs/XRL/grpo}"
FLEET_LOG="$MNT/logs/_fleet_exp005b.log"

ARMS=(natural easy_heavy frontier_heavy hard_heavy)
# 范围调整（2026-09-20 用户指示）：先只跑 seed42 = 4 run；需扩 seed 时 EXP005B_SEEDS="42 43 44" 覆盖。
SEEDS=(${EXP005B_SEEDS:-42})

# 前置检查：数据冻结在、4 臂 parquet 存在。
for arm in "${ARMS[@]}"; do
  f="$MNT/dataset/math/EXP-005b/${arm}/train.parquet"
  [ -f "$f" ] || { echo "[fleet] MISSING data $f" >> "$FLEET_LOG"; exit 1; }
done
# GPU 占用检查（不应有训练进程在跑；vllm/ray 残留除外，仅提示）。
if pgrep -f "verl.trainer.main_ppo" > /dev/null 2>&1; then
  echo "[fleet] WARNING: existing main_ppo process found" >> "$FLEET_LOG"
fi

echo "[fleet] start $(date -Iseconds)" >> "$FLEET_LOG"

for arm in "${ARMS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    run_root="$EXP_ROOT/${arm}/seeds/seed${seed}"
    if [ -f "$run_root/RUN_DONE" ]; then
      echo "[fleet] SKIP  $arm seed$seed (DONE marker)" >> "$FLEET_LOG"
      continue
    fi
    run_log="${LOG_ROOT}/exp005b_${arm}_math_Qwen2.5-Math-1.5B_seed${seed}.log"
    echo "[fleet] START $arm seed$seed -> $run_log" >> "$FLEET_LOG"
    if ARM="$arm" SEED="$seed" bash train_scripts/qwen2.5_math_1.5b_math_exp005b.sh > "$run_log" 2>&1; then
      echo "[fleet] DONE  $arm seed$seed $(date -Iseconds)" >> "$FLEET_LOG"
      mkdir -p "$run_root"
      touch "$run_root/RUN_DONE"
    else
      echo "[fleet] FAIL  $arm seed$seed rc=$? $(date -Iseconds) (see $run_log)" >> "$FLEET_LOG"
      mkdir -p "$run_root"
      touch "$run_root/RUN_FAILED"
    fi
  done
done

echo "[fleet] complete $(date -Iseconds)" >> "$FLEET_LOG"