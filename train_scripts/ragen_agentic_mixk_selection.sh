# 禁止 core dump 落盘：容器 core_pattern 指向 /tmp（800G 根分区），
# 8 卡训练崩溃一次即产生 8 份 ~7-17GB core，已导致根分区被打满。
ulimit -c 0

#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
ragen_root="${repo_root}/3rdparty/RAGEN"

task="${RAGEN_TASK:-sokoban}"
case "${task}" in
  sokoban|frozenlake)
    config_name="xrl_${task}_mixk_selection"
    data_subdir="${task}"
    ;;
  bandit)
    config_name="xrl_bandit_mixk_selection"
    data_subdir="two_armed_bandit"
    ;;
  *)
    echo "Unsupported RAGEN_TASK=${task}; choose sokoban, frozenlake, or bandit." >&2
    exit 2
    ;;
esac

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export RAGEN_MODEL_PATH="${RAGEN_MODEL_PATH:-Qwen/Qwen2.5-3B-Instruct}"
export RAGEN_DATA_ROOT="${RAGEN_DATA_ROOT:-${repo_root}/datasets/ragen}"
export RAGEN_SELECTION_OUTPUT="${RAGEN_SELECTION_OUTPUT:-${RAGEN_DATA_ROOT}/${data_subdir}/mixk_1024}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export RAGEN_ROOT="${ragen_root}"

export PYTHONPATH="${ragen_root}/verl:${ragen_root}:${repo_root}${PYTHONPATH:+:${PYTHONPATH}}"

cd "${repo_root}"
python3 "${repo_root}/scripts/ragen_mixk_selection.py" \
  --config-name "${config_name}" \
  actor_rollout_ref.rollout.tensor_model_parallel_size="${RAGEN_TP:-1}" \
  "$@"
