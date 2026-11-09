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
  sokoban|frozenlake|bandit)
    config_name="xrl_${task}_selection"
    ;;
  *)
    echo "Unsupported RAGEN_TASK=${task}; choose sokoban, frozenlake, or bandit." >&2
    exit 2
    ;;
esac

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export RAGEN_MODEL_PATH="${RAGEN_MODEL_PATH:-Qwen/Qwen2.5-3B-Instruct}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
ragen_num_gpus="${RAGEN_NUM_GPUS:-1}"
export RAGEN_ROOT="${ragen_root}"

export PYTHONPATH="${ragen_root}/verl:${ragen_root}:${repo_root}${PYTHONPATH:+:${PYTHONPATH}}"

cd "${repo_root}"
python3 "${script_dir}/ragen_train_entry.py" \
  --config-name "${config_name}" \
  trainer.n_gpus_per_node="${ragen_num_gpus}" \
  "$@"
