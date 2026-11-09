#!/usr/bin/env bash
# Unified EXP-005a entrypoint for the original model and new Base-model profiles.
#
# Example:
#   MODEL_PROFILE=qwen2.5-3b DATASET=math ARM=natural SEED=42 \
#     bash train_scripts/exp005a_base.sh
# Set PRINT_CONFIG_ONLY=1 to inspect the resolved configuration without training.

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DATASET=${DATASET:-math}
MODEL_PROFILE=${MODEL_PROFILE:-qwen2.5-math-1.5b}

case "${DATASET}" in
  math)
    ENTRYPOINT=qwen2.5_math_1.5b_math_exp005a.sh
    ;;
  gsm8k)
    ENTRYPOINT=qwen2.5_math_1.5b_gsm8k_exp005a.sh
    ;;
  *)
    echo "Unknown DATASET=${DATASET}; expected math or gsm8k" >&2
    exit 2
    ;;
esac

export MODEL_PROFILE
exec bash "${SCRIPT_DIR}/${ENTRYPOINT}" "$@"
