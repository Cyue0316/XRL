#!/usr/bin/env bash
# Model profiles for EXP-005a. This file is sourced by the training entrypoint.
# Keep qwen2.5-math-1.5b as the default so existing commands remain unchanged.

MODEL_PROFILE=${MODEL_PROFILE:-qwen2.5-math-1.5b}
MODEL_ROOT=${MODEL_ROOT:-/mnt/amedelastic-et117-aidc/common/binzhou.cy/models}
MODEL_EXTRA_ARGS=()

# Qwen Base tokenizers ship native chat templates; keep them unchanged so their
# default system prompts remain intact. Llama Base needs an explicit template.
# Use its Base EOS (<|end_of_text|>) rather than the Instruct-only <|eot_id|>
# stop convention, keeping vLLM stopping and verl's response mask consistent.
# Double quotes inside the template allow safe single-quoted Hydra overrides.
LLAMA_BASE_CHAT_TEMPLATE='{{ "<|begin_of_text|>" }}{% for message in messages %}{{ "<|start_header_id|>" + message["role"] + "<|end_header_id|>\n\n" + message["content"] + "<|end_of_text|>" }}{% endfor %}{% if add_generation_prompt %}{{ "<|start_header_id|>assistant<|end_header_id|>\n\n" }}{% endif %}'

case "${MODEL_PROFILE}" in
  qwen2.5-math-1.5b)
    MODEL=Qwen2.5-Math-1.5B
    ACTOR_LR=${ACTOR_LR:-3e-6}
    PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-4}
    LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-4}
    IS_LEGACY_1P5B_PROFILE=true
    ;;
  qwen2.5-3b)
    MODEL=Qwen2.5-3B
    ACTOR_LR=${ACTOR_LR:-3e-6}
    PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-2}
    LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-4}
    MODEL_EXTRA_ARGS=()
    IS_LEGACY_1P5B_PROFILE=false
    ;;
  qwen2.5-math-7b)
    MODEL=Qwen2.5-Math-7B
    ACTOR_LR=${ACTOR_LR:-1e-6}
    PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}
    LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-4}
    MODEL_EXTRA_ARGS=()
    IS_LEGACY_1P5B_PROFILE=false
    ;;
  llama-3.1-8b)
    MODEL=Llama-3.1-8B
    ACTOR_LR=${ACTOR_LR:-1e-6}
    PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}
    LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-4}
    MODEL_EXTRA_ARGS=("actor_rollout_ref.model.custom_chat_template='${LLAMA_BASE_CHAT_TEMPLATE}'")
    IS_LEGACY_1P5B_PROFILE=false
    ;;
  qwen3-8b-base)
    MODEL=Qwen3-8B-Base
    ACTOR_LR=${ACTOR_LR:-1e-6}
    PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}
    LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-4}
    MODEL_EXTRA_ARGS=()
    IS_LEGACY_1P5B_PROFILE=false
    ;;
  *)
    echo "Unknown MODEL_PROFILE=${MODEL_PROFILE}; expected qwen2.5-math-1.5b, qwen2.5-3b, qwen2.5-math-7b, llama-3.1-8b, or qwen3-8b-base" >&2
    exit 2
    ;;
esac

MODEL_PATH=${MODEL_PATH:-${MODEL_ROOT}/${MODEL}}
export MODEL_PROFILE MODEL MODEL_PATH ACTOR_LR
export PPO_MICRO_BATCH_SIZE_PER_GPU LOG_PROB_MICRO_BATCH_SIZE_PER_GPU
