#!/usr/bin/env bash
# End-to-end: math Parquet sweep -> larger SAE -> optional report.
# Run from repository root with GPU and `conda activate verl`.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CKPT="${CKPT:-checkpoints/qwen2.5-math-1.5b/model.safetensors}"
# Total token activations per layer cap (raise toward multi-million if RAM allows).
MAX_TOKENS="${MAX_TOKENS:-500000}"
MAX_LENGTH="${MAX_LENGTH:-256}"
LAYER="${LAYER:-auto}"
# Wider SAE: 8x expansion, no cap (or set HIDDEN_DIM explicitly).
EXPANSION="${EXPANSION:-8}"
HIDDEN_CAP="${HIDDEN_CAP:-0}"
EPOCHS="${EPOCHS:-30}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"

ACT_OUT="${ACT_OUT:-}"
if [[ -z "${ACT_OUT}" ]]; then
  ACT_OUT="$(dirname "$CKPT")/sae/activations/activations_math_corpus_tok${MAX_TOKENS}_L${MAX_LENGTH}.pt"
fi

echo "[1/2] Extract activations -> $ACT_OUT"
python -m sae.extract_math_corpus \
  --checkpoint "$CKPT" \
  --repo-root "$ROOT" \
  --max-tokens-per-layer "$MAX_TOKENS" \
  --max-length "$MAX_LENGTH" \
  --batch-size 8 \
  --shuffle-rows \
  --seed 0 \
  --output "$ACT_OUT"

SAE_OUT="${SAE_OUT:-$(dirname "$CKPT")/sae/train/sae_math_corpus_${LAYER}_x${EXPANSION}_ep${EPOCHS}.pt}"

echo "[2/2] Train SAE -> $SAE_OUT"
python -m sae.train \
  --activations "$ACT_OUT" \
  --layer "$LAYER" \
  --batch-size 512 \
  --epochs "$EPOCHS" \
  --learning-rate 3e-4 \
  --l1-coef 3e-4 \
  --max-samples "$MAX_SAMPLES" \
  --expansion-factor "$EXPANSION" \
  --hidden-dim-cap "$HIDDEN_CAP" \
  --output "$SAE_OUT"

echo "Done. TensorBoard: $(dirname "$CKPT")/sae/tensorboard/"
