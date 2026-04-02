# SAE Visualization Tool

This folder provides an offline visualization tool for SAE-related weights and activations.

**Docs (paths, pipeline, CLI, environment):** see [sae/docs/](docs/) — 中文索引见 [sae/docs/README.md](docs/README.md).

## What it does

- Loads tensors from checkpoint files (`.pt/.pth/.bin/.ckpt/.npz/.npy/.safetensors`)
- Computes per-tensor statistics (mean/std/percentiles/sparsity ratios)
- Builds histograms and downsampled heatmaps
- Writes a single self-contained HTML report
- **Per-token SAE feature heatmap:** `python -m sae.feature_heatmap` (see [sae/docs/feature_heatmap.md](docs/feature_heatmap.md))

## Quick start

From repository root:

```bash
python -m sae \
  --checkpoint /path/to/model_ckpt.pt \
  --activations /path/to/activations.pt \
  --include sae encoder decoder \
  --max-tensors 12 \
  --output sae/report/sae_report.html
```

## End-to-end example (small model with activations)

Use `smollm2-360m-instruct` + `openr1_math` as a minimal runnable flow.
The same flow also works for other local checkpoints such as `Qwen2.5-*` and `Phi-3-mini-4k-instruct` once their official config/tokenizer files are present.

Optional but recommended: sync official tokenizer/config into checkpoint folder first:

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="HuggingFaceTB/SmolLM2-360M-Instruct",
    local_dir="checkpoints/smollm2-360m-instruct",
    allow_patterns=[
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ],
)
PY
```

1) Extract activations from dataset samples (for visualization + SAE training bootstrap):

```bash
python -m sae.extract_activations \
  --checkpoint checkpoints/smollm2-360m-instruct/model.safetensors \
  --dataset datasets/openr1_math/train.parquet \
  --text-column problem \
  --num-samples 48 \
  --max-length 128 \
  --batch-size 8 \
  --layers all \
  --max-layers 1024 \
  --max-tokens-per-layer 12000
```

By default, activation files are categorized under the checkpoint folder:

```text
checkpoints/smollm2-360m-instruct/sae/activations/
```

2) Build SAE visualization report with both weights and activations:

```bash
python -m sae \
  --checkpoint checkpoints/smollm2-360m-instruct/model.safetensors \
  --activations checkpoints/smollm2-360m-instruct/sae/activations/activations_openr1_math_train_problem_layers-all.pt \
  --include embed_tokens norm activations.layer \
  --max-tensors 1024 \
  --bins 80 \
  --title "SmolLM2-360M Activation Report" \
  --output sae/report/smollm2-360m-instruct-activations.html
```

3) Train a minimal SAE on one activation layer:

```bash
python -m sae.train \
  --activations checkpoints/qwen2.5-math-1.5b/sae/activations/activations_openr1_math_train_problem_layers-all.pt \
  --layer auto \
  --batch-size 256 \
  --epochs 4 \
  --learning-rate 1e-3 \
  --l1-coef 1e-3
```

This saves a reusable SAE bundle under `checkpoints/<model>/sae/train/` by default, containing encoder/decoder weights plus normalization stats and training metadata.
TensorBoard logs are written under `checkpoints/<model>/sae/tensorboard/<layer>/` by default, so you can watch the run with:

```bash
tensorboard --logdir checkpoints/qwen2.5-math-1.5b/sae/tensorboard
```

For a **larger-scale math sweep** (multiple Parquets under `datasets/`, higher token caps, wider SAE via `--expansion-factor` / `--hidden-dim-cap`), see [sae/docs/serious_math.md](docs/serious_math.md) and `scripts/run_sae_serious_math.sh`.

## Serve the report

In a VSCode Remote / SSH session, serve the generated HTML with:

```bash
python -m server --reports-root sae/report --datasets-root datasets --port 8000
```

Then open:

```text
http://<server-ip>:8000/
```

The server provides:

- `/reports/...` for static SAE report HTML files
- a parquet viewer at `/` with lazy page loading (`/api/parquet/*`)

## Notes

- `--checkpoint` is required (supports multiple files).
- `--activations` is optional.
- `sae.extract_activations` saves to `checkpoints/<model>/sae/activations/` by default, so activation data stays grouped with model weights.
- If official tokenizer/config files are present in `checkpoints/<model>/`, `sae.extract_activations` uses them for tokenization (`tokenizer_mode=official`).
- If they are missing, it falls back to an internal hash tokenizer (`tokenizer_mode=hash_fallback`) and writes this into activation metadata.
- Report now includes an `Activation Context` section: dataset path, text column, sample count, tokenization mode, token stats, and sample input previews used to extract activations.
- Report now also includes a `Model Structure` section rendered as inline SVG, so you can see the architecture summary without leaving the HTML report.
- A `block` is one repeated transformer layer/module. In this repo it means one `model.layers.<i>` unit, i.e. one full attention + MLP step whose output becomes the next layer's input.
- `sae.train` reads the activation bundle, trains a minimal sparse autoencoder on one selected layer, and saves the SAE weights so they can be inspected by `python -m sae` like any other tensor bundle.
- `--include` and `--exclude` match by substring on tensor names.
- For `.safetensors`, install `safetensors` first.
