# Server Parquet Viewer

This server is designed for VSCode Remote / SSH usage.

## Features

- Serves SAE report HTML files under `/reports/`
- Provides a parquet dataset web viewer at `/`
- **Playground** tab: pick a checkpoint under `--checkpoints-root` (default `checkpoints/`), enter a prompt, run **text generation** or **SAE feature heatmap** (requires `sae/train/*.pt`). First request loads the model into GPU/CPU and caches it.
- Uses lazy loading for row pages and random slices to avoid loading full datasets

## Start

From repository root:

```bash
python -m server --reports-root sae/report --datasets-root datasets --checkpoints-root checkpoints --port 8000
```

If `checkpoints/` is missing, the Playground tab still loads but lists stay empty.

Then open:

```text
http://<server-ip>:8000/
```

In VSCode Remote, you can forward port `8000` and open `http://127.0.0.1:8000/` locally.

## API

### Playground (optional)

- `GET /api/playground/checkpoints` — JSON `{ checkpoints: [{ id, label, safetensors }], disabled }`
- `GET /api/playground/sae-bundles` — JSON `{ bundles: [{ id, label }], disabled }`
- `POST /api/playground/generate` — body JSON `{ checkpoint_id, prompt, max_new_tokens?, max_input_length? }`
- `POST /api/playground/sae-activations` — body JSON `{ checkpoint_id, sae_id, text, layer, max_length? }` → full SAE hidden matrix per token as `hidden_b64` (standard base64, little-endian float32 row-major `seq_len × hidden_dim`), plus `tokens_raw`, `tokens_display`, `mask`, `meta`. Used by the Playground slider UI.
- `POST /api/playground/feature-heatmap` — legacy HTML export: `{ checkpoint_id, sae_id, text, layer, feature, max_length? }` → `{ html, meta }`

Inference is serialized with a lock (dev / single-user friendly).

### Parquet

- `GET /api/parquet/files`
- `GET /api/parquet/schema?file=<relative parquet path>`
- `GET /api/parquet/rows?file=<path>&offset=0&limit=30&columns=col1,col2`
- `GET /api/parquet/sample?file=<path>&limit=30`

## Performance Notes

- The viewer does not load full parquet files in memory.
- `/api/parquet/schema` reads only metadata (schema/row count/row groups).
- `/api/parquet/rows` reads only required row groups and slices by `offset` + `limit`.
- `/api/parquet/sample` loads a random contiguous slice for fast spot checks.
- Keep page size moderate (for example 20-100 rows) when rows contain long text fields.

## Dependency

- `pyarrow` is required for parquet preview endpoints.
- If missing, `/api/parquet/files` still works, while schema/rows/sample endpoints return an explicit error.

