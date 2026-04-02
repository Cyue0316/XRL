"""Multi-dataset activation extraction for math Parquets under ``datasets/``.

Runs the base model once, iterates sources in order, and fills per-layer buffers
until ``--max-tokens-per-layer`` is reached (same semantics as ``sae.extract_activations``).
"""

from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path

import pyarrow.parquet as pq
import torch

from sae.extract_activations import _build_model, _build_tokenizer, _chunks, _parse_layers
from sae.math_corpus_manifest import DEFAULT_MATH_CORPUS_SOURCES, CorpusSource, infer_text_column


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="sae-extract-math-corpus",
        description="Extract activations by iterating default math Parquet sources under datasets/.",
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Model weights (e.g. checkpoints/<m>/model.safetensors).",
    )
    p.add_argument(
        "--repo-root",
        type=str,
        default="",
        help="Repository root for manifest relative paths. Default: current working directory.",
    )
    p.add_argument(
        "--sources",
        type=str,
        default="default",
        help='Source set: "default" uses sae.math_corpus_manifest.DEFAULT_MATH_CORPUS_SOURCES.',
    )
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=256, help="Tokenizer max length per row.")
    p.add_argument(
        "--layers",
        type=str,
        default="all",
        help='Same as extract_activations: "all" or comma-separated layer indices.',
    )
    p.add_argument("--max-layers", type=int, default=1024)
    p.add_argument(
        "--max-tokens-per-layer",
        type=int,
        default=1_000_000,
        help="Stop appending once each exported layer has this many token rows.",
    )
    p.add_argument(
        "--shuffle-rows",
        action="store_true",
        help="Shuffle rows within each Parquet before taking them (deterministic with --seed).",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--output",
        type=str,
        default="",
        help="Output .pt path. Default: <model>/sae/activations/activations_math_corpus_*.pt",
    )
    return p.parse_args()


def _read_texts_from_parquet(
    path: Path,
    text_column: str,
    *,
    shuffle_rows: bool,
    seed: int,
) -> list[str]:
    pf = pq.ParquetFile(path)
    table = pf.read(columns=[text_column])
    values = table.column(0).to_pylist()
    texts = [str(v) for v in values if v is not None and str(v).strip()]
    if shuffle_rows:
        mix = int.from_bytes(
            hashlib.blake2b(str(path).encode("utf-8"), digest_size=8).digest(),
            "little",
            signed=False,
        )
        rng = random.Random((seed + mix) & 0xFFFFFFFFFFFFFFFF)
        rng.shuffle(texts)
    return texts


def _default_output_path(checkpoint_path: Path) -> Path:
    model_root = checkpoint_path.parent
    return model_root / "sae" / "activations" / "activations_math_corpus_default.pt"


def _resolve_sources(mode: str) -> tuple[CorpusSource, ...]:
    if mode == "default":
        return DEFAULT_MATH_CORPUS_SOURCES
    raise ValueError(f"Unknown --sources {mode!r}; use default.")


def main() -> int:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    repo_root = Path(args.repo_root).expanduser().resolve() if args.repo_root else Path.cwd()
    explicit_layers = _parse_layers(args.layers)
    sources = _resolve_sources(args.sources.strip().lower())

    output_path = Path(args.output).expanduser().resolve() if args.output else _default_output_path(checkpoint_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[sae-math-corpus] checkpoint: {checkpoint_path}")
    print(f"[sae-math-corpus] repo_root: {repo_root}")
    print(f"[sae-math-corpus] sources: {len(sources)} files, max_tokens_per_layer={args.max_tokens_per_layer}")

    print(f"[sae-math-corpus] loading model...")
    model, model_loader_mode = _build_model(checkpoint_path)
    tokenizer, tokenizer_mode = _build_tokenizer(checkpoint_path)
    vocab_size = model.config.vocab_size
    max_layer = model.config.num_hidden_layers - 1
    if explicit_layers:
        layers = explicit_layers
        layers_mode = "explicit"
    else:
        layers = list(range(min(model.config.num_hidden_layers, max(1, args.max_layers))))
        layers_mode = "all"
    for layer_idx in layers:
        if layer_idx < 0 or layer_idx > max_layer:
            raise ValueError(f"Layer index out of range: {layer_idx}, valid [0, {max_layer}]")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"[sae-math-corpus] device: {device}, model_loader: {model_loader_mode}, tokenizer: {tokenizer_mode}")

    per_layer_parts: dict[int, list[torch.Tensor]] = {idx: [] for idx in layers}
    per_layer_tokens: dict[int, int] = {idx: 0 for idx in layers}
    nonpad_token_counts: list[int] = []
    source_logs: list[dict[str, object]] = []

    for src in sources:
        path = (repo_root / src.relpath).resolve()
        if not path.is_file():
            print(f"[sae-math-corpus] skip missing: {path}")
            continue
        pf = pq.ParquetFile(path)
        names = list(pf.schema_arrow.names)
        col = src.text_column or infer_text_column(names)
        if col not in names:
            print(f"[sae-math-corpus] skip (no column {col!r}): {path}")
            continue

        texts = _read_texts_from_parquet(path, col, shuffle_rows=args.shuffle_rows, seed=args.seed)
        if not texts:
            print(f"[sae-math-corpus] skip (no text): {path}")
            continue

        tokens_before = {i: per_layer_tokens[i] for i in layers}
        print(f"[sae-math-corpus] file: {path} rows={len(texts)} column={col!r}")

        with torch.no_grad():
            for batch_texts in _chunks(texts, args.batch_size):
                if all(per_layer_tokens[i] >= args.max_tokens_per_layer for i in layers):
                    break
                if tokenizer is not None:
                    tokenized = tokenizer(
                        batch_texts,
                        padding="max_length",
                        truncation=True,
                        max_length=args.max_length,
                        return_tensors="pt",
                    )
                    input_ids = tokenized["input_ids"].to(device)
                    attention_mask = tokenized["attention_mask"].to(device)
                else:
                    from sae.extract_activations import _tokenize_to_ids

                    hash_tok = [_tokenize_to_ids(t, vocab_size=vocab_size, max_length=args.max_length) for t in batch_texts]
                    input_ids = torch.tensor([x[0] for x in hash_tok], dtype=torch.long, device=device)
                    attention_mask = torch.tensor([x[1] for x in hash_tok], dtype=torch.long, device=device)
                nonpad_token_counts.extend(attention_mask.sum(dim=1).tolist())

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    use_cache=False,
                )
                hidden_states = outputs.hidden_states
                valid_mask = attention_mask.bool().reshape(-1)

                for layer_idx in layers:
                    if per_layer_tokens[layer_idx] >= args.max_tokens_per_layer:
                        continue
                    hs = hidden_states[layer_idx + 1].reshape(-1, model.config.hidden_size)
                    hs = hs[valid_mask]
                    remaining = args.max_tokens_per_layer - per_layer_tokens[layer_idx]
                    if remaining <= 0:
                        continue
                    keep = hs[:remaining].detach().float().cpu()
                    if keep.numel() > 0:
                        per_layer_parts[layer_idx].append(keep)
                        per_layer_tokens[layer_idx] += keep.shape[0]

        tokens_added = {i: per_layer_tokens[i] - tokens_before[i] for i in layers}
        source_logs.append(
            {
                "path": str(path),
                "text_column": col,
                "rows": len(texts),
                "tokens_added_per_layer": tokens_added,
            }
        )

        if all(per_layer_tokens[i] >= args.max_tokens_per_layer for i in layers):
            print("[sae-math-corpus] reached max_tokens_per_layer for all layers; stopping early.")
            break

    activations: dict[str, torch.Tensor] = {}
    for layer_idx in layers:
        if not per_layer_parts[layer_idx]:
            continue
        tensor = torch.cat(per_layer_parts[layer_idx], dim=0)
        activations[f"activations.layer_{layer_idx:02d}"] = tensor
        print(f"[sae-math-corpus] layer {layer_idx:02d} shape: {tuple(tensor.shape)}")

    if not activations:
        raise RuntimeError("No activations collected; raise limits or fix dataset paths.")

    payload = {
        "meta": {
            "kind": "math_corpus_stack",
            "checkpoint": str(checkpoint_path),
            "repo_root": str(repo_root),
            "sources_mode": args.sources,
            "max_length": args.max_length,
            "max_layers": args.max_layers,
            "layers": layers,
            "layers_mode": layers_mode,
            "max_tokens_per_layer": args.max_tokens_per_layer,
            "tokenizer_mode": tokenizer_mode,
            "model_loader_mode": model_loader_mode,
            "shuffle_rows": args.shuffle_rows,
            "seed": args.seed,
            "source_logs": source_logs,
            "avg_nonpad_tokens": float(sum(nonpad_token_counts) / max(1, len(nonpad_token_counts))),
            "max_nonpad_tokens": int(max(nonpad_token_counts) if nonpad_token_counts else 0),
            "device": str(device),
        },
        "activations": activations,
    }
    torch.save(payload, output_path)
    print(f"[sae-math-corpus] saved: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
