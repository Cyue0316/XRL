from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
from typing import Iterable

import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file as load_safetensors
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sae-extract-activations",
        description="Extract small-batch hidden activations for SAE visualization/training bootstrap.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/smollm2-360m-instruct/model.safetensors",
        help="Path to SmolLM2 safetensors checkpoint.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="datasets/openr1_math/train.parquet",
        help="Parquet dataset file used as text source.",
    )
    parser.add_argument(
        "--text-column",
        type=str,
        default="problem",
        help="Column used as text input for activation extraction.",
    )
    parser.add_argument("--num-samples", type=int, default=64, help="Number of dataset rows to sample.")
    parser.add_argument("--max-length", type=int, default=128, help="Maximum token length per sample.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for model forward.")
    parser.add_argument(
        "--layers",
        type=str,
        default="all",
        help='Comma-separated transformer layer indices to export, or "all" to export every block.',
    )
    parser.add_argument(
        "--max-layers",
        type=int,
        default=1024,
        help="Maximum number of blocks to export when --layers=all.",
    )
    parser.add_argument(
        "--max-tokens-per-layer",
        type=int,
        default=16000,
        help="Maximum number of token activations kept per selected layer.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Output .pt path for extracted activations. If empty, auto-place under checkpoints/<model>/sae/activations/.",
    )
    return parser.parse_args()


def _parse_layers(raw: str) -> list[int]:
    if raw.strip().lower() == "all":
        return []
    values = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not values:
        raise ValueError("At least one layer index is required.")
    return sorted(set(values))


def _hash_token(token: str, vocab_size: int) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, byteorder="little", signed=False)
    return value % vocab_size


def _tokenize_to_ids(text: str, vocab_size: int, max_length: int) -> tuple[list[int], list[int]]:
    tokens = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
    ids = [_hash_token(tok, vocab_size=vocab_size) for tok in tokens[: max(0, max_length - 2)]]
    bos_id = 1
    eos_id = 2
    ids = [bos_id] + ids + [eos_id]
    ids = ids[:max_length]
    attn = [1] * len(ids)
    while len(ids) < max_length:
        ids.append(0)
        attn.append(0)
    return ids, attn


def _read_text_samples(dataset_path: Path, text_column: str, num_samples: int) -> list[str]:
    parquet_file = pq.ParquetFile(dataset_path)
    rows = min(num_samples, parquet_file.metadata.num_rows)
    table = parquet_file.read(columns=[text_column]).slice(0, rows)
    values = table.column(0).to_pylist()
    texts = [str(v) for v in values if v is not None and str(v).strip()]
    if not texts:
        raise ValueError(f"No valid text found in column `{text_column}`.")
    return texts[:num_samples]


def _build_llama_from_safetensors(checkpoint_path: Path) -> LlamaForCausalLM:
    state = load_safetensors(str(checkpoint_path))
    vocab_size, hidden_size = state["model.embed_tokens.weight"].shape
    layer_ids: set[int] = set()
    for key in state:
        if key.startswith("model.layers."):
            layer_ids.add(int(key.split(".")[2]))
    num_hidden_layers = max(layer_ids) + 1
    intermediate_size = state["model.layers.0.mlp.gate_proj.weight"].shape[0]
    q_out_dim = state["model.layers.0.self_attn.q_proj.weight"].shape[0]
    k_out_dim = state["model.layers.0.self_attn.k_proj.weight"].shape[0]

    head_dim = 64
    num_attention_heads = q_out_dim // head_dim
    num_key_value_heads = max(1, k_out_dim // head_dim)

    config: LlamaConfig
    try:
        loaded_cfg = AutoConfig.from_pretrained(checkpoint_path.parent, local_files_only=True)
        if isinstance(loaded_cfg, LlamaConfig):
            config = loaded_cfg
        else:
            raise ValueError(f"Unsupported config type: {type(loaded_cfg)}")
    except Exception:
        config = LlamaConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            max_position_embeddings=2048,
            hidden_act="silu",
            rms_norm_eps=1e-5,
            tie_word_embeddings=True,
        )
    model = LlamaForCausalLM(config)
    missing_keys, unexpected_keys = model.load_state_dict(state, strict=False)
    if unexpected_keys:
        raise RuntimeError(f"Unexpected checkpoint keys: {unexpected_keys[:5]}")
    # lm_head.weight is usually missing because it is tied to embedding weights.
    if missing_keys and any(k != "lm_head.weight" for k in missing_keys):
        raise RuntimeError(f"Missing required keys: {missing_keys[:5]}")
    model.eval()
    return model


def _build_model(checkpoint_path: Path) -> tuple[torch.nn.Module, str]:
    model_root = checkpoint_path.parent
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_root,
            local_files_only=True,
            torch_dtype="auto",
        )
        model.eval()
        return model, "official_auto_model"
    except Exception:
        return _build_llama_from_safetensors(checkpoint_path), "manual_llama_fallback"


def _chunks(seq: list[str], size: int) -> Iterable[list[str]]:
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def _default_output_path(
    checkpoint_path: Path,
    dataset_path: Path,
    text_column: str,
    layers: list[int],
    layers_mode: str,
) -> Path:
    model_root = checkpoint_path.parent
    dataset_tag = f"{dataset_path.parent.name}_{dataset_path.stem}"
    layer_tag = "all" if layers_mode == "all" else "-".join(str(x) for x in layers)
    file_name = f"activations_{dataset_tag}_{text_column}_layers-{layer_tag}.pt"
    return model_root / "sae" / "activations" / file_name


def _build_tokenizer(checkpoint_path: Path):
    model_root = checkpoint_path.parent
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_root, local_files_only=True, use_fast=True)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer, "official"
    except Exception:
        return None, "hash_fallback"


def main() -> int:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    dataset_path = Path(args.dataset).expanduser().resolve()
    explicit_layers = _parse_layers(args.layers)
    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else _default_output_path(
            checkpoint_path=checkpoint_path,
            dataset_path=dataset_path,
            text_column=args.text_column,
            layers=explicit_layers,
            layers_mode=args.layers.strip().lower(),
        ).resolve()
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[sae-extract] reading dataset: {dataset_path}")
    texts = _read_text_samples(dataset_path, text_column=args.text_column, num_samples=args.num_samples)
    print(f"[sae-extract] loaded text samples: {len(texts)}")

    print(f"[sae-extract] building model from: {checkpoint_path}")
    model, model_loader_mode = _build_model(checkpoint_path)
    vocab_size = model.config.vocab_size
    tokenizer, tokenizer_mode = _build_tokenizer(checkpoint_path)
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
    print(f"[sae-extract] device: {device}")

    per_layer_parts: dict[int, list[torch.Tensor]] = {idx: [] for idx in layers}
    per_layer_tokens: dict[int, int] = {idx: 0 for idx in layers}
    nonpad_token_counts: list[int] = []

    with torch.no_grad():
        for batch_texts in _chunks(texts, args.batch_size):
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
                hs = hidden_states[layer_idx + 1].reshape(-1, model.config.hidden_size)
                hs = hs[valid_mask]
                remaining = args.max_tokens_per_layer - per_layer_tokens[layer_idx]
                if remaining <= 0:
                    continue
                keep = hs[:remaining].detach().float().cpu()
                if keep.numel() > 0:
                    per_layer_parts[layer_idx].append(keep)
                    per_layer_tokens[layer_idx] += keep.shape[0]

    activations: dict[str, torch.Tensor] = {}
    for layer_idx in layers:
        if not per_layer_parts[layer_idx]:
            continue
        tensor = torch.cat(per_layer_parts[layer_idx], dim=0)
        activations[f"activations.layer_{layer_idx:02d}"] = tensor
        print(f"[sae-extract] layer {layer_idx:02d} shape: {tuple(tensor.shape)}")

    if not activations:
        raise RuntimeError("No activations collected; please increase num-samples or max-tokens-per-layer.")

    payload = {
        "meta": {
            "checkpoint": str(checkpoint_path),
            "dataset": str(dataset_path),
            "text_column": args.text_column,
            "num_samples": len(texts),
            "max_length": args.max_length,
            "max_layers": args.max_layers,
            "layers": layers,
            "layers_mode": layers_mode,
            "max_tokens_per_layer": args.max_tokens_per_layer,
            "tokenizer_mode": tokenizer_mode,
            "avg_nonpad_tokens": float(sum(nonpad_token_counts) / max(1, len(nonpad_token_counts))),
            "max_nonpad_tokens": int(max(nonpad_token_counts) if nonpad_token_counts else 0),
            "sample_previews": [t[:240] for t in texts[:3]],
            "model_loader_mode": model_loader_mode,
            "device": str(device),
        },
        "activations": activations,
    }
    torch.save(payload, output_path)
    print(f"[sae-extract] saved: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
