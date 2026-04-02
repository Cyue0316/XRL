from __future__ import annotations

import argparse
from pathlib import Path

from transformers import AutoConfig

from sae.loader import filter_tensor_names, load_tensor_bundle
from sae.report import write_report
from sae.stats import HistogramConfig, analyze_collection


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sae-viz",
        description="Visualize SAE-like weights and activations into an offline HTML report.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        nargs="+",
        required=True,
        help="Checkpoint/state_dict files (.pt/.pth/.bin/.ckpt/.npz/.npy/.safetensors).",
    )
    parser.add_argument(
        "--activations",
        type=str,
        nargs="*",
        default=[],
        help="Activation tensor files with same supported formats as --checkpoint.",
    )
    parser.add_argument(
        "--include",
        type=str,
        nargs="*",
        default=[],
        help="Keep tensor names that contain any of these substrings.",
    )
    parser.add_argument(
        "--exclude",
        type=str,
        nargs="*",
        default=[],
        help="Drop tensor names that contain any of these substrings.",
    )
    parser.add_argument("--max-tensors", type=int, default=1024, help="Maximum tensors per section.")
    parser.add_argument("--bins", type=int, default=60, help="Histogram bin count.")
    parser.add_argument(
        "--output",
        type=str,
        default="sae/report/sae_report.html",
        help="Output HTML path.",
    )
    parser.add_argument("--title", type=str, default="SAE Visualization Report", help="Report title.")
    return parser.parse_args()


def _safe_int(value: object | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except Exception:
        return None


def _resolve_model_root(checkpoint_path: Path, bundle_meta: dict[str, object] | None) -> Path:
    if isinstance(bundle_meta, dict):
        source_meta = bundle_meta.get("source_metadata")
        if isinstance(source_meta, dict):
            source_checkpoint = source_meta.get("checkpoint")
            if isinstance(source_checkpoint, str) and source_checkpoint:
                return Path(source_checkpoint).expanduser().resolve().parent
        checkpoint_value = bundle_meta.get("checkpoint")
        if isinstance(checkpoint_value, str) and checkpoint_value:
            return Path(checkpoint_value).expanduser().resolve().parent
    return checkpoint_path.parent


def _build_structure_meta(checkpoint_path: Path, bundle_meta: dict[str, object] | None = None) -> dict[str, object]:
    model_root = _resolve_model_root(checkpoint_path, bundle_meta)
    meta: dict[str, object] = {
        "source_file": str(checkpoint_path),
        "source_name": checkpoint_path.name,
        "model_root": str(model_root),
    }
    try:
        cfg = AutoConfig.from_pretrained(model_root, local_files_only=True)
    except Exception as exc:
        meta["config_error"] = str(exc)
        return meta

    def pick(*names: str) -> int | None:
        for name in names:
            value = getattr(cfg, name, None)
            ivalue = _safe_int(value)
            if ivalue is not None:
                return ivalue
        return None

    layer_count = pick("num_hidden_layers", "n_layer", "num_layers")
    hidden_size = pick("hidden_size", "n_embd", "d_model")
    intermediate_size = pick("intermediate_size", "n_inner", "ffn_dim")
    num_attention_heads = pick("num_attention_heads", "n_head", "num_heads")
    num_key_value_heads = pick("num_key_value_heads", "num_kv_heads")

    meta.update(
        {
            "config_class": cfg.__class__.__name__,
            "model_type": getattr(cfg, "model_type", None),
            "architectures": list(getattr(cfg, "architectures", []) or []),
            "layer_count": layer_count,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_attention_heads": num_attention_heads,
            "num_key_value_heads": num_key_value_heads,
            "vocab_size": _safe_int(getattr(cfg, "vocab_size", None)),
            "max_position_embeddings": _safe_int(getattr(cfg, "max_position_embeddings", None)),
        }
    )
    return meta


def _merge_tensors(
    paths: list[str],
    include_structure: bool = False,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    merged: dict[str, object] = {}
    sources: list[dict[str, object]] = []
    for raw_path in paths:
        path = Path(raw_path).expanduser().resolve()
        loaded, metadata = load_tensor_bundle(path)
        structure_meta = _build_structure_meta(path, metadata) if include_structure else None
        for name, tensor in loaded.items():
            merged[f"{path.name}:{name}"] = tensor
        if metadata:
            sources.append(
                {
                    "source_file": str(path),
                    "source_name": path.name,
                    "meta": metadata,
                }
            )
        if structure_meta is not None:
            sources.append(
                {
                    "source_file": str(path),
                    "source_name": path.name,
                    "meta": structure_meta,
                }
            )
    return merged, sources


def main() -> int:
    args = parse_args()

    weight_tensors, weight_sources = _merge_tensors(args.checkpoint, include_structure=True)
    activation_tensors, activation_sources = _merge_tensors(args.activations) if args.activations else ({}, [])

    weight_tensors = filter_tensor_names(weight_tensors, includes=args.include, excludes=args.exclude)
    activation_tensors = filter_tensor_names(activation_tensors, includes=args.include, excludes=args.exclude)

    if not weight_tensors and not activation_tensors:
        raise ValueError("No tensors left after include/exclude filtering.")

    hist_cfg = HistogramConfig(bins=args.bins)
    weight_items = analyze_collection(weight_tensors, max_tensors=args.max_tensors, hist_cfg=hist_cfg)
    activation_items = analyze_collection(activation_tensors, max_tensors=args.max_tensors, hist_cfg=hist_cfg)

    output_path = write_report(
        output_path=args.output,
        title=args.title,
        weight_items=weight_items,
        activation_items=activation_items,
        weight_sources=weight_sources,
        activation_sources=activation_sources,
    )
    print(f"[sae-viz] report written: {output_path}")
    return 0
