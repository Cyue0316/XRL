"""Lazy-loaded LLM + SAE feature heatmap for the web playground (used by server.main)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

_cache_lock = threading.Lock()
_inference_lock = threading.Lock()
_model_cache: dict[str, tuple[Any, Any]] = {}


def discover_checkpoints(checkpoints_root: Path) -> list[dict[str, str]]:
    """Entries: id = parent dir of model.safetensors (relative to root)."""
    if not checkpoints_root.exists():
        return []
    out: list[dict[str, str]] = []
    for p in sorted(checkpoints_root.rglob("model.safetensors")):
        try:
            rel_parent = p.parent.relative_to(checkpoints_root)
        except ValueError:
            continue
        rid = rel_parent.as_posix()
        out.append(
            {
                "id": rid,
                "safetensors": (rel_parent / "model.safetensors").as_posix(),
                "label": rid,
            }
        )
    return out


def discover_sae_bundles(checkpoints_root: Path) -> list[dict[str, str]]:
    if not checkpoints_root.exists():
        return []
    out: list[dict[str, str]] = []
    for p in sorted(checkpoints_root.rglob("sae/train/*.pt")):
        try:
            rel = p.relative_to(checkpoints_root)
        except ValueError:
            continue
        rid = rel.as_posix()
        out.append({"id": rid, "label": rid})
    return out


def _get_model_tokenizer(model_dir: Path) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    key = str(model_dir.resolve())
    with _cache_lock:
        hit = _model_cache.get(key)
    if hit is not None:
        return hit

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        torch_dtype="auto",
    )
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    pair = (model, tok)
    with _cache_lock:
        _model_cache[key] = pair
    return pair


def run_generate(
    *,
    checkpoints_root: Path,
    checkpoint_id: str,
    prompt: str,
    max_new_tokens: int,
    max_input_length: int,
) -> dict[str, Any]:
    with _inference_lock:
        return _run_generate_locked(
            checkpoints_root=checkpoints_root,
            checkpoint_id=checkpoint_id,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            max_input_length=max_input_length,
        )


def _run_generate_locked(
    *,
    checkpoints_root: Path,
    checkpoint_id: str,
    prompt: str,
    max_new_tokens: int,
    max_input_length: int,
) -> dict[str, Any]:
    import torch

    model_dir = (checkpoints_root / checkpoint_id).resolve()
    root = checkpoints_root.resolve()
    if root not in model_dir.parents and model_dir != root:
        return {"error": "Invalid checkpoint id."}
    if not model_dir.is_dir():
        return {"error": "Checkpoint directory not found."}

    model, tokenizer = _get_model_tokenizer(model_dir)
    device = next(model.parameters()).device

    enc = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_length,
        padding=False,
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    input_len = enc["input_ids"].shape[1]

    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max(1, min(max_new_tokens, 4096)),
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen_ids = out[0, input_len:]
    continuation = tokenizer.decode(gen_ids, skip_special_tokens=True)
    full_text = tokenizer.decode(out[0], skip_special_tokens=True)

    return {
        "continuation": continuation,
        "full_text": full_text,
        "prompt": prompt,
        "checkpoint_id": checkpoint_id,
    }


# seq * hidden_dim cap (~48 MB float32) to avoid huge JSON payloads in the browser.
PLAYGROUND_MAX_SAE_FLOATS = 12_000_000


def run_sae_activations_json(
    *,
    checkpoints_root: Path,
    checkpoint_id: str,
    sae_id: str,
    layer: int,
    text: str,
    max_length: int,
) -> dict[str, Any]:
    with _inference_lock:
        return _run_sae_activations_locked(
            checkpoints_root=checkpoints_root,
            checkpoint_id=checkpoint_id,
            sae_id=sae_id,
            layer=layer,
            text=text,
            max_length=max_length,
        )


def _run_sae_activations_locked(
    *,
    checkpoints_root: Path,
    checkpoint_id: str,
    sae_id: str,
    layer: int,
    text: str,
    max_length: int,
) -> dict[str, Any]:
    import base64

    import numpy as np

    from sae.feature_heatmap import _prettify_token_piece, compute_sae_hidden_matrix

    ckpt_file = (checkpoints_root / checkpoint_id / "model.safetensors").resolve()
    sae_file = (checkpoints_root / sae_id).resolve()
    root = checkpoints_root.resolve()
    if root not in ckpt_file.parents or not ckpt_file.is_file():
        return {"error": "Invalid checkpoint or missing model.safetensors."}
    if root not in sae_file.parents or sae_file.suffix.lower() != ".pt":
        return {"error": "Invalid SAE bundle path."}

    hidden, tokens, mask, info = compute_sae_hidden_matrix(
        checkpoint_path=ckpt_file,
        sae_path=sae_file,
        layer_idx=layer,
        text=text,
        max_length=max_length,
        pad_to_max_length=False,
    )
    t_len, h_dim = int(hidden.shape[0]), int(hidden.shape[1])
    n_floats = t_len * h_dim
    if n_floats > PLAYGROUND_MAX_SAE_FLOATS:
        return {
            "error": (
                f"SAE 激活矩阵过大 ({n_floats} floats，上限 {PLAYGROUND_MAX_SAE_FLOATS})。"
                "请减小 max_length 或换更小的 SAE hidden_dim。"
            )
        }

    flat = np.ascontiguousarray(hidden.numpy(), dtype=np.float32).tobytes()
    b64 = base64.standard_b64encode(flat).decode("ascii")
    info["text_preview"] = text[:800]
    tokens_display = [_prettify_token_piece(t) for t in tokens]

    return {
        "hidden_b64": b64,
        "seq_len": t_len,
        "hidden_dim": h_dim,
        "num_floats": n_floats,
        "tokens_raw": tokens,
        "tokens_display": tokens_display,
        "mask": [int(x) for x in mask.tolist()],
        "meta": info,
    }


def run_feature_heatmap(
    *,
    checkpoints_root: Path,
    checkpoint_id: str,
    sae_id: str,
    layer: int,
    feature: int,
    text: str,
    max_length: int,
) -> dict[str, Any]:
    with _inference_lock:
        return _run_feature_heatmap_locked(
            checkpoints_root=checkpoints_root,
            checkpoint_id=checkpoint_id,
            sae_id=sae_id,
            layer=layer,
            feature=feature,
            text=text,
            max_length=max_length,
        )


def _run_feature_heatmap_locked(
    *,
    checkpoints_root: Path,
    checkpoint_id: str,
    sae_id: str,
    layer: int,
    feature: int,
    text: str,
    max_length: int,
) -> dict[str, Any]:
    from sae.feature_heatmap import _build_html, _values_to_colors, compute_feature_per_token

    ckpt_file = (checkpoints_root / checkpoint_id / "model.safetensors").resolve()
    sae_file = (checkpoints_root / sae_id).resolve()
    root = checkpoints_root.resolve()
    if root not in ckpt_file.parents or not ckpt_file.is_file():
        return {"error": "Invalid checkpoint or missing model.safetensors."}
    if root not in sae_file.parents or sae_file.suffix.lower() != ".pt":
        return {"error": "Invalid SAE bundle path."}

    tokens, feat, mask, info = compute_feature_per_token(
        checkpoint_path=ckpt_file,
        sae_path=sae_file,
        layer_idx=layer,
        feature_idx=feature,
        text=text,
        max_length=max_length,
        pad_to_max_length=False,
    )
    info["text_preview"] = text[:800]

    colors, vmin, vmax = _values_to_colors(feat, mask)
    values_list: list[float | None] = []
    for i in range(len(tokens)):
        if not bool(mask[i].item()):
            values_list.append(None)
        else:
            values_list.append(float(feat[i].item()))

    title = f"SAE feature {feature} @ layer {layer}"
    html_doc = _build_html(
        tokens=tokens,
        colors=colors,
        values=values_list,
        title=title,
        meta_block=info,
        vmin=vmin,
        vmax=vmax,
    )
    return {"html": html_doc, "meta": info}
