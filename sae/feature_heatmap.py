"""Per-token SAE feature activation heatmap (HTML) for a given LLM prompt."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

import torch

from sae.extract_activations import _build_model, _build_tokenizer
from sae.train import SparseAutoencoder


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="sae-feature-heatmap",
        description="Visualize SAE feature k activation per token for one LLM input (HTML).",
    )
    p.add_argument("--checkpoint", type=str, required=True, help="Base LM weights (e.g. model.safetensors path).")
    p.add_argument("--sae", type=str, required=True, help="SAE bundle .pt from sae.train.")
    p.add_argument("--layer", type=int, required=True, help="Transformer block index L (same as extract_activations).")
    p.add_argument("--feature", type=int, required=True, help="Sparse dimension index k (0 <= k < hidden_dim).")
    p.add_argument("--text", type=str, default="", help="Input text (single line or use --text-file).")
    p.add_argument("--text-file", type=str, default="", help="UTF-8 file with prompt text.")
    p.add_argument("--max-length", type=int, default=512, help="Tokenizer max length.")
    p.add_argument(
        "--pad-to-max-length",
        action="store_true",
        help="Pad sequence to max_length (fills with pad token; clutters HTML). Default: no padding, actual length only.",
    )
    p.add_argument(
        "--output",
        type=str,
        default="",
        help="Output .html path. Default: sae/report/feature_heatmap_L<layer>_k<feature>.html",
    )
    p.add_argument(
        "--png",
        type=str,
        default="",
        help="If set, also save a 1xseq matplotlib heatmap PNG to this path.",
    )
    return p.parse_args()


def _load_sae_bundle(path: Path) -> tuple[dict[str, Any], SparseAutoencoder, torch.Tensor, torch.Tensor]:
    raw: Any = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict in SAE bundle, got {type(raw)}")
    meta = raw.get("meta")
    if not isinstance(meta, dict):
        meta = {}

    enc_w = raw["encoder.weight"]
    enc_b = raw["encoder.bias"]
    if not isinstance(enc_w, torch.Tensor) or not isinstance(enc_b, torch.Tensor):
        raise KeyError("SAE bundle must contain encoder.weight and encoder.bias tensors.")
    hidden_dim, input_dim = int(enc_w.shape[0]), int(enc_w.shape[1])
    dec_w = raw["decoder.weight"]
    dec_b = raw["decoder.bias"]
    if dec_w.shape != (input_dim, hidden_dim):
        raise ValueError(f"decoder.weight shape mismatch: {tuple(dec_w.shape)} vs ({input_dim}, {hidden_dim})")

    model = SparseAutoencoder(input_dim=input_dim, hidden_dim=hidden_dim)
    model.load_state_dict(
        {
            "encoder.weight": enc_w,
            "encoder.bias": enc_b,
            "decoder.weight": dec_w,
            "decoder.bias": dec_b,
        },
        strict=True,
    )
    model.eval()

    mean = raw["input_mean"]
    std = raw["input_std"]
    if not isinstance(mean, torch.Tensor) or not isinstance(std, torch.Tensor):
        raise KeyError("SAE bundle must contain input_mean and input_std.")
    mean = mean.float().view(1, -1)
    std = std.float().view(1, -1).clamp_min(1e-6)

    return meta, model, mean, std


def _heat_color(t: float) -> str:
    """Map t in [0,1] to a light yellow -> deep red background (CSS rgb)."""
    t = max(0.0, min(1.0, float(t)))
    # yellow (255,255,200) -> red (220, 40, 40)
    r = int(255 - 35 * t)
    g = int(255 - 215 * t)
    b = int(200 - 160 * t)
    return f"rgb({r},{g},{b})"


def _values_to_colors(values: torch.Tensor, mask: torch.Tensor) -> tuple[list[str | None], float, float]:
    """Normalize valid positions to [0,1] for coloring; padding -> None."""
    valid = mask.bool()
    if valid.sum() == 0:
        return [None] * len(values), 0.0, 0.0
    v = values.detach().float()
    vmin = float(v[valid].min().item())
    vmax = float(v[valid].max().item())
    span = max(vmax - vmin, 1e-8)
    colors: list[str | None] = []
    for i in range(v.shape[0]):
        if not bool(valid[i].item()):
            colors.append(None)
        else:
            colors.append(_heat_color((float(v[i].item()) - vmin) / span))
    return colors, vmin, vmax


def _prettify_token_piece(raw: str) -> str:
    """Turn `tokenizer.convert_ids_to_tokens` pieces into readable text.

    Qwen/GPT-style: ``Ġ`` = space before a word, ``Ċ`` = newline. SentencePiece often uses ``▁``.
    """
    return raw.replace("Ċ", "\n").replace("Ġ", " ").replace("▁", " ")


def _token_inner_html(raw: str) -> str:
    """Escaped HTML for inside a span; newlines become <br/>."""
    pretty = _prettify_token_piece(raw)
    return html.escape(pretty).replace("\n", "<br/>")


def _build_html(
    *,
    tokens: list[str],
    colors: list[str | None],
    values: list[float | None],
    title: str,
    meta_block: dict[str, Any],
    vmin: float,
    vmax: float,
) -> str:
    parts: list[str] = []
    parts.append("<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>")
    parts.append(f"<title>{html.escape(title)}</title>")
    parts.append(
        "<style>"
        "body{font-family:system-ui,Segoe UI,sans-serif;margin:24px;line-height:1.6;background:#fafafa;color:#111;}"
        ".meta{font-size:13px;color:#444;margin-bottom:16px;white-space:pre-wrap;}"
        ".tokens{font-size:15px;line-height:2;word-break:break-all;}"
        "span.tok{padding:2px 4px;margin:1px;border-radius:3px;display:inline-block;border:1px solid #ddd;white-space:pre-wrap;}"
        "span.pad{background:#e8e8e8;color:#888;border-color:#ccc;}"
        ".bar{height:12px;width:180px;border:1px solid #ccc;border-radius:4px;margin:8px 0;"
        "background:linear-gradient(90deg,rgb(255,255,200),rgb(220,40,40));}"
        ".foot{font-size:12px;color:#666;margin-top:24px;max-width:720px;}"
        "</style></head><body>"
    )
    parts.append(f"<h1>{html.escape(title)}</h1>")
    meta_json = html.escape(json.dumps(meta_block, ensure_ascii=False, indent=2))
    parts.append(f"<pre class='meta'>{meta_json}</pre>")
    parts.append("<p>Color scale (valid tokens only):</p>")
    parts.append(f"<div class='bar' title='{vmin:.6g} → {vmax:.6g}'></div>")
    parts.append(f"<p style='font-size:12px'>min={vmin:.6g} max={vmax:.6g} (ReLU activations)</p>")
    parts.append("<div class='tokens'>")
    for tok, col, val in zip(tokens, colors, values):
        inner = _token_inner_html(tok)
        raw_esc = html.escape(tok, quote=True)
        if col is None:
            parts.append(f'<span class="tok pad" title="padding | raw={raw_esc}">{inner}</span>')
        else:
            vtxt = f"{val:.6g}" if val is not None else ""
            vk = html.escape(vtxt, quote=True)
            parts.append(
                f'<span class="tok" style="background-color:{col}" title="h_k={vk} | raw={raw_esc}">{inner}</span>'
            )
    parts.append("</div>")
    parts.append(
        "<div class='foot'>"
        "每个色块对应一个 <strong>子词 token</strong>（BPE/SentencePiece），不是按汉字或英文单词对齐。"
        "页面上已将常见占位符转为可读形式：<code>Ġ</code>→空格、<code>Ċ</code>→换行、<code>▁</code>→空格；鼠标悬停可看原始 piece。"
        "数值为：该层残差经 SAE 的 input_mean/input_std 标准化后，encoder+ReLU 在第 k 维的输出。"
        "这是<strong>局部读数</strong>，不是对输入的梯度归因。"
        "</div>"
    )
    parts.append("</body></html>")
    return "".join(parts)


def compute_sae_hidden_matrix(
    *,
    checkpoint_path: Path,
    sae_path: Path,
    layer_idx: int,
    text: str,
    max_length: int,
    pad_to_max_length: bool = False,
) -> tuple[torch.Tensor, list[str], torch.Tensor, dict[str, Any]]:
    """Run LM + SAE encoder+ReLU once; return full ``hidden`` (seq, hidden_dim) on CPU float32."""
    meta_sae, sae_model, mean, std = _load_sae_bundle(sae_path)

    model, _loader_mode = _build_model(checkpoint_path)
    tokenizer, _tok_mode = _build_tokenizer(checkpoint_path)
    if tokenizer is None:
        raise RuntimeError("Tokenizer required for feature heatmap; place official tokenizer next to checkpoint.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    sae_model.to(device)
    mean = mean.to(device)
    std = std.to(device)

    n_layers = int(model.config.num_hidden_layers)
    if layer_idx < 0 or layer_idx >= n_layers:
        raise ValueError(f"layer {layer_idx} out of range [0, {n_layers})")

    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding="max_length" if pad_to_max_length else False,
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    with torch.no_grad():
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        hs = out.hidden_states[layer_idx + 1]
        x = hs[0]
        x_norm = (x - mean) / std
        _recon, hidden = sae_model(x_norm)
        hidden_cpu = hidden.detach().float().cpu()

    tokens = tokenizer.convert_ids_to_tokens(input_ids[0].tolist())
    mask = attention_mask[0].detach().float().cpu()
    hidden_dim = int(hidden_cpu.shape[1])

    info: dict[str, Any] = {
        "checkpoint": str(checkpoint_path.resolve()),
        "sae_bundle": str(sae_path.resolve()),
        "layer": layer_idx,
        "hidden_dim": hidden_dim,
        "input_dim": sae_model.encoder.in_features,
        "max_length": max_length,
        "pad_to_max_length": pad_to_max_length,
        "seq_len": int(mask.sum().item()),
        "padded_len": int(hidden_cpu.shape[0]),
        "sae_meta_selected_tensor": meta_sae.get("selected_tensor"),
    }
    return hidden_cpu, tokens, mask, info


def compute_feature_per_token(
    *,
    checkpoint_path: Path,
    sae_path: Path,
    layer_idx: int,
    feature_idx: int,
    text: str,
    max_length: int,
    pad_to_max_length: bool = False,
) -> tuple[list[str], torch.Tensor, torch.Tensor, dict[str, Any]]:
    hidden, tokens, mask, info = compute_sae_hidden_matrix(
        checkpoint_path=checkpoint_path,
        sae_path=sae_path,
        layer_idx=layer_idx,
        text=text,
        max_length=max_length,
        pad_to_max_length=pad_to_max_length,
    )
    if feature_idx < 0 or feature_idx >= hidden.shape[1]:
        raise ValueError(f"feature index {feature_idx} out of range [0, {hidden.shape[1]})")
    feat = hidden[:, feature_idx]
    out_info = {**info, "feature_k": feature_idx}
    return tokens, feat, mask, out_info


def main() -> int:
    args = parse_args()
    text = args.text.strip()
    if args.text_file:
        tf = Path(args.text_file).expanduser().resolve()
        text = tf.read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit("Provide non-empty --text or --text-file.")

    ckpt = Path(args.checkpoint).expanduser().resolve()
    sae_path = Path(args.sae).expanduser().resolve()
    out = (
        Path(args.output).expanduser().resolve()
        if args.output
        else Path("sae/report")
        / f"feature_heatmap_L{args.layer}_k{args.feature}.html"
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    tokens, feat, mask, info = compute_feature_per_token(
        checkpoint_path=ckpt,
        sae_path=sae_path,
        layer_idx=args.layer,
        feature_idx=args.feature,
        text=text,
        max_length=args.max_length,
        pad_to_max_length=args.pad_to_max_length,
    )
    info["text_preview"] = text[:800]

    colors, vmin, vmax = _values_to_colors(feat, mask)
    values_list: list[float | None] = []
    for i in range(len(tokens)):
        if not bool(mask[i].item()):
            values_list.append(None)
        else:
            values_list.append(float(feat[i].item()))

    title = f"SAE feature {args.feature} @ layer {args.layer}"
    html_doc = _build_html(
        tokens=tokens,
        colors=colors,
        values=values_list,
        title=title,
        meta_block=info,
        vmin=vmin,
        vmax=vmax,
    )
    out.write_text(html_doc, encoding="utf-8")
    print(f"[sae-feature-heatmap] wrote {out}")

    if args.png:
        try:
            import matplotlib.pyplot as plt
            import numpy as np
        except ImportError:
            print("[sae-feature-heatmap] matplotlib not installed; skipping --png")
        else:
            png_path = Path(args.png).expanduser().resolve()
            png_path.parent.mkdir(parents=True, exist_ok=True)
            seq = feat.numpy()
            m = mask.numpy() > 0.5
            arr = np.where(m, seq, np.nan)
            fig, ax = plt.subplots(figsize=(max(8, len(seq) * 0.12), 2))
            im = ax.imshow(arr[np.newaxis, :], aspect="auto", cmap="YlOrRd", vmin=np.nanmin(arr), vmax=np.nanmax(arr))
            ax.set_yticks([])
            ax.set_xlabel("token index")
            ax.set_title(title)
            plt.colorbar(im, ax=ax, orientation="horizontal", pad=0.35, label="h_k (ReLU)")
            fig.tight_layout()
            fig.savefig(png_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"[sae-feature-heatmap] wrote {png_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
