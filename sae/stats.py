from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class HistogramConfig:
    bins: int = 60
    max_samples: int = 200000


def _sample_flat_values(tensor: torch.Tensor, max_samples: int) -> np.ndarray:
    flat = tensor.detach().cpu().float().reshape(-1).numpy()
    if flat.size <= max_samples:
        return flat
    rng = np.random.default_rng(seed=0)
    idx = rng.choice(flat.size, size=max_samples, replace=False)
    return flat[idx]


def _tensor_stats(tensor: torch.Tensor) -> dict[str, Any]:
    values = tensor.detach().cpu().float().reshape(-1)
    np_values = values.numpy()

    abs_values = np.abs(np_values)
    zero_ratio = float(np.mean(np_values == 0.0))
    near_zero_ratio = float(np.mean(abs_values < 1e-6))

    return {
        "shape": list(tensor.shape),
        "numel": int(values.numel()),
        "mean": float(np.mean(np_values)),
        "std": float(np.std(np_values)),
        "min": float(np.min(np_values)),
        "max": float(np.max(np_values)),
        "p01": float(np.percentile(np_values, 1)),
        "p50": float(np.percentile(np_values, 50)),
        "p99": float(np.percentile(np_values, 99)),
        "l1_mean": float(np.mean(abs_values)),
        "l2_rms": float(np.sqrt(np.mean(np_values**2))),
        "zero_ratio": zero_ratio,
        "near_zero_ratio": near_zero_ratio,
        "positive_ratio": float(np.mean(np_values > 0)),
    }


def _histogram(tensor: torch.Tensor, cfg: HistogramConfig) -> dict[str, Any]:
    sampled = _sample_flat_values(tensor, cfg.max_samples)
    counts, edges = np.histogram(sampled, bins=cfg.bins)
    return {
        "counts": counts.astype(np.int64).tolist(),
        "edges": edges.astype(np.float64).tolist(),
    }


def _to_2d_for_heatmap(tensor: torch.Tensor) -> torch.Tensor:
    array = tensor.detach().cpu().float()
    if array.ndim == 0:
        return array.reshape(1, 1)
    if array.ndim == 1:
        return array.reshape(1, -1)
    if array.ndim == 2:
        return array
    # Collapse high dimensions while keeping the last axis for readability.
    return array.reshape(-1, array.shape[-1])


def _downsample_2d(array: np.ndarray, max_rows: int = 80, max_cols: int = 80) -> np.ndarray:
    rows, cols = array.shape
    row_step = max(1, int(np.ceil(rows / max_rows)))
    col_step = max(1, int(np.ceil(cols / max_cols)))
    return array[::row_step, ::col_step]


def _heatmap(tensor: torch.Tensor) -> dict[str, Any]:
    matrix = _to_2d_for_heatmap(tensor).numpy()
    matrix = _downsample_2d(matrix)
    return {
        "rows": int(matrix.shape[0]),
        "cols": int(matrix.shape[1]),
        "values": matrix.astype(np.float32).tolist(),
        "min": float(matrix.min()),
        "max": float(matrix.max()),
    }


def _topk_abs(tensor: torch.Tensor, k: int = 10) -> list[dict[str, Any]]:
    flat = tensor.detach().cpu().float().reshape(-1)
    if flat.numel() == 0:
        return []
    k = min(k, flat.numel())
    vals, idx = torch.topk(flat.abs(), k=k)
    raw_vals = flat[idx]
    return [
        {"index": int(idx[i].item()), "value": float(raw_vals[i].item()), "abs": float(vals[i].item())}
        for i in range(k)
    ]


def analyze_tensor(name: str, tensor: torch.Tensor, hist_cfg: HistogramConfig) -> dict[str, Any]:
    return {
        "name": name,
        "stats": _tensor_stats(tensor),
        "histogram": _histogram(tensor, hist_cfg),
        "heatmap": _heatmap(tensor),
        "top_abs": _topk_abs(tensor),
    }


def analyze_collection(
    tensors: dict[str, torch.Tensor],
    max_tensors: int,
    hist_cfg: HistogramConfig,
) -> list[dict[str, Any]]:
    sorted_items = sorted(tensors.items(), key=lambda item: item[0])
    selected = sorted_items[:max_tensors]
    return [analyze_tensor(name, tensor, hist_cfg) for name, tensor in selected]
