from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _is_tensor_like(value: Any) -> bool:
    return isinstance(value, (torch.Tensor, np.ndarray))


def _to_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu()
    elif isinstance(value, np.ndarray):
        tensor = torch.from_numpy(value)
    else:
        raise TypeError(f"Unsupported tensor value type: {type(value)}")
    if not tensor.dtype.is_floating_point:
        tensor = tensor.float()
    return tensor


def _extract_tensors(obj: Any, prefix: str = "") -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    if _is_tensor_like(obj):
        key = prefix or "tensor"
        tensors[key] = _to_tensor(obj)
        return tensors

    if isinstance(obj, dict):
        for key, value in obj.items():
            next_prefix = f"{prefix}.{key}" if prefix else str(key)
            tensors.update(_extract_tensors(value, next_prefix))
    elif isinstance(obj, (list, tuple)):
        for idx, value in enumerate(obj):
            next_prefix = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
            tensors.update(_extract_tensors(value, next_prefix))
    return tensors


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def _extract_metadata(obj: Any) -> dict[str, Any] | None:
    if isinstance(obj, dict) and isinstance(obj.get("meta"), dict):
        return _json_safe(obj["meta"])
    return None


def _load_safetensors(path: Path) -> dict[str, torch.Tensor]:
    try:
        from safetensors.torch import load_file
    except ImportError as exc:
        raise RuntimeError(
            "Loading .safetensors requires `safetensors` package. "
            "Install it via `pip install safetensors`."
        ) from exc
    return {name: tensor.detach().cpu() for name, tensor in load_file(str(path)).items()}


def _load_safetensors_directory(path: Path) -> dict[str, torch.Tensor]:
    index_path = path / "model.safetensors.index.json"
    if not index_path.exists():
        # Fall back to any single safetensors file in the directory.
        safetensors_files = sorted(path.glob("*.safetensors"))
        if len(safetensors_files) == 1:
            return _load_safetensors(safetensors_files[0])
        raise FileNotFoundError(
            f"Could not find model.safetensors.index.json or a single safetensors file in {path}"
        )

    try:
        from safetensors.torch import load_file
    except ImportError as exc:
        raise RuntimeError(
            "Loading sharded safetensors requires `safetensors` package. "
            "Install it via `pip install safetensors`."
        ) from exc

    index = json.loads(index_path.read_text())
    weight_map = index.get("weight_map", {})
    shard_to_names: dict[str, list[str]] = {}
    for tensor_name, shard_name in weight_map.items():
        shard_to_names.setdefault(shard_name, []).append(tensor_name)

    tensors: dict[str, torch.Tensor] = {}
    for shard_name in sorted(shard_to_names):
        shard_path = path / shard_name
        shard_tensors = load_file(str(shard_path))
        for tensor_name in shard_to_names[shard_name]:
            tensors[tensor_name] = shard_tensors[tensor_name].detach().cpu()
    return tensors


def load_tensor_bundle(path: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, Any] | None]:
    file_path = Path(path).expanduser().resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"File does not exist: {file_path}")

    if file_path.is_dir():
        if (file_path / "model.safetensors.index.json").exists() or len(list(file_path.glob("*.safetensors"))) == 1:
            tensors = _load_safetensors_directory(file_path)
        else:
            raise ValueError(
                f"Directory loading currently expects a single safetensors file or model.safetensors.index.json: {file_path}"
            )
        if not tensors:
            raise ValueError(f"No tensor-like objects found in: {file_path}")
        return tensors, None

    suffix = file_path.suffix.lower()
    metadata: dict[str, Any] | None = None
    if suffix == ".safetensors":
        loaded: Any = _load_safetensors(file_path)
    elif suffix == ".npz":
        npz = np.load(file_path, allow_pickle=False)
        loaded = {name: npz[name] for name in npz.files}
    elif suffix == ".npy":
        loaded = {"array": np.load(file_path, allow_pickle=False)}
    else:
        loaded = torch.load(file_path, map_location="cpu")
    metadata = _extract_metadata(loaded)

    tensors = _extract_tensors(loaded)
    if not tensors:
        raise ValueError(f"No tensor-like objects found in: {file_path}")
    return tensors, metadata


def load_tensors(path: str | Path) -> dict[str, torch.Tensor]:
    tensors, _ = load_tensor_bundle(path)
    return tensors


def filter_tensor_names(
    tensors: dict[str, torch.Tensor],
    includes: list[str] | None = None,
    excludes: list[str] | None = None,
) -> dict[str, torch.Tensor]:
    includes = includes or []
    excludes = excludes or []

    filtered: dict[str, torch.Tensor] = {}
    for name, tensor in tensors.items():
        if includes and not any(p in name for p in includes):
            continue
        if excludes and any(p in name for p in excludes):
            continue
        filtered[name] = tensor
    return filtered
