"""Offline bridge from XRL rollout JSONL and HF checkpoints to Jacobian Lens."""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Iterable, Sequence

from xrl_analysis.adapters import JacobianLensAdapter
from xrl_analysis.artifacts import write_jsonl
from xrl_analysis.identity import canonical_fingerprint


def _expand_inputs(inputs: Iterable[Path | str]) -> list[Path]:
    paths = []
    for value in inputs:
        expanded = sorted(glob.glob(str(Path(value).expanduser())))
        if expanded:
            paths.extend(Path(path).resolve() for path in expanded)
        else:
            path = Path(value).expanduser().resolve()
            if not path.exists():
                raise FileNotFoundError(path)
            paths.append(path)
    return paths


def load_anchor_prompts(
    inputs: Iterable[Path | str],
    fields: Sequence[str] = ("input", "output"),
    limit: int | None = None,
) -> list[str]:
    """Load deterministic, de-duplicated prompts from XRL rollout JSONL."""

    if not fields:
        raise ValueError("at least one text field is required")
    prompts = []
    seen = set()
    for path in _expand_inputs(inputs):
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON at {path}:{line_number}") from exc
                parts = [str(record[field]) for field in fields if record.get(field) is not None]
                if not parts:
                    continue
                prompt = "\n".join(parts)
                if prompt in seen:
                    continue
                seen.add(prompt)
                prompts.append(prompt)
                if limit is not None and len(prompts) >= limit:
                    return prompts
    if not prompts:
        raise ValueError("no prompts found in the supplied rollout JSONL files")
    return prompts


def fit_from_xrl_rollouts(
    model_path: Path | str,
    rollout_jsonl: Iterable[Path | str],
    output_path: Path | str,
    source_layers: Sequence[int] | None = None,
    tokenizer_path: Path | str | None = None,
    fields: Sequence[str] = ("input", "output"),
    prompt_limit: int | None = 100,
    device_map: str = "auto",
    dtype: str = "bfloat16",
    dim_batch: int = 8,
    max_seq_len: int = 128,
    skip_first: int = 16,
    checkpoint_every: int | None = 10,
    trust_remote_code: bool = False,
):
    """Fit and save a Jacobian lens against an XRL anchor corpus."""

    from transformers import AutoTokenizer

    from xrl_analysis.sae.data import digest
    from xrl_analysis.sae.model_io import local_model, model_fingerprint

    if trust_remote_code:
        raise ValueError("offline lens fitting does not execute remote model code")

    rollout_inputs = list(rollout_jsonl)
    prompts = load_anchor_prompts(rollout_inputs, fields=fields, limit=prompt_limit)
    model_name = str(Path(model_path).expanduser())
    tokenizer_name = str(Path(tokenizer_path).expanduser()) if tokenizer_path is not None else model_name
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, local_files_only=True, trust_remote_code=False)
    # The reference fitter is single-device. Retain the public auto default.
    if device_map == "auto":
        import torch
        device_map = "cuda" if torch.cuda.is_available() else "cpu"
    model = local_model(model_name, device_map, dtype, attention="eager")

    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fit_checkpoint = destination.with_suffix(destination.suffix + ".fit-checkpoint.pt")
    if destination.exists() or fit_checkpoint.exists() or destination.with_suffix(destination.suffix + ".manifest.jsonl").exists():
        raise FileExistsError("lens output/checkpoint already exists; choose a fresh path")
    adapter = JacobianLensAdapter()
    lens = adapter.fit(
        model,
        prompts,
        tokenizer=tokenizer,
        source_layers=source_layers,
        dim_batch=dim_batch,
        max_seq_len=max_seq_len,
        skip_first=skip_first,
        checkpoint_path=fit_checkpoint,
        checkpoint_every=checkpoint_every,
    )
    lens.save(str(destination))
    manifest = {
        "schema_version": 1,
        "model_path": model_name,
        "model_fingerprint": model_fingerprint(model_name),
        "tokenizer_path": tokenizer_name,
        "source_layers": list(lens.source_layers),
        "n_prompts": int(lens.n_prompts),
        "prompt_fingerprint": canonical_fingerprint(prompts),
        "rollout_jsonl": [str(path) for path in _expand_inputs(rollout_inputs)],
        "lens_path": str(destination),
        "lens_sha256": digest(destination),
        "hook_convention": "zero-based decoder layer post-residual",
        "fit_checkpoint": str(fit_checkpoint),
    }
    write_jsonl(destination.with_suffix(destination.suffix + ".manifest.jsonl"), [manifest])
    return lens
