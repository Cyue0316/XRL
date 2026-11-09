"""Fixed-text output dynamics for EXP-006 D1.

The module deliberately separates three operations:

``build-bank``
    Freeze deterministic responses and token targets from a baseline rollout.
``score``
    Teacher-force the exact same token bank through one local HF checkpoint.
``compare``
    Join two score files and summarize checkpoint-interval changes.

This is a D1 measurement tool.  It does not reconstruct per-prompt AdamW
updates and must not be presented as the D2 signed-transfer experiment.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import errno
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from xrl_analysis.identity import canonical_fingerprint, canonical_json, make_sample_id


DIFFICULTY_ORDER = ("intractable", "hard", "frontier-hard", "frontier-easy", "easy")
SCHEMA_VERSION = 1


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"JSONL input is unavailable: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"expected a JSON object at {path}:{line_number}")
            records.append(value)
    if not records:
        raise ValueError(f"JSONL input contains no records: {path}")
    return records


def _publish_new(temporary: Path, destination: Path) -> None:
    # COSEC: publish-by-refusal keeps existing results immutable. Some network
    # mounts reject hard links entirely (ENOSYS/EOPNOTSUPP); fall back there to
    # the same existence-checked guard with an atomic rename instead.
    try:
        os.link(temporary, destination)
    except OSError as error:
        if error.errno not in (errno.ENOSYS, errno.EOPNOTSUPP):
            raise
        if destination.exists():
            raise FileExistsError(f"output already exists: {destination}") from error
        os.replace(temporary, destination)


def _atomic_write_text_new(path: Path, payload: str) -> None:
    """Create a new file atomically and refuse accidental result replacement."""

    destination = path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".tmp.{os.getpid()}")
    if destination.exists():
        raise FileExistsError(f"output already exists: {destination}")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        # COSEC: refuse replacing an existing experiment result; this guards
        # against an output path typo silently corrupting a frozen bank.
        if destination.exists():
            raise FileExistsError(f"output appeared while writing: {destination}")
        _publish_new(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _write_jsonl_new(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    _atomic_write_text_new(path, "".join(canonical_json(dict(record)) + "\n" for record in records))


def _write_parquet_new(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    import pandas as pd

    destination = path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"output already exists: {destination}")
    temporary = destination.with_name(destination.name + f".tmp.{os.getpid()}")
    try:
        pd.DataFrame([dict(record) for record in records]).to_parquet(temporary, index=False)
        # COSEC: publish-by-refusal so an existing result is never replaced.
        _publish_new(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def freeze_probe_rows(
    frame: Any,
    *,
    per_layer: int,
    selection_seed: int,
    layers: Sequence[str] = ("hard", "frontier-hard", "frontier-easy", "easy"),
) -> tuple[Any, dict[str, Any]]:
    """Select a stable, difficulty-balanced probe with exact-prompt family isolation."""

    import pandas as pd

    if per_layer < 1:
        raise ValueError("per_layer must be positive")
    required = {"difficulty_layer", "data_source", "extra_info", "prompt"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"probe parquet is missing columns: {missing}")
    working = frame.copy().reset_index(drop=True)

    def identity(row: Any) -> str:
        existing = row.get("sample_id")
        if isinstance(existing, str) and existing:
            return existing
        extra = row["extra_info"]
        if not isinstance(extra, Mapping) or "index" not in extra:
            raise ValueError("extra_info.index is required to reconstruct sample_id")
        prompt = [dict(message) for message in row["prompt"]]
        return make_sample_id(str(row["data_source"]), int(extra["index"]), prompt=prompt)

    working["sample_id"] = working.apply(identity, axis=1)
    if working["sample_id"].duplicated().any():
        raise ValueError("probe parquet contains duplicate sample_id values")
    # Exact prompt equality is the only automatic family merge.  Near-duplicate
    # review remains a separate, human-audited gate in the experiment protocol.
    working["family_id"] = working["prompt"].map(
        lambda prompt: "xrl:family:" + canonical_fingerprint(prompt, length=24)
    )
    working["_selection_key"] = working["sample_id"].map(
        lambda sample_id: canonical_fingerprint(
            {"selection_seed": int(selection_seed), "sample_id": sample_id}
        )
    )
    selected_positions: list[int] = []
    counts: dict[str, int] = {}
    for layer in layers:
        candidates = working[working["difficulty_layer"] == layer].sort_values(
            ["_selection_key", "sample_id"]
        )
        candidates = candidates.drop_duplicates("family_id", keep="first")
        chosen = candidates.head(per_layer)
        counts[layer] = int(len(chosen))
        selected_positions.extend(chosen.index.tolist())
    selected = working.loc[selected_positions].sort_values(
        ["difficulty_layer", "_selection_key", "sample_id"]
    )
    selected = selected.drop(columns=["_selection_key"]).reset_index(drop=True)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "artifact": "difficulty-balanced-fixed-probe",
        "selection_seed": int(selection_seed),
        "per_layer_target": int(per_layer),
        "layers": list(layers),
        "counts": counts,
        "sample_count": int(len(selected)),
        "family_count": int(selected["family_id"].nunique()),
        "family_rule": "exact canonical prompt fingerprint only; near-duplicate audit pending",
        "probe_id": canonical_fingerprint(
            {
                "selection_seed": int(selection_seed),
                "sample_ids": selected["sample_id"].tolist(),
            }
        ),
    }
    return selected, manifest


def _require_text(record: Mapping[str, Any], field: str) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"rollout record has no non-empty {field!r}")
    return value


def _tokenizer_contract(tokenizer: Any) -> dict[str, Any]:
    return {
        "name_or_path": str(getattr(tokenizer, "name_or_path", "")),
        "class": tokenizer.__class__.__name__,
        "vocab_size": int(len(tokenizer)),
        "bos_token_id": getattr(tokenizer, "bos_token_id", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
        "pad_token_id": getattr(tokenizer, "pad_token_id", None),
        "chat_template": getattr(tokenizer, "chat_template", None),
    }


def tokenize_fixed_response(tokenizer: Any, prompt_text: str, response_text: str) -> tuple[list[int], int]:
    """Tokenize a fixed prompt/response without guessing a boundary.

    The complete text must begin with exactly the tokenization of the prompt.
    Tokenizers that merge across the boundary are rejected; callers should
    rebuild the bank from original token IDs rather than silently changing it.
    """

    prompt_ids = list(tokenizer.encode(prompt_text, add_special_tokens=False))
    input_ids = list(tokenizer.encode(prompt_text + response_text, add_special_tokens=False))
    if input_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(
            "prompt tokens are not a prefix of prompt+response tokens; use original token IDs "
            "or an explicitly verified prompt/response join rule"
        )
    if len(input_ids) <= len(prompt_ids):
        raise ValueError("response has no scorable tokens")
    if not prompt_ids:
        raise ValueError("prompt has no tokens; target token at position zero cannot be scored")
    return input_ids, len(prompt_ids)


def select_fixed_responses(
    records: Sequence[Mapping[str, Any]],
    *,
    max_per_sample: int = 2,
) -> list[Mapping[str, Any]]:
    """Select responses before checkpoint scoring, deterministically by identity."""

    if max_per_sample < 1:
        raise ValueError("max_per_sample must be positive")
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        sample_id = _require_text(record, "sample_id")
        _require_text(record, "input")
        _require_text(record, "output")
        grouped[sample_id].append(record)

    selected: list[Mapping[str, Any]] = []
    for sample_id in sorted(grouped):
        unique: dict[str, Mapping[str, Any]] = {}
        for record in grouped[sample_id]:
            output = _require_text(record, "output")
            key = canonical_fingerprint(
                {
                    "trajectory_id": record.get("trajectory_id"),
                    "output": output,
                    "score": record.get("score"),
                }
            )
            # Among identical outputs keep the smallest identity key, so the choice
            # (and hence response_id/bank_id) does not depend on input line order.
            if output not in unique or str(key) < str(unique[output]["_selection_key"]):
                unique[output] = {**record, "_selection_key": key}
        ordered = sorted(unique.values(), key=lambda item: str(item["_selection_key"]))
        correct = [item for item in ordered if float(item.get("score", 0.0)) > 0.0]
        incorrect = [item for item in ordered if float(item.get("score", 0.0)) <= 0.0]
        picks: list[Mapping[str, Any]] = []
        if correct and incorrect and max_per_sample >= 2:
            picks.extend((correct[0], incorrect[0]))
        else:
            picks.extend(ordered[:max_per_sample])
        selected.extend(picks[:max_per_sample])
    return selected


def build_bank_records(
    rollouts: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_per_sample: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    contract = _tokenizer_contract(tokenizer)
    tokenizer_id = canonical_fingerprint(contract)
    selected = select_fixed_responses(rollouts, max_per_sample=max_per_sample)
    records: list[dict[str, Any]] = []
    for source in selected:
        prompt_text = _require_text(source, "input")
        response_text = _require_text(source, "output")
        input_ids, response_start = tokenize_fixed_response(tokenizer, prompt_text, response_text)
        sample_id = _require_text(source, "sample_id")
        response_id = "xrl:response:" + canonical_fingerprint(
            {
                "sample_id": sample_id,
                "trajectory_id": source.get("trajectory_id"),
                "prompt_text": prompt_text,
                "response_text": response_text,
                "tokenizer_id": tokenizer_id,
            },
            length=24,
        )
        target_indices = list(range(response_start, len(input_ids)))
        records.append(
            {
                "schema_version": SCHEMA_VERSION,
                "response_id": response_id,
                "sample_id": sample_id,
                "trajectory_id": source.get("trajectory_id"),
                "difficulty_initial": source.get("difficulty_layer"),
                "data_source": source.get("data_source"),
                "source_index": source.get("index"),
                "source_score": float(source.get("score", 0.0)),
                "prompt_text": prompt_text,
                "response_text": response_text,
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "response_start": response_start,
                "response_content_target_indices": target_indices,
                "token_origin": "reconstructed_from_rollout_text",
                "tokenizer_id": tokenizer_id,
            }
        )
    bank_payload = {
        "schema_version": SCHEMA_VERSION,
        "tokenizer": contract,
        "tokenizer_id": tokenizer_id,
        "records": records,
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "artifact": "fixed-response-token-bank",
        "tokenizer": contract,
        "tokenizer_id": tokenizer_id,
        "bank_id": canonical_fingerprint(bank_payload),
        "response_count": len(records),
        "sample_count": len({record["sample_id"] for record in records}),
        "difficulty_counts": {
            layer: len({record["sample_id"] for record in records if record["difficulty_initial"] == layer})
            for layer in DIFFICULTY_ORDER
        },
        "target_contract": "logits[j-1] predicts input_ids[j] for every response target index j",
    }
    for record in records:
        record["bank_id"] = manifest["bank_id"]
    return records, manifest


@dataclass(frozen=True)
class ScoreRow:
    response_id: str
    sample_id: str
    difficulty_initial: str | None
    source_score: float
    target_token_count: int
    mean_logp: float
    sum_logp: float
    mean_target_logit: float
    mean_logsumexp: float
    bank_id: str
    checkpoint_id: str


def score_bank_records(
    model: Any,
    records: Sequence[Mapping[str, Any]],
    *,
    checkpoint_id: str,
    device: Any,
) -> list[ScoreRow]:
    import torch

    model.eval()
    rows: list[ScoreRow] = []
    with torch.inference_mode():
        for record in records:
            input_ids = torch.tensor([record["input_ids"]], dtype=torch.long, device=device)
            attention_mask = torch.tensor([record["attention_mask"]], dtype=torch.long, device=device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[0].float()
            indices = torch.tensor(record["response_content_target_indices"], dtype=torch.long, device=device)
            if indices.numel() == 0 or int(indices.min()) < 1 or int(indices.max()) >= input_ids.shape[1]:
                raise ValueError(f"invalid target indices for response {record['response_id']}")
            prediction_positions = indices - 1
            target_ids = input_ids[0, indices]
            selected_logits = logits[prediction_positions]
            target_logits = selected_logits.gather(1, target_ids[:, None]).squeeze(1)
            normalizers = torch.logsumexp(selected_logits, dim=-1)
            logp = target_logits - normalizers
            if not torch.isfinite(logp).all():
                raise ValueError(f"non-finite log probability for response {record['response_id']}")
            rows.append(
                ScoreRow(
                    response_id=str(record["response_id"]),
                    sample_id=str(record["sample_id"]),
                    difficulty_initial=record.get("difficulty_initial"),
                    source_score=float(record.get("source_score", 0.0)),
                    target_token_count=int(indices.numel()),
                    mean_logp=float(logp.mean().cpu()),
                    sum_logp=float(logp.sum().cpu()),
                    mean_target_logit=float(target_logits.mean().cpu()),
                    mean_logsumexp=float(normalizers.mean().cpu()),
                    bank_id=str(record["bank_id"]),
                    checkpoint_id=str(checkpoint_id),
                )
            )
    return rows


def _mean_response_logp(model: Any, record: Mapping[str, Any], device: Any) -> Any:
    import torch

    input_ids = torch.tensor([record["input_ids"]], dtype=torch.long, device=device)
    attention_mask = torch.tensor([record["attention_mask"]], dtype=torch.long, device=device)
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[0].float()
    indices = torch.tensor(record["response_content_target_indices"], dtype=torch.long, device=device)
    if indices.numel() == 0 or int(indices.min()) < 1 or int(indices.max()) >= input_ids.shape[1]:
        raise ValueError(f"invalid target indices for response {record['response_id']}")
    selected_logits = logits[indices - 1]
    target_ids = input_ids[0, indices]
    return (
        selected_logits.gather(1, target_ids[:, None]).squeeze(1)
        - torch.logsumexp(selected_logits, dim=-1)
    ).mean()


def linearize_bank_records(
    old_model: Any,
    new_model: Any,
    records: Sequence[Mapping[str, Any]],
    *,
    old_checkpoint_id: str,
    new_checkpoint_id: str,
    device: Any,
    parameter_prefixes: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Calculate actual ΔF and the first-order prediction <grad F, Δtheta>.

    Both models must use the same architecture and be resident on ``device``.
    ``named_parameters`` removes duplicate tied-parameter objects by default,
    preventing double counting of shared embeddings/output weights.
    """

    import torch

    old_parameters = dict(old_model.named_parameters())
    new_parameters = dict(new_model.named_parameters())
    if old_parameters.keys() != new_parameters.keys():
        missing_new = sorted(old_parameters.keys() - new_parameters.keys())[:5]
        missing_old = sorted(new_parameters.keys() - old_parameters.keys())[:5]
        raise ValueError(
            f"model parameter names differ; missing_new={missing_new}, missing_old={missing_old}"
        )
    selected_names = [
        name
        for name in old_parameters
        if not parameter_prefixes or any(name.startswith(prefix) for prefix in parameter_prefixes)
    ]
    if not selected_names:
        raise ValueError("parameter prefix selection matched no parameters")
    for name in selected_names:
        if old_parameters[name].shape != new_parameters[name].shape:
            raise ValueError(f"parameter shape differs for {name}")

    old_model.eval()
    new_model.eval()
    output: list[dict[str, Any]] = []
    for record in records:
        old_model.zero_grad(set_to_none=True)
        old_value = _mean_response_logp(old_model, record, device)
        old_value.backward()
        prediction = torch.zeros((), dtype=torch.float64, device=device)
        for name in selected_names:
            parameter = old_parameters[name]
            if parameter.grad is None:
                continue
            delta = new_parameters[name].detach() - parameter.detach()
            prediction += torch.sum(parameter.grad.detach().double() * delta.double())
        with torch.inference_mode():
            new_value = _mean_response_logp(new_model, record, device)
        actual = float((new_value.detach() - old_value.detach()).cpu())
        predicted = float(prediction.cpu())
        output.append(
            {
                "response_id": str(record["response_id"]),
                "sample_id": str(record["sample_id"]),
                "difficulty_initial": record.get("difficulty_initial"),
                "bank_id": str(record["bank_id"]),
                "from_checkpoint": str(old_checkpoint_id),
                "to_checkpoint": str(new_checkpoint_id),
                "parameter_subset": list(parameter_prefixes) if parameter_prefixes else ["all"],
                "actual_delta_mean_logp": actual,
                "predicted_delta_mean_logp": predicted,
                "linearization_residual": actual - predicted,
                "sign_agreement": bool(actual == 0.0 or predicted == 0.0 or actual * predicted > 0.0),
            }
        )
    old_model.zero_grad(set_to_none=True)
    return output


def compare_score_frames(old_path: Path, new_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import pandas as pd

    old = pd.read_parquet(old_path)
    new = pd.read_parquet(new_path)
    required = {
        "response_id", "sample_id", "difficulty_initial", "target_token_count", "mean_logp",
        "mean_target_logit", "mean_logsumexp", "bank_id", "checkpoint_id",
    }
    for label, frame in (("old", old), ("new", new)):
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{label} score file is missing columns: {missing}")
        if frame["response_id"].duplicated().any():
            raise ValueError(f"{label} score file contains duplicate response_id values")
        if frame["bank_id"].nunique() != 1:
            raise ValueError(f"{label} score file contains multiple bank IDs")
    if old["bank_id"].iloc[0] != new["bank_id"].iloc[0]:
        raise ValueError("score files use different fixed banks")
    merged = old.merge(new, on="response_id", how="outer", suffixes=("_old", "_new"), indicator=True)
    if not (merged["_merge"] == "both").all():
        raise ValueError("score files do not contain the same response IDs")
    for field in ("sample_id", "difficulty_initial", "target_token_count", "bank_id"):
        old_values, new_values = merged[f"{field}_old"], merged[f"{field}_new"]
        # difficulty_initial may legitimately be None on both sides; None == None is False in pandas.
        if not ((old_values == new_values) | (old_values.isna() & new_values.isna())).all():
            raise ValueError(f"score files disagree on {field}")
    intervals: list[dict[str, Any]] = []
    for row in merged.itertuples(index=False):
        intervals.append(
            {
                "response_id": row.response_id,
                "sample_id": row.sample_id_old,
                "difficulty_initial": row.difficulty_initial_old,
                "target_token_count": int(row.target_token_count_old),
                "from_checkpoint": row.checkpoint_id_old,
                "to_checkpoint": row.checkpoint_id_new,
                "bank_id": row.bank_id_old,
                "delta_mean_logp": float(row.mean_logp_new - row.mean_logp_old),
                "delta_mean_target_logit": float(row.mean_target_logit_new - row.mean_target_logit_old),
                "delta_mean_logsumexp": float(row.mean_logsumexp_new - row.mean_logsumexp_old),
            }
        )
    interval_frame = pd.DataFrame(intervals)
    per_sample = (
        interval_frame.groupby(["sample_id", "difficulty_initial"], dropna=False, as_index=False)
        [["delta_mean_logp", "delta_mean_target_logit", "delta_mean_logsumexp"]]
        .mean()
    )
    summary: list[dict[str, Any]] = []
    for layer, group in per_sample.groupby("difficulty_initial", dropna=False):
        delta = group["delta_mean_logp"]
        summary.append(
            {
                "difficulty_initial": layer,
                "sample_count": int(len(group)),
                "mean_delta_logp": float(delta.mean()),
                "median_delta_logp": float(delta.median()),
                "positive_fraction": float((delta > 0).mean()),
                "mean_delta_target_logit": float(group["delta_mean_target_logit"].mean()),
                "mean_delta_logsumexp": float(group["delta_mean_logsumexp"].mean()),
            }
        )
    return intervals, summary


def d2_readiness(snapshot_manifest: Path) -> dict[str, Any]:
    payload = json.loads(snapshot_manifest.read_text(encoding="utf-8"))
    required = (
        "anchor_model", "optimizer_state", "scheduler_state", "rng_state", "rollout_groups",
        "old_log_probs", "ref_log_probs", "advantages", "loss_contract",
    )
    missing = [field for field in required if not payload.get(field)]
    return {
        "schema_version": SCHEMA_VERSION,
        "ready": not missing,
        "missing": missing,
        "note": "gradient norms alone are insufficient for signed transfer or exact AdamW replay",
    }


def _load_local_tokenizer(path: Path) -> Any:
    from transformers import AutoTokenizer

    resolved = path.expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"tokenizer must be a local directory: {resolved}")
    return AutoTokenizer.from_pretrained(resolved, local_files_only=True, trust_remote_code=False)


def _load_local_model(path: Path, dtype_name: str, device: str) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    resolved = path.expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"model must be a local HF directory: {resolved}")
    dtypes = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    if dtype_name not in dtypes:
        raise ValueError(f"unsupported dtype: {dtype_name}")
    model = AutoModelForCausalLM.from_pretrained(
        resolved,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=dtypes[dtype_name],
    )
    return model.to(torch.device(device))


def _build_bank(args: argparse.Namespace) -> int:
    tokenizer = _load_local_tokenizer(args.tokenizer)
    rollouts = _read_jsonl(args.rollouts)
    if args.sample_ids:
        allowed = {
            line.strip()
            for line in args.sample_ids.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        if not allowed:
            raise ValueError(f"sample ID allowlist is empty: {args.sample_ids}")
        rollouts = [record for record in rollouts if str(record.get("sample_id")) in allowed]
        missing = allowed - {str(record.get("sample_id")) for record in rollouts}
        if missing:
            preview = sorted(missing)[:5]
            raise ValueError(f"{len(missing)} allowlisted sample IDs are absent from rollouts; first={preview}")
    records, manifest = build_bank_records(
        rollouts, tokenizer, max_per_sample=args.max_per_sample
    )
    _write_jsonl_new(args.output, records)
    _atomic_write_text_new(args.manifest, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in manifest.items() if key != "tokenizer"}, indent=2))
    return 0


def _freeze_probe(args: argparse.Namespace) -> int:
    import pandas as pd

    if not args.source.is_file():
        raise FileNotFoundError(f"probe parquet is unavailable: {args.source}")
    frame = pd.read_parquet(args.source)
    selected, manifest = freeze_probe_rows(
        frame,
        per_layer=args.per_layer,
        selection_seed=args.selection_seed,
    )
    _write_parquet_new(args.output, selected.to_dict(orient="records"))
    _atomic_write_text_new(
        args.sample_ids,
        "".join(f"{sample_id}\n" for sample_id in selected["sample_id"].tolist()),
    )
    _atomic_write_text_new(args.manifest, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    if any(count < args.per_layer for count in manifest["counts"].values()):
        print("WARNING: at least one difficulty layer has fewer eligible exact families than requested")
    return 0


def _score(args: argparse.Namespace) -> int:
    records = _read_jsonl(args.bank)
    bank_ids = {str(record.get("bank_id")) for record in records}
    if len(bank_ids) != 1 or "None" in bank_ids:
        raise ValueError("bank must contain exactly one non-empty bank_id")
    model = _load_local_model(args.model, args.dtype, args.device)
    rows = score_bank_records(
        model,
        records,
        checkpoint_id=args.checkpoint_id,
        device=args.device,
    )
    _write_parquet_new(args.output, [row.__dict__ for row in rows])
    print(f"scored {len(rows)} fixed responses -> {args.output}")
    return 0


def _compare(args: argparse.Namespace) -> int:
    intervals, summary = compare_score_frames(args.old, args.new)
    _write_parquet_new(args.output, intervals)
    _atomic_write_text_new(args.summary, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _linearize(args: argparse.Namespace) -> int:
    import torch

    records = _read_jsonl(args.bank)
    if args.max_records is not None:
        if args.max_records < 1:
            raise ValueError("max-records must be positive")
        records = records[: args.max_records]
    device = torch.device(args.device)
    old_model = _load_local_model(args.old_model, args.dtype, args.device)
    new_model = _load_local_model(args.new_model, args.dtype, args.device)
    prefixes = tuple(prefix for prefix in args.parameter_prefix if prefix)
    rows = linearize_bank_records(
        old_model,
        new_model,
        records,
        old_checkpoint_id=args.old_checkpoint_id,
        new_checkpoint_id=args.new_checkpoint_id,
        device=device,
        parameter_prefixes=prefixes,
    )
    _write_parquet_new(args.output, rows)
    finite = [row for row in rows if math.isfinite(row["actual_delta_mean_logp"])]
    summary = {
        "response_count": len(rows),
        "finite_count": len(finite),
        "sign_agreement": (
            sum(bool(row["sign_agreement"]) for row in finite) / len(finite) if finite else None
        ),
        "mean_absolute_error": (
            sum(abs(row["linearization_residual"]) for row in finite) / len(finite) if finite else None
        ),
        "parameter_subset": list(prefixes) if prefixes else ["all"],
    }
    _atomic_write_text_new(args.summary, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _readiness(args: argparse.Namespace) -> int:
    report = d2_readiness(args.snapshot_manifest)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ready"] else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    probe = subparsers.add_parser("freeze-probe", help="freeze a balanced four-layer probe")
    probe.add_argument("--source", type=Path, required=True, help="existing EXP-005 probe parquet")
    probe.add_argument("--per-layer", type=int, default=16)
    probe.add_argument("--selection-seed", type=int, default=20260908)
    probe.add_argument("--output", type=Path, required=True, help="new probe64 parquet")
    probe.add_argument("--sample-ids", type=Path, required=True, help="new sample ID allowlist")
    probe.add_argument("--manifest", type=Path, required=True, help="new probe manifest JSON")
    probe.set_defaults(handler=_freeze_probe)

    bank = subparsers.add_parser("build-bank", help="freeze responses and token targets")
    bank.add_argument("--rollouts", type=Path, required=True, help="baseline rollout JSONL")
    bank.add_argument("--tokenizer", type=Path, required=True, help="local tokenizer directory")
    bank.add_argument(
        "--sample-ids",
        type=Path,
        help="optional UTF-8 allowlist with one frozen sample_id per line",
    )
    bank.add_argument("--max-per-sample", type=int, default=2)
    bank.add_argument("--output", type=Path, required=True, help="new response_bank.jsonl")
    bank.add_argument("--manifest", type=Path, required=True, help="new bank manifest JSON")
    bank.set_defaults(handler=_build_bank)

    score = subparsers.add_parser("score", help="teacher-force one local HF checkpoint")
    score.add_argument("--model", type=Path, required=True, help="local merged HF checkpoint")
    score.add_argument("--bank", type=Path, required=True)
    score.add_argument("--checkpoint-id", required=True)
    score.add_argument("--device", default="cuda")
    score.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    score.add_argument("--output", type=Path, required=True, help="new score parquet")
    score.set_defaults(handler=_score)

    compare = subparsers.add_parser("compare", help="summarize a checkpoint interval")
    compare.add_argument("--old", type=Path, required=True)
    compare.add_argument("--new", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True, help="new interval parquet")
    compare.add_argument("--summary", type=Path, required=True, help="new difficulty summary JSON")
    compare.set_defaults(handler=_compare)

    linearize = subparsers.add_parser("linearize", help="calibrate <grad F, delta theta>")
    linearize.add_argument("--old-model", type=Path, required=True, help="local merged HF checkpoint")
    linearize.add_argument("--new-model", type=Path, required=True, help="local merged HF checkpoint")
    linearize.add_argument("--bank", type=Path, required=True)
    linearize.add_argument("--old-checkpoint-id", required=True)
    linearize.add_argument("--new-checkpoint-id", required=True)
    linearize.add_argument("--device", default="cuda")
    linearize.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    linearize.add_argument(
        "--parameter-prefix",
        action="append",
        default=[],
        help="optional parameter-name prefix; repeat to select several prefixes",
    )
    linearize.add_argument("--max-records", type=int, help="smoke limit after frozen bank ordering")
    linearize.add_argument("--output", type=Path, required=True, help="new response-level parquet")
    linearize.add_argument("--summary", type=Path, required=True, help="new calibration summary JSON")
    linearize.set_defaults(handler=_linearize)

    readiness = subparsers.add_parser("d2-readiness", help="check exact-update snapshot manifest")
    readiness.add_argument("--snapshot-manifest", type=Path, required=True)
    readiness.set_defaults(handler=_readiness)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (FileExistsError, FileNotFoundError, KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
