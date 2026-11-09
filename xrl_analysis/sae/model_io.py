"""Full-context local HF extraction and residual-preserving interventions."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.sae.data import CacheWriter, digest, within


def local_model(path, device, dtype, *, attention=None):
    from transformers import AutoModelForCausalLM

    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise ValueError("model must be a local merged HF directory")
    index = path / "model.safetensors.index.json"
    if index.is_file():
        import json
        mapping = json.loads(index.read_text())["weight_map"]
        for name in set(mapping.values()):
            within(path, name)  # validate any shard paths derived from the HF index
    # COSEC: only safe tensor weights, no remote code or implicit downloads.
    kwargs = {"attn_implementation": attention} if attention is not None else {}
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                                use_safetensors=True, torch_dtype=getattr(torch, dtype), **kwargs)
    return model.to(device).eval()


def model_fingerprint(path):
    path = Path(path).resolve()
    files = sorted([*path.glob("*.safetensors"), *path.glob("*.json")])
    if not any(f.suffix == ".safetensors" for f in files):
        raise ValueError("no local safetensors weights; merge/export checkpoint first")
    return canonical_fingerprint({f.name: digest(f) for f in files})


def resolve_hook(model, layer):
    layers = model.get_submodule("model.layers")
    index = max(0, len(layers) // 2 - 1) if layer == "middle" else int(layer)
    if not 0 <= index < len(layers):
        raise ValueError("layer index is outside model.layers")
    return index, f"model.layers.{index}"


def hidden(output):
    value = output[0] if isinstance(output, tuple) else output
    if not isinstance(value, torch.Tensor) or value.ndim != 3:
        raise ValueError("expected a decoder layer post-residual tensor [batch, token, hidden]")
    return value


def inputs(row, device, max_length):
    ids = row["input_ids"]
    if len(ids) > max_length:
        raise ValueError(f"{row['response_id']} exceeds max_length; do not truncate LM history")
    x = torch.tensor([ids], dtype=torch.long, device=device)
    return {"input_ids": x, "attention_mask": torch.ones_like(x), "use_cache": False}


def extract(model, records, output, state, *, layer="middle", device="cpu", max_length=8192):
    required = {"state_id", "kind", "arm", "seed", "trainer_step", "model_fingerprint"}
    if required - state.keys() or state["kind"] not in ("base", "rl"):
        raise ValueError(f"state needs {sorted(required)} and kind=base/rl")
    if not records or len({r["bank_id"] for r in records}) != 1:
        raise ValueError("need one frozen bank")
    layer_index, hook_name = resolve_hook(model, layer)
    module = model.get_submodule(hook_name)
    writer = CacheWriter(output, {"bank_id": records[0]["bank_id"], "state_id": state["state_id"],
                                  "state": state, "layer": layer_index, "hook": hook_name,
                                  "observation": "decoder output post-residual, zero-based token index",
                                  "dtype": str(next(model.parameters()).dtype),
                                  "extractor_sha256": digest(__file__),
                                  "torch_version": str(torch.__version__),
                                  "full_context_tokens": sum(len(r["input_ids"]) for r in records)})
    model.eval()
    backbone = getattr(model, "base_model", model)
    with torch.inference_mode():
        for row in records:
            captured = []

            def capture(_module, _args, output, row=row, captured=captured):
                captured.append(hidden(output)[0, row["activation_positions"]].float().cpu().numpy().copy())

            handle = module.register_forward_hook(capture)
            try:
                # The LM head is unnecessary for residual extraction and would
                # allocate a full sequence-by-vocabulary logit tensor.
                backbone(**inputs(row, device, max_length))
            finally:
                handle.remove()
            if len(captured) != 1:
                raise ValueError("hook must execute exactly once per full-context forward")
            writer.add(row, captured[0])
    return writer.finish()


def intervene(model, dictionary, records, *, split="validation", mode="reconstruct", features=(),
              scale=0., donor=None, device="cpu", max_length=8192):
    """Teacher-forced intervention; autoregressive generation is a separate experiment."""
    if mode not in ("noop", "reconstruct", "feature-scale", "restore"):
        raise ValueError("unknown intervention mode")
    selected = [r for r in records if r["split"] == split]
    if not selected or split == "fit":
        raise ValueError("intervention needs a non-fit split")
    if {r["bank_id"] for r in records} != {dictionary.metadata["bank_id"]}:
        raise ValueError("dictionary and intervention bank differ")
    module = model.get_submodule(dictionary.metadata["hook"])
    donor_rows = {}
    if mode == "restore":
        if donor is None or donor.manifest["bank_id"] != dictionary.metadata["bank_id"] or donor.manifest["hook"] != dictionary.metadata["hook"]:
            raise ValueError("restoration requires an aligned donor cache")
        donor_rows = {r["response_id"]: r for r in donor.index}
    model.eval()
    results = []

    def mean_logp(logits, row):
        target = torch.arange(row["response_start"], len(row["input_ids"]), device=device)
        ids = torch.tensor(row["input_ids"], device=device)[target]
        total = torch.zeros((), dtype=torch.float64, device=device)
        for start in range(0, len(target), 128):
            positions = target[start:start + 128]
            scores = logits[0, positions - 1].float()
            selected = scores.gather(-1, ids[start:start + 128, None]).squeeze(-1)
            total += (selected - scores.logsumexp(-1)).double().sum()
        return float(total / len(target))

    with torch.inference_mode():
        for row in selected:
            kwargs = inputs(row, device, max_length)
            baseline = mean_logp(model(**kwargs).logits, row)
            call_count = []

            def patch(_module, _args, output, row=row, call_count=call_count):
                h = hidden(output)
                positions = row["activation_positions"]
                original = h[0, positions].float()
                replacement = None
                if mode == "restore":
                    r = donor_rows[row["response_id"]]
                    if r["token_hash"] != row["token_hash"] or r["activation_positions"] != positions:
                        raise ValueError("donor text or positions differ")
                    donor_h = torch.tensor(np.asarray(donor.read(r)), device=device)
                    replacement = dictionary.encode(donor_h)[:, list(features)]
                if mode == "noop":
                    changed = original
                elif mode == "reconstruct":
                    changed = dictionary(original)
                else:
                    changed = dictionary.patch(original, features, scale=scale, replacement=replacement)
                edited = h.clone()
                edited[0, positions] = changed.to(h.dtype)
                call_count.append(True)
                return (edited, *output[1:]) if isinstance(output, tuple) else edited

            handle = module.register_forward_hook(patch)
            try:
                changed = mean_logp(model(**kwargs).logits, row)
            finally:
                handle.remove()
            if len(call_count) != 1:
                raise ValueError("intervention hook must execute exactly once")
            results.append({"sample_id": row["sample_id"], "response_id": row["response_id"],
                            "difficulty_initial": row["difficulty_initial"], "baseline_mean_logp": baseline,
                            "changed_mean_logp": changed, "delta_ce": baseline - changed,
                            "patched_positions": len(row["activation_positions"])})
    grouped = defaultdict(lambda: defaultdict(list))
    for r in results:
        grouped[r["difficulty_initial"]][r["sample_id"]].append(r["delta_ce"])
    return {"dictionary_id": dictionary.metadata["dictionary_id"], "bank_id": dictionary.metadata["bank_id"],
            "split": split, "mode": mode, "features": list(features), "feature_scale": scale,
            "scope": "fixed-text full response CE; patches only frozen selected positions",
            "aggregation": "positions within response, responses within question, then questions",
            "donor_cache_id": donor.manifest["cache_id"] if donor is not None else None,
            "summary": [{"difficulty_initial": d, "samples": len(qs),
                         "mean_delta_ce": float(np.mean([np.mean(v) for v in qs.values()]))} for d, qs in sorted(grouped.items())],
            "records": results}
