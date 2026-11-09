"""Vendored training adapter and batch-independent frozen inference."""

from __future__ import annotations

import importlib
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import torch

from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.sae.data import BalancedStream, compatible, digest, write_json
from xrl_analysis.third_party import REPO_ROOT


def vendor_module(architecture):
    """Load only pinned local dictionary/trainer files in a private namespace.

    Upstream package __init__ eagerly imports nnsight and temporal dependencies.
    This adapter avoids that initialization and never aliases dictionary_learning
    or imports a TransformerLens fork into the RL process.
    """
    if sys.version_info < (3, 10):
        raise ValueError("vendored SAE training requires Python >=3.10; use an isolated analysis environment")
    names = {"matryoshka": "matryoshka_batch_top_k", "batchtopk": "batch_top_k"}
    if architecture not in names:
        raise ValueError("architecture must be matryoshka or batchtopk")
    root = REPO_ROOT / "3rdparty/temporal-saes/dictionary_learning/dictionary_learning"
    for name, folder in (("_xrl_sae_vendor", root), ("_xrl_sae_vendor.trainers", root / "trainers")):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [str(folder)]
            sys.modules[name] = module
    return importlib.import_module("_xrl_sae_vendor.trainers." + names[architecture])


class FrozenDictionary(torch.nn.Module):
    def __init__(self, state, center, scale, metadata=None):
        super().__init__()
        if "encoder.weight" in state:
            state = {**state, "W_enc": state["encoder.weight"].T,
                     "W_dec": state["decoder.weight"].T, "b_enc": state["encoder.bias"]}
        for key in ("W_enc", "W_dec", "b_enc", "b_dec", "threshold"):
            self.register_buffer(key, torch.as_tensor(state[key]).detach().float().clone())
        self.register_buffer("center", torch.as_tensor(center).detach().float().clone())
        self.register_buffer("scale", torch.as_tensor(scale).detach().float().clone())
        self.metadata = metadata or {}
        d, width = self.W_enc.shape
        if (self.W_dec.shape != (width, d) or self.b_enc.shape != (width,) or
                self.b_dec.shape != (d,) or self.center.shape != (d,) or self.scale.numel() != 1 or
                self.threshold.numel() != 1 or self.scale.item() <= 0 or self.threshold.item() < 0):
            raise ValueError("invalid dictionary shapes, affine transform or uninitialized threshold")
        if not all(torch.isfinite(x).all() for x in self.buffers()):
            raise ValueError("non-finite dictionary")

    def encode(self, h):
        x = (h.float() - self.center) / self.scale
        activations = torch.relu((x - self.b_dec) @ self.W_enc + self.b_enc)
        return activations * (activations > self.threshold)

    def decode(self, z):
        return (z @ self.W_dec + self.b_dec) * self.scale + self.center

    def forward(self, h):
        return self.decode(self.encode(h))

    def patch(self, h, features, *, scale=0.0, replacement=None):
        """h + D_F (z'_F-z_F), retaining the original reconstruction residual."""
        features = list(features)
        if (not features or len(set(features)) != len(features) or
                any(type(i) is not int or not 0 <= i < self.W_dec.shape[0] for i in features)):
            raise ValueError("feature IDs must be unique and within the dictionary")
        if not math.isfinite(scale):
            raise ValueError("feature dose must be finite")
        z = self.encode(h)[..., features]
        edited = z * scale if replacement is None else replacement.to(z)
        if edited.shape != z.shape or not torch.isfinite(edited).all():
            raise ValueError("invalid replacement feature activations")
        return h + ((edited - z) @ self.W_dec[features]) * self.scale


def save_dictionary(directory, state, center, scale, metadata):
    directory = Path(directory)
    arrays = {k: v.detach().cpu().numpy() for k, v in state.items()}
    arrays.update(center=np.asarray(center, dtype=np.float32), scale=np.asarray(scale, dtype=np.float32))
    with (directory / "dictionary.npz").open("xb") as stream:
        np.savez(stream, **arrays)
    metadata = {**metadata, "weights_sha256": digest(directory / "dictionary.npz"), "complete": True}
    metadata["dictionary_id"] = canonical_fingerprint(metadata)
    write_json(directory / "manifest.json", metadata)
    return metadata


def load_dictionary(directory, device="cpu"):
    directory = Path(directory)
    m = json.loads((directory / "manifest.json").read_text())
    if not m.get("complete") or canonical_fingerprint({k: v for k, v in m.items() if k != "dictionary_id"}) != m["dictionary_id"]:
        raise ValueError("incomplete or modified dictionary manifest")
    if digest(directory / "dictionary.npz") != m["weights_sha256"]:
        raise ValueError("dictionary weights changed")
    # COSEC: array-only serialization; never call upstream from_pretrained,
    # which uses unrestricted torch.load in this pinned vendor version.
    with np.load(directory / "dictionary.npz", allow_pickle=False) as archive:
        model = FrozenDictionary(dict(archive), archive["center"], archive["scale"], m)
    return model.to(device).eval()


def resolve_config(config, width):
    allowed = {"architecture", "exposures", "batch_size", "expansion", "k", "seed", "lr",
               "warmup_fraction", "threshold_fraction", "threshold_beta", "preprocess_exposures",
               "group_fractions", "group_weights", "base_only"}
    if set(config) - allowed:
        raise ValueError(f"unknown SAE options: {sorted(set(config) - allowed)}")
    c = {"architecture": "matryoshka", "exposures": 2_000_000, "batch_size": 4096,
         "expansion": 8, "k": 32, "seed": 42, "lr": None, "warmup_fraction": .05,
         "threshold_fraction": .05, "threshold_beta": .99, "preprocess_exposures": 16384,
         "group_fractions": [.2, .8], "group_weights": [.5, .5], "base_only": False, **config}
    for key in ("exposures", "batch_size", "expansion", "k", "preprocess_exposures"):
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    c["steps"] = math.ceil(c["exposures"] / c["batch_size"])
    c["dict_size"] = width * c["expansion"]
    if c["steps"] < 3 or c["batch_size"] < 2 or c["k"] > c["dict_size"]:
        raise ValueError("need >=3 training batches, batch_size>=2 and k<=dict_size")
    for key in ("warmup_fraction", "threshold_fraction"):
        if not 0 <= c[key] < 1:
            raise ValueError(f"{key} must be in [0,1)")
    if not 0 <= c["threshold_beta"] < 1:
        raise ValueError("threshold_beta must be in [0,1)")
    if type(c["seed"]) is not int or c["seed"] < 0 or type(c["base_only"]) is not bool:
        raise ValueError("seed must be a nonnegative integer and base_only a boolean")
    if c["lr"] is not None and (not math.isfinite(c["lr"]) or c["lr"] <= 0):
        raise ValueError("lr must be finite and positive")
    c["warmup_steps"] = min(c["steps"] - 1, int(c["steps"] * c["warmup_fraction"]))
    # Upstream tests step > threshold_start_step, not >=.
    c["threshold_start_step"] = min(c["steps"] - 2, int(c["steps"] * c["threshold_fraction"]))
    if c["architecture"] not in ("matryoshka", "batchtopk"):
        raise ValueError("unsupported SAE architecture")
    f, w = c["group_fractions"], c["group_weights"]
    if c["architecture"] == "matryoshka" and (not f or len(f) != len(w) or not math.isclose(sum(f), 1.) or
            not math.isclose(sum(w), 1.) or any(v <= 0 or not math.isfinite(v) for v in [*f, *w]) or
            any(int(v * c["dict_size"]) < 1 for v in f)):
        raise ValueError("invalid Matryoshka groups/weights")
    return c


def select_training_caches(caches, base_only):
    compatible(caches)
    if sum(cache.manifest["state"]["kind"] == "base" for cache in caches) > 1:
        raise ValueError("training pool contains multiple base states")
    if base_only:
        caches = [cache for cache in caches if cache.manifest["state"]["kind"] == "base"]
        if len(caches) != 1:
            raise ValueError("base-only control requires exactly one base cache")
    fingerprints = [cache.manifest["state"]["model_fingerprint"] for cache in caches]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("duplicate model fingerprints in training pool; count each unique state only once")
    return caches


def train(caches, config, output, device="cpu"):
    compatible(caches)
    c = resolve_config(config, caches[0].manifest["activation_dim"])
    caches = select_training_caches(caches, c["base_only"])
    module = vendor_module(c["architecture"])
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "requested_config.json", c)
    calibration = BalancedStream(caches, seed=0)
    # Use streaming moments, never a per-checkpoint normalization.
    total = np.zeros(caches[0].manifest["activation_dim"], dtype=np.float64)
    squared, count = 0., 0
    while count < c["preprocess_exposures"]:
        x = calibration.batch(min(c["batch_size"], c["preprocess_exposures"] - count)).astype(np.float64)
        total += x.sum(0)
        squared += np.square(x).sum()
        count += len(x)
    center = total / count
    scale = math.sqrt(max(squared / count - np.square(center).sum(), 0.) / len(center))
    if not math.isfinite(scale) or scale <= 1e-8:
        raise ValueError("fit activation variance is too small for normalization")
    cls = module.MatryoshkaBatchTopKTrainer if c["architecture"] == "matryoshka" else module.BatchTopKTrainer

    class StableMedianTrainer(cls):
        @staticmethod
        def geometric_median(points, max_iter=100, tol=1e-5):
            # Upstream's reciprocal distance is singular for repeated points.
            guess = points.mean(0)
            for _ in range(max_iter):
                weights = (points - guess).norm(dim=1).clamp_min(tol).reciprocal()
                next_guess = (points * weights[:, None]).sum(0) / weights.sum()
                if (next_guess - guess).norm() < tol:
                    return next_guess
                guess = next_guess
            return guess

    options = {k: c[k] for k in ("steps", "dict_size", "k", "lr", "seed", "warmup_steps",
                                 "threshold_start_step", "threshold_beta")}
    if c["architecture"] == "matryoshka":
        options.update(group_fractions=c["group_fractions"], group_weights=c["group_weights"])
    trainer = StableMedianTrainer(activation_dim=len(center), layer=caches[0].manifest["layer"],
                                  lm_name="Qwen-fixed-text", submodule_name=caches[0].manifest["hook"],
                                  device=device, **options)
    stream, seen = BalancedStream(caches, seed=c["seed"]), 0
    with (out / "training.jsonl").open("x") as log:
        for step in range(c["steps"]):
            x = stream.batch(min(c["batch_size"], c["exposures"] - seen))
            x = torch.as_tensor((x - center) / scale, dtype=torch.float32, device=device)
            loss = float(trainer.update(step, x))
            if not math.isfinite(loss):
                raise ValueError(f"non-finite SAE loss at step {step}")
            seen += len(x)
            log.write(json.dumps({"step": step, "exposures": seen, "loss": loss,
                                  "threshold": float(trainer.ae.threshold)}) + "\n")
            if step % 100 == 0 or step == c["steps"] - 1:
                log.flush()
                print(f"SAE {step + 1}/{c['steps']}: exposures={seen}, loss={loss:.5g}", flush=True)
    FrozenDictionary(trainer.ae.state_dict(), center, scale)  # reject unset thresholds / NaNs
    root = Path(module.__file__).parents[1]
    source_hashes = {str(p.relative_to(root)): digest(p) for p in
                     (Path(module.__file__), root / "dictionary.py", root / "trainers/trainer.py")}
    return save_dictionary(out, trainer.ae.state_dict(), center, scale,
                           {"schema_version": 1, "config": c, "bank_id": caches[0].manifest["bank_id"],
                            "hook": caches[0].manifest["hook"], "source_cache_ids": [x.manifest["cache_id"] for x in caches],
                            "source_states": [x.manifest["state_id"] for x in caches],
                            "fit_split": "fit", "exposures": seen, "preprocess_exposures": count,
                            "sampling": "uniform state/difficulty/question/response/retained-position",
                            "normalization": "shared fit-only center and scalar RMS",
                            "vendor_source_sha256": source_hashes, "median_adapter": "clamped reciprocal distance",
                            "runner_source_sha256": {name: digest(Path(__file__).with_name(name))
                                                     for name in ("data.py", "dictionary.py")},
                            "torch_version": str(torch.__version__), "numpy_version": np.__version__})
