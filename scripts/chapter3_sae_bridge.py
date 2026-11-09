#!/usr/bin/env python3
"""Frozen-SAE readout bridge calibration for the chapter-3 transfer example.

Verifies the chapter-4 opening substitution ``ΔF_φ ≈ −η⟨∇F_φ, g_x⟩`` for a
frozen SAE scalar readout, reusing the output-readout run's frozen selection,
the same anchor model, and the cached FP32 source gradients from ``shards/``
(no source gradient is recomputed). This is the readout-swap companion of
``chapter3_transfer_example.py``: everything about the update side (frozen
groups, g_x, step sizes, restore protocol) is inherited unchanged; only the
observation changes from ``Y_r`` (mean target-token log-probability) to
``F_r`` (mean target-token activation of a frozen SAE feature).

Frozen choices, all recorded before any gradient is computed:
- probes: the four fixed responses of the referenced run's selection;
- feature rule: per probe, the dictionary feature with the largest mean
  target-token activation at the anchor ("argmax-alive"), positions are the
  probe's frozen ``response_content_target_indices``;
- sources: the run's two calibrated canonical sources (report.json
  ``calibrated_source_indices``), gradients loaded via the shard verifier;
- steps: η and η/2 with the run's η, exact anchor restore, stored-step
  (implemented) predictions separating FP32 rounding from Taylor error,
  same noise floor as the output readout.

Outputs (new directory, refuses to overwrite): report.json, bridge.csv,
bridge_figure.png/pdf/svg, report.md.

Example:
  python3 scripts/chapter3_sae_bridge.py \
      --run-dir /path/to/run_eta1e-3_8gpu \
      --dictionary /path/to/sae/dict \
      --model /path/to/Qwen2.5-Math-1.5B \
      --device cuda:0 --output /path/to/sae_bridge_run
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from numbers import Real

import torch

from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.minimal_transfer import (
    _CHUNK, _finite, _model_scope, _validate_pair, gradient_dot,
)
from xrl_analysis.output_dynamics import _atomic_write_text_new
from xrl_analysis.sae.data import digest, write_json
from xrl_analysis.sae.dictionary import load_dictionary
from xrl_analysis.sae.model_io import inputs, local_model, model_fingerprint, resolve_hook
from xrl_analysis.transfer_shards import code_inventory, load_shard_gradient, read_shard

SCOPE = ("frozen-SAE scalar readout bridge; same anchor/selection/source gradients as the "
         "referenced output-readout run; PG-only identity-preconditioner cached steps")
INTERPRETATION = ("positive means increased frozen-feature activation on the fixed response, "
                  "not increased accuracy and not a causal-mediator claim")


def _atomic_csv(path, rows):
    if not rows:
        raise ValueError("empty table")
    import io
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=sorted({k for r in rows for k in r}))
    writer.writeheader()
    writer.writerows(rows)
    _atomic_write_text_new(Path(path), buffer.getvalue())


def load_run_context(run_dir):
    """Shard-run context with content-hash integrity, recording (not enforcing)
    code drift since the referenced run: the bridge consumes frozen artifacts,
    and every shard it loads is still verified by its own digest."""
    context = json.loads((run_dir / "shard_run.json").read_text())
    expected = canonical_fingerprint({k: v for k, v in context.items() if k != "run_id"})
    if context.get("run_id") != expected or context.get("kind") != "chapter3-sharded-run":
        raise ValueError("shard run fingerprint or kind mismatch")
    drift = {name: {"run": want, "now": got}
             for name, want, got in
             ((n, context["code_inventory"].get(n), code_inventory().get(n))
              for n in set(context["code_inventory"]) | set(code_inventory()))
             if want != got}
    return context, drift


def sae_value_gradient(model, row, dictionary, feature, hook_module, *, gradient=True, max_length=8192):
    """Mean frozen-feature activation over the probe's target positions.

    The readout depends on the parameters only through the hidden states at
    the dictionary's hook layer; parameters above the hook legitimately get
    zero gradient (``allow_unused``).
    """
    ids = row["input_ids"]
    if len(ids) > max_length:
        raise ValueError("sequence exceeds max_length; never truncate")
    targets = row["response_content_target_indices"]
    device = next(model.parameters()).device
    backbone = getattr(model, "model", model)
    with _model_scope(model, differentiate=gradient) as named:
        captured = []

        def capture(_module, _args, output):
            value = output[0] if isinstance(output, tuple) else output
            captured.append(value)

        handle = hook_module.register_forward_hook(capture)
        try:
            backbone(**inputs(row, device, max_length))
        finally:
            handle.remove()
        if len(captured) != 1 or captured[0].ndim != 3:
            raise ValueError("hook must capture exactly one [1, token, hidden] tensor")
        h = captured[0][0]
        z = dictionary.encode(h.float())
        positions = torch.tensor(targets, dtype=torch.long, device=z.device)
        scalar = z[positions, feature].double().mean()
        _finite(scalar, "sae readout value")
        result = None
        if gradient:
            grads = torch.autograd.grad(scalar, tuple(named.values()), allow_unused=True)
            result = {name: (value.detach().cpu() if value is not None else
                             torch.zeros_like(p, device="cpu"))
                      for (name, p), value in zip(named.items(), grads)}
        return float(scalar.detach()), result


def measure_sae_step(model, g, probes, learning_rate, *, probe_gradients, max_length=8192):
    """Apply one FP32 SGD step, read SAE probes and restore the exact anchor.

    Mirrors ``minimal_transfer.measure_sgd_step`` with the readout swapped;
    the displacement diagnostics (stored-step norms, zeroed coordinates,
    implemented linear predictions) use the same chunked FP64 arithmetic.
    """
    if not isinstance(learning_rate, Real) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    with _model_scope(model, differentiate=False) as named:
        _validate_pair(named, g)
        for probe_gradient in probe_gradients:
            _validate_pair(named, probe_gradient)
        original = {name: p.detach().cpu().clone() for name, p in named.items()}
        buffers = [(buffer, buffer.detach().cpu().clone()) for buffer in model.buffers()]
        actual_squared = ideal_squared = error_squared = 0.0
        changed_coordinates = zeroed_coordinates = 0
        actual_linear = [0.0] * len(probes)
        try:
            for name, parameter in named.items():
                parameter.add_(g[name].detach().to(parameter), alpha=-float(learning_rate))
                _finite(parameter, f"updated parameter {name}")
                updated = parameter.detach().cpu().reshape(-1)
                anchor = original[name].reshape(-1)
                direction = g[name].detach().reshape(-1)
                for offset in range(0, updated.numel(), _CHUNK):
                    selection = slice(offset, offset + _CHUNK)
                    actual = updated[selection].double() - anchor[selection].double()
                    ideal = -float(learning_rate) * direction[selection].to(device="cpu", dtype=torch.float64)
                    actual_squared += float(torch.dot(actual, actual))
                    ideal_squared += float(torch.dot(ideal, ideal))
                    error = actual - ideal
                    error_squared += float(torch.dot(error, error))
                    nonzero = ideal != 0
                    changed_coordinates += int(nonzero.sum())
                    zeroed_coordinates += int((nonzero & (actual == 0)).sum())
                    for index, probe_gradient in enumerate(probe_gradients):
                        vector = probe_gradient[name].detach().reshape(-1)[selection].to(device="cpu", dtype=torch.float64)
                        actual_linear[index] += float(torch.dot(vector, actual))
            values = [sae_value_gradient(model, p["row"], p["dictionary"], p["feature"], p["hook_module"],
                                         gradient=False, max_length=max_length)[0] for p in probes]
        finally:
            for name, parameter in named.items():
                parameter.copy_(original[name].to(parameter))
            for buffer, anchor in buffers:
                buffer.copy_(anchor.to(buffer))
        actual_norm, ideal_norm, error_norm = map(math.sqrt, (actual_squared, ideal_squared, error_squared))
        if not all(math.isfinite(x) for x in (actual_norm, ideal_norm, error_norm, *actual_linear)):
            raise ValueError("nonfinite SGD displacement diagnostics")
        return {"learning_rate": float(learning_rate), "probe_values": values,
                "actual_displacement_norm": actual_norm, "ideal_displacement_norm": ideal_norm,
                "displacement_error_norm": error_norm,
                "relative_rounding_error": error_norm / max(actual_norm, 1e-30),
                "zeroed_update_fraction": zeroed_coordinates / max(changed_coordinates, 1),
                "implemented_linear": actual_linear}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path, help="completed output-readout run directory")
    parser.add_argument("--dictionary", required=True, type=Path, help="frozen SAE dictionary directory")
    parser.add_argument("--model", required=True, help="anchor HF checkpoint directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--noise-floor", type=float, default=1e-7)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError("output exists; choose a new bridge directory")
    run_dir = args.run_dir.expanduser().resolve()
    report_ref = json.loads((run_dir / "report.json").read_text())
    selection = json.loads((run_dir / "selection.json").read_text())
    context, code_drift = load_run_context(run_dir)
    if selection["selection_id"] != context["selection_id"]:
        raise ValueError("selection copy in the run directory does not match the shard run")
    anchor_id = model_fingerprint(args.model)
    if anchor_id != report_ref["model_fingerprint"] or anchor_id != context["model_fingerprint"]:
        raise ValueError("anchor fingerprint differs from the referenced run")
    if args.learning_rate != report_ref["learning_rate"]:
        raise ValueError("η must match the referenced run for a same-protocol bridge")
    dictionary = load_dictionary(args.dictionary, args.device)
    calibrated = report_ref["calibrated_source_indices"]
    sources = []
    for index in calibrated:
        record = read_shard(run_dir, context, "source", index)
        gradient = load_shard_gradient(run_dir, record)
        sources.append({"index": index, "record": record, "gradient": gradient,
                        "difficulty": record["data"]["difficulty"], "group_id": record["data"]["group_id"],
                        "S": record["data"]["S"]})
    expected_groups = [g["group_id"] for g in selection["groups"]]
    if [s["group_id"] for s in sources] != [expected_groups[i] for i in calibrated]:
        raise ValueError("shard group identity differs from the frozen selection")

    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "bridge_inputs.json", {
        "run_dir": str(run_dir), "run_id": context["run_id"], "selection_id": context["selection_id"],
        "model_fingerprint": report_ref["model_fingerprint"], "dictionary": str(args.dictionary),
        "dictionary_id": dictionary.metadata["dictionary_id"], "hook": dictionary.metadata["hook"],
        "dictionary_bank_id": dictionary.metadata["bank_id"], "probe_bank_id": selection["probes"][0]["bank_id"],
        "bank_note": "dictionary bank is the fit/validation refreeze of the same response records; "
                     "probe families are held out of the fit split",
        "code_drift_since_run": code_drift,
        "learning_rate": args.learning_rate, "noise_floor": args.noise_floor,
        "feature_rule": "per-probe argmax mean target-token activation at the anchor, frozen before gradients",
        "script_sha256": digest(__file__), "scope": SCOPE, "interpretation": INTERPRETATION})

    start = time.monotonic()
    model = local_model(args.model, args.device, "float32", attention="sdpa")
    layer_index, hook_name = resolve_hook(model, "middle")
    hook_module = model.get_submodule(hook_name)
    if dictionary.metadata["hook"] != hook_name:
        raise ValueError(f"dictionary hook {dictionary.metadata['hook']} != readout hook {hook_name}")

    device = next(model.parameters()).device
    backbone = getattr(model, "model", model)

    def encode_targets(row):
        with _model_scope(model, differentiate=False):
            captured = []

            def capture(_module, _args, out):
                captured.append(out[0] if isinstance(out, tuple) else out)

            handle = hook_module.register_forward_hook(capture)
            try:
                backbone(**inputs(row, device, args.max_length))
            finally:
                handle.remove()
            if len(captured) != 1:
                raise ValueError("hook must fire exactly once")
            z = dictionary.encode(captured[0][0].float())
        targets = torch.tensor(row["response_content_target_indices"], dtype=torch.long, device=z.device)
        return z[targets]

    probes = []
    for row in selection["probes"]:
        # frozen feature choice: argmax mean target-token activation at the anchor
        mean_activation = encode_targets(row).mean(0)
        feature = int(mean_activation.argmax())
        probes.append({"row": row, "feature": feature, "dictionary": dictionary, "hook_module": hook_module,
                       "anchor_mean_target_activation": float(mean_activation[feature]),
                       "probe_difficulty": row["difficulty_initial"],
                       "response_id": row["response_id"]})
        print(f"probe {row['difficulty_initial']}: feature {feature}, "
              f"anchor mean activation {float(mean_activation[feature]):.6g}", flush=True)

    baselines_first = [sae_value_gradient(model, p["row"], dictionary, p["feature"], hook_module,
                                          gradient=False, max_length=args.max_length)[0] for p in probes]
    baselines = [sae_value_gradient(model, p["row"], dictionary, p["feature"], hook_module,
                                    gradient=False, max_length=args.max_length)[0] for p in probes]
    no_update = [abs(a - b) for a, b in zip(baselines_first, baselines)]
    gradients = []
    for p in probes:
        _, gradient = sae_value_gradient(model, p["row"], dictionary, p["feature"], hook_module,
                                         gradient=True, max_length=args.max_length)
        gradients.append(gradient)
        print(f"probe {p['probe_difficulty']}: gradient done", flush=True)

    rows = []
    for source in sources:
        g = source["gradient"]
        inner = [gradient_dot(gradient, g) for gradient in gradients]
        for factor in (1.0, 0.5):
            eta = args.learning_rate * factor
            measured = measure_sae_step(model, g, probes, eta, probe_gradients=gradients,
                                        max_length=args.max_length)
            for i, p in enumerate(probes):
                predicted = -eta * inner[i]
                implemented = measured["implemented_linear"][i]
                actual = measured["probe_values"][i] - baselines[i]
                rows.append({
                    "source_difficulty": source["difficulty"], "group_id": source["group_id"],
                    "source_shard_index": source["index"], "S": source["S"],
                    "probe_difficulty": p["probe_difficulty"], "response_id": p["response_id"],
                    "feature": p["feature"], "anchor_mean_target_activation": p["anchor_mean_target_activation"],
                    "learning_rate": eta, "step_factor": factor,
                    "kappa": -inner[i] / source["S"] if source["S"] > 0 else None,
                    "predicted_delta": predicted, "implemented_delta_prediction": implemented,
                    "actual_delta": actual,
                    "ideal_residual": actual - predicted, "nonlinear_residual": actual - implemented,
                    "noise_threshold": args.noise_floor,
                    "resolved": abs(actual) > args.noise_floor,
                    "sign_agree": (actual > 0) == (implemented > 0) if abs(actual) > args.noise_floor else None,
                    "actual_displacement_norm": measured["actual_displacement_norm"],
                    "ideal_displacement_norm": measured["ideal_displacement_norm"],
                    "displacement_relative_rounding_error": measured["relative_rounding_error"],
                    "zeroed_update_fraction": measured["zeroed_update_fraction"],
                })
            print(f"source {source['difficulty']} x{factor}: measured", flush=True)
        del source["gradient"]  # release the 6GB cache before the next source

    drift = [abs(sae_value_gradient(model, p["row"], dictionary, p["feature"], hook_module,
                                    gradient=False, max_length=args.max_length)[0] - b)
             for p, b in zip(probes, baselines)]
    resolved = sum(r["resolved"] for r in rows)
    agreed = sum(r["sign_agree"] is True for r in rows)
    report = {"scope": SCOPE, "interpretation": INTERPRETATION, "learning_rate": args.learning_rate,
              "noise_floor": args.noise_floor, "hook": hook_name, "layer_index": layer_index,
              "calibrated_source_indices": calibrated,
              "probe_features": [{"probe_difficulty": p["probe_difficulty"], "response_id": p["response_id"],
                                  "feature": p["feature"],
                                  "anchor_mean_target_activation": p["anchor_mean_target_activation"]}
                                 for p in probes],
              "baselines": baselines, "no_update_absolute_deltas": no_update, "restore_drift": drift,
              "calibration": rows, "resolved": resolved, "sign_agree": agreed,
              "run_id": context["run_id"], "selection_id": context["selection_id"],
              "model_fingerprint": report_ref["model_fingerprint"],
              "dictionary_id": dictionary.metadata["dictionary_id"],
              "script_sha256": digest(__file__), "torch_version": str(torch.__version__),
              "wall_seconds": time.monotonic() - start}
    write_json(output / "report.json", report)
    _atomic_csv(output / "bridge.csv", rows)
    write_md(output, report)
    plot_bridge(report, output)
    print(f"resolved {resolved}/{len(rows)}, sign {agreed}/{resolved}; "
          f"max |residual| {max(abs(r['nonlinear_residual']) for r in rows):.3g}", flush=True)
    print(f"Finished: {output / 'report.md'}", flush=True)


def write_md(output, report):
    n = len(report["calibration"])
    lines = ["# Chapter 3→4 frozen-SAE readout bridge", "", report["scope"], "", report["interpretation"], "",
             f"hook `{report['hook']}`; dictionary `{report['dictionary_id'][:16]}…`; "
             f"features frozen per probe by argmax mean target-token activation at the anchor.", "",
             f"{n} calibration items ({len(report['calibrated_source_indices'])} cached source gradients "
             f"× {{η, η/2}} × {len(report['probe_features'])} probes); "
             f"resolved {report['resolved']}/{n}; matching signs {report['sign_agree']}/{report['resolved']}.",
             "Residuals are reported against both the ideal step and the stored FP32 step; "
             "no mediator or difficulty-level claim is made.", "",
             "![SAE bridge](bridge_figure.png)", ""]
    _atomic_write_text_new(output / "report.md", "\n".join(lines))


def plot_bridge(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.0, "axes.facecolor": "#EBEBEB",
                         "axes.grid": True, "grid.color": "white", "grid.linewidth": 0.7,
                         "axes.axisbelow": True, "figure.facecolor": "white", "savefig.facecolor": "white"})
    figure, ax = plt.subplots(figsize=(2.6, 2.4))
    for factor, marker, label in ((1.0, "o", r"$\eta$"), (0.5, "^", r"$\eta/2$")):
        rows = [r for r in report["calibration"] if r["step_factor"] == factor]
        ax.scatter([r["implemented_delta_prediction"] * 1e5 for r in rows],
                   [r["actual_delta"] * 1e5 for r in rows],
                   marker=marker, s=13, label=label, edgecolor="white", linewidth=0.4, zorder=4)
    values = [abs(v) * 1e5 for r in report["calibration"]
              for v in (r["implemented_delta_prediction"], r["actual_delta"])]
    lim = max(max(values), 1e-12) * 1.15
    ax.plot([-lim, lim], [-lim, lim], "--", color="#555555", linewidth=0.8, zorder=3)
    ax.text(0.05, 0.95, f"resolved {report['resolved']}/{len(report['calibration'])}\n"
                        f"sign {report['sign_agree']}/{report['resolved']}",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.6,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#BBBBBB", linewidth=0.6))
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim),
           xlabel="predicted " + r"$\Delta F_\phi$" + " (stored fp32 step, " + r"$\times 10^{-5}$" + ")",
           ylabel="measured " + r"$\Delta F_\phi$" + " (" + r"$\times 10^{-5}$" + ")",
           title="SAE readout bridge")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#BBBBBB",
              borderpad=0.35, handletextpad=0.2, borderaxespad=0.15, labelspacing=0.25)
    figure.savefig(output / "bridge_figure.png", dpi=450, bbox_inches="tight")
    figure.savefig(output / "bridge_figure.pdf", bbox_inches="tight")
    figure.savefig(output / "bridge_figure.svg", bbox_inches="tight")


if __name__ == "__main__":
    main()
