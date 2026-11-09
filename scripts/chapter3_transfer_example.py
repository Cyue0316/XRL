"""Freeze and run the N-source by N-probe Chapter 3 illustration.

Run from the repository root. ``prepare`` needs only existing JSON artifacts and
freezes one source group plus one probe per selected difficulty class (the full
five-class order by default, or a canonical subsequence via ``--classes``);
``run`` uses a local HF model and performs PG-only, independent SGD steps;
``--gpus`` distributes independent jobs across full single-GPU model replicas.
No generation, Adam replay, SAE, or implicit model downloads are performed.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.mechanisms.contracts import LossContract, load_groups, validate_groups
from xrl_analysis.output_dynamics import DIFFICULTY_ORDER, _atomic_write_text_new, _read_jsonl
from xrl_analysis.sae.data import digest, load_bank, write_json

ANALYSIS_CONTRACT = LossContract(kl_coefficient=0., entropy_coefficient=0., accumulation="global-tokens")
RULE = "one per selected difficulty; shortest complete context, then stable ID; no influence-based selection"


def parse_classes(value):
    """Resolve an optional class argument (None, CSV string, or list); canonical subsequence only."""
    if value is None:
        return list(DIFFICULTY_ORDER)
    if isinstance(value, str):
        classes = [item.strip() for item in value.split(",")]
    else:
        classes = [item for item in value]
    if not classes or any(not isinstance(item, str) or not item for item in classes) or len(set(classes)) != len(classes):
        raise ValueError("classes must be a nonempty list of unique difficulty labels")
    if classes != [difficulty for difficulty in DIFFICULTY_ORDER if difficulty in set(classes)]:
        raise ValueError(f"classes must be a subsequence of the canonical order {DIFFICULTY_ORDER}; no reordering")
    return classes


def check_contract(contract):
    expected = ANALYSIS_CONTRACT
    for name in ("group_size", "temperature", "advantage_epsilon", "norm_adv_by_std",
                 "clip_low", "clip_high", "dual_clip"):
        if getattr(contract, name) != getattr(expected, name):
            raise ValueError(f"unsupported source loss field {name}: {getattr(contract, name)}")


def validate_probes(rows):
    seen = set()
    for row in rows:
        for key in ("response_id", "sample_id", "family_id", "tokenizer_id"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"probe needs {key}; for D1 banks supply --probe-families")
        if row["response_id"] in seen:
            raise ValueError(f"duplicate probe response: {row['response_id']}")
        seen.add(row["response_id"])
        if row.get("difficulty_initial") not in DIFFICULTY_ORDER:
            raise ValueError("probe needs one of the five frozen difficulty labels")
        ids, start = row.get("input_ids"), row.get("response_start")
        if (not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids)
                or type(start) is not int or not 1 <= start < len(ids)):
            raise ValueError("invalid unpadded probe input_ids / response_start")
        if row.get("attention_mask", [1] * len(ids)) != [1] * len(ids):
            raise ValueError("probe must contain a full unpadded context")
        positions = row.get("response_content_target_indices", list(range(start, len(ids))))
        if (not positions or any(type(p) is not int or not start <= p < len(ids) for p in positions)
                or positions != sorted(set(positions))):
            raise ValueError("probe content target indices must be unique ordered response positions")
        score = row.get("source_score")
        if score is not None and (not isinstance(score, (float, int)) or not math.isfinite(score)):
            raise ValueError("probe source_score must be finite or absent")
    if not rows or len({r["tokenizer_id"] for r in rows}) != 1:
        raise ValueError("need nonempty probes with a single tokenizer contract")


def select_cases(groups, probes, *, max_length=8192, classes=None):
    """Select before computing any influence; preserve zero-signal groups."""
    if max_length < 2:
        raise ValueError("max_length must exceed one")
    classes = parse_classes(classes)
    validate_probes(probes)
    excluded_ids = {r["sample_id"] for r in probes}
    excluded_families = {r["family_id"] for r in probes}
    excluded_prompts = {tuple(r["input_ids"][:r["response_start"]]) for r in probes}
    candidates = []
    exclusions = Counter()
    for gid, rows in groups.items():
        first = rows[0]
        if (first["sample_id"] in excluded_ids or first["family_id"] in excluded_families
                or tuple(first["input_ids"][:first["response_start"]]) in excluded_prompts):
            exclusions["source_overlaps_probe_bank"] += 1
            continue
        if any(len(r["input_ids"]) > max_length for r in rows):
            exclusions["source_overlength_group"] += 1
            continue
        candidates.append((gid, rows))
    short_probes = [r for r in probes if len(r["input_ids"]) <= max_length]
    source_counts = Counter(rows[0]["difficulty_initial"] for _, rows in candidates)
    probe_counts = Counter(r["difficulty_initial"] for r in short_probes)
    missing_sources = [d for d in classes if not source_counts[d]]
    missing_probes = [d for d in classes if not probe_counts[d]]
    if missing_sources or missing_probes:
        raise ValueError(f"class coverage incomplete: sources missing={missing_sources}; probes missing={missing_probes} "
                         f"for requested classes {classes}. "
                         "Provide real records for these classes. The old three-arm runs and probe64 bank exclude intractable; "
                         "do not relabel hard examples or fabricate a zero-signal group.")
    selected_groups, selected_probes = [], []
    for difficulty in classes:
        eligible = [(gid, rows) for gid, rows in candidates if rows[0]["difficulty_initial"] == difficulty]
        gid, rows = min(eligible, key=lambda item: (sum(len(r["input_ids"]) for r in item[1]), item[0]))
        selected_groups.append({"group_id": gid, "rows": sorted(rows, key=lambda r: r["trajectory_id"])})
        eligible_probes = [r for r in short_probes if r["difficulty_initial"] == difficulty]
        # Prefer a verified correct fixed response when available; record the
        # actual score, including incorrect/unknown responses in other strata.
        selected_probes.append(min(eligible_probes, key=lambda r: (0 if (r.get("source_score") or 0) > 0 else 1,
                                                                  len(r["input_ids"]), r["response_id"])))
    selected_rows = [r for g in selected_groups for r in g["rows"]]
    validate_groups(selected_rows, ANALYSIS_CONTRACT, bank=selected_probes)
    actors = {r["actor_id"] for r in selected_rows}
    if len(actors) != 1:
        raise ValueError("the five source groups must share the same behavior-policy anchor")
    return {"groups": selected_groups, "probes": selected_probes, "actor_id": next(iter(actors)),
            "candidate_counts": {"sources": dict(source_counts), "probes": dict(probe_counts)},
            "excluded": dict(exclusions), "max_length": max_length,
            "source_rule": RULE, "probe_rule": "verified-correct preferred; shortest context then response_id"}


def read_probe_inputs(paths, family_path=None):
    families = {}
    if family_path:
        path = Path(family_path).expanduser().resolve()
        if path.suffix == ".parquet":
            import pandas as pd
            rows = pd.read_parquet(path, columns=["sample_id", "family_id"]).to_dict("records")
        else:
            rows = _read_jsonl(path)
        for row in rows:
            sid, family = row["sample_id"], row["family_id"]
            if sid in families and families[sid] != family:
                raise ValueError("family map has conflicting assignments")
            families[sid] = family
    records, provenance = {}, []
    for value in paths:
        path = Path(value).expanduser().resolve()
        if path.is_dir():
            rows, manifest = load_bank(path)
            provenance.append({"path": str(path), "bank_id": manifest["bank_id"]})
        else:
            rows = _read_jsonl(path)
            provenance.append({"path": str(path), "sha256": digest(path)})
        for original in rows:
            row = dict(original)
            sid = row["sample_id"]
            if sid in families:
                if row.get("family_id", families[sid]) != families[sid]:
                    raise ValueError("bank and external family map disagree")
                row["family_id"] = families[sid]
            key = row["response_id"]
            if key in records and records[key] != row:
                raise ValueError("conflicting duplicate probe response")
            records[key] = row
    if family_path:
        provenance.append({"family_map": str(Path(family_path).resolve()), "sha256": digest(family_path)})
    return list(records.values()), provenance


def prepare(args):
    groups, provenance = {}, []
    for path in args.groups:
        loaded, contract, manifest = load_groups(path)
        check_contract(contract)
        provenance.append({"path": str(Path(path).resolve()), "artifact_id": manifest["artifact_id"],
                           "original_contract": asdict(contract)})
        for gid, rows in loaded.items():
            if gid in groups and canonical_fingerprint(groups[gid]) != canonical_fingerprint(rows):
                raise ValueError(f"conflicting source group ID {gid}")
            groups[gid] = rows
    probes, probe_provenance = read_probe_inputs(args.probe_bank, args.probe_families)
    classes = parse_classes(getattr(args, "classes", None))
    selection = select_cases(groups, probes, max_length=args.max_length, classes=classes)
    payload = {"schema_version": 1, "kind": "chapter3-five-by-five-selection", **selection,
               "classes": classes,
               "loss_contract": asdict(ANALYSIS_CONTRACT), "input_groups": provenance,
               "input_banks": probe_provenance}
    payload["selection_id"] = canonical_fingerprint(payload)
    write_json(args.output, payload)
    print(f"Frozen {len(payload['groups'])} complete G8 groups and {len(payload['probes'])} probes: {args.output}")
    for group, probe in zip(payload["groups"], payload["probes"]):
        rewards = [r["reward"] for r in group["rows"]]
        print(f"  {probe['difficulty_initial']}: source={group['group_id']} rewards={rewards}; "
              f"probe={probe['response_id']} score={probe.get('source_score')}")


def load_selection(path):
    data = json.loads(Path(path).read_text())
    identifier = canonical_fingerprint({k: v for k, v in data.items() if k != "selection_id"})
    if data.get("selection_id") != identifier or data.get("kind") != "chapter3-five-by-five-selection":
        raise ValueError("selection fingerprint or artifact kind mismatch")
    if data.get("loss_contract") != asdict(ANALYSIS_CONTRACT):
        raise ValueError("unsupported analysis loss contract")
    classes = parse_classes(",".join(data["classes"]) if isinstance(data.get("classes"), list) else None)
    groups, probes = data["groups"], data["probes"]
    if len(groups) != len(classes) or len(probes) != len(classes):
        raise ValueError(f"need exactly one source group and one probe per class for {classes}")
    if ([g["rows"][0]["difficulty_initial"] for g in groups] != classes
            or [r["difficulty_initial"] for r in probes] != classes):
        raise ValueError("selection must cover the recorded difficulty classes in canonical order")
    validate_probes(probes)
    rows = [r for g in groups for r in g["rows"]]
    validated = validate_groups(rows, ANALYSIS_CONTRACT, bank=probes)
    if len(validated) != len(classes) or {r["actor_id"] for r in rows} != {data["actor_id"]}:
        raise ValueError("invalid source group identities or anchor")
    if any(len(r["input_ids"]) > data["max_length"] for r in rows + probes):
        raise ValueError("selected context exceeds frozen length budget")
    return data


def csv_new(path, rows):
    if not rows:
        _atomic_write_text_new(path, "")
        return
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    _atomic_write_text_new(path, buf.getvalue())


def validate_experiment_options(learning_rate, max_calibration, noise_floor):
    """Shared option contract for single-device and sharded execution."""
    if (not math.isfinite(learning_rate) or learning_rate <= 0
            or type(max_calibration) is not int or not 0 <= max_calibration <= 5):
        raise ValueError("positive finite learning rate and 0..5 calibration sources required")
    if not math.isfinite(noise_floor) or noise_floor < 0:
        raise ValueError("noise floor must be finite and nonnegative")


def source_record(group, stats):
    rows = group["rows"]
    return {"group_id": group["group_id"], "sample_id": rows[0]["sample_id"],
            "difficulty": rows[0]["difficulty_initial"],
            "reward_successes": sum(r["reward"] > 0 for r in rows), **stats}


def source_effect_rows(source, probes, inner, *, learning_rate, noise_floor,
                       baselines, no_update, measurements=None):
    """Format one source's effects without depending on its execution device.

    ``measurements`` contains both the full and half-step results, or is absent
    for an uncalibrated source. Baselines and no-update deltas must belong to the
    same anchor evaluation context as those measurements.
    """
    actual = measurements or {}
    pairs, calibration = [], []
    if actual:
        for factor in (1., .5):
            eta = learning_rate * factor
            measured = actual[factor]
            for j, probe in enumerate(probes):
                delta = measured["probe_values"][j] - baselines[j]
                pred = -eta * inner[j]
                implemented_pred = measured["actual_linear_changes"][j]
                threshold = max(noise_floor, 10 * no_update[j])
                resolved = (measured["actual_displacement_norm"] > 0 and abs(delta) > threshold
                            and abs(implemented_pred) > threshold)
                calibration.append({"group_id": source["group_id"], "source_difficulty": source["difficulty"],
                                    "response_id": probe["response_id"], "probe_difficulty": probe["difficulty_initial"],
                                    "step_factor": factor, "learning_rate": eta,
                                    "predicted_delta": pred, "actual_delta": delta,
                                    "implemented_delta_prediction": implemented_pred,
                                    "ideal_residual": delta - pred, "nonlinear_residual": delta - implemented_pred,
                                    "noise_threshold": threshold, "resolved": resolved,
                                    "sign_agree": (delta * implemented_pred > 0) if resolved else None,
                                    **{key: measured[key] for key in ("actual_displacement_norm", "ideal_displacement_norm",
                                        "displacement_relative_rounding_error", "zeroed_update_fraction")}})
    for j, probe in enumerate(probes):
        pairs.append({"group_id": source["group_id"], "source_difficulty": source["difficulty"],
                      "response_id": probe["response_id"], "probe_difficulty": probe["difficulty_initial"],
                      "probe_score": probe.get("source_score"), "S": source["S"],
                      "kappa": -inner[j] / source["S"] if source["S"] > 0 else None,
                      "predicted_delta": -learning_rate * inner[j],
                      "actual_delta": actual[1.]["probe_values"][j] - baselines[j] if actual else None})
    return pairs, calibration


def summary_report(sources, pairs, calibration, baselines, no_update, *,
                   learning_rate, max_calibration, noise_floor):
    return {"sources": sources, "pairs": pairs, "calibration": calibration,
            "probe_baselines": baselines, "no_update_absolute_deltas": no_update,
            "calibrated_source_count": len({r["group_id"] for r in calibration}),
            "requested_calibration_sources": max_calibration,
            "learning_rate": learning_rate, "noise_floor": noise_floor,
            "scope": "PG-only isolated G8 group token mean; M=I; all parameters; one common anchor; not historical AdamW",
            "interpretation": "positive means increased fixed-response log-probability, not increased accuracy"}


def experiment(model, selection, *, learning_rate, max_calibration=2, noise_floor=1e-7, log=print):
    """Model-injectable entry point, also exercised by the CPU integration test."""
    from xrl_analysis.minimal_transfer import gradient_dot, group_signal_gradient, measure_sgd_step, probe_value_gradient
    validate_experiment_options(learning_rate, max_calibration, noise_floor)
    probes, max_length = selection["probes"], selection["max_length"]
    baselines, gradients, no_update = [], [], []
    for index, probe in enumerate(probes):
        value, grad = probe_value_gradient(model, probe, max_length=max_length)
        repeat, _ = probe_value_gradient(model, probe, max_length=max_length, gradient=False)
        baselines.append(value)
        gradients.append(grad)
        no_update.append(abs(repeat - value))
        log(f"probe {index + 1}/{len(probes)}: {probe['difficulty_initial']} Y={value:.8g}")
    sources, pairs, calibration = [], [], []
    calibrated = 0
    for index, group in enumerate(selection["groups"]):
        stats, gradient = group_signal_gradient(model, group["rows"], max_length=max_length)
        source = source_record(group, stats)
        sources.append(source)
        inner = ([gradient_dot(g, gradient) for g in gradients]
                 if stats["gradient_norm"] > 0 else [0.0] * len(gradients))
        do_calibrate = stats["gradient_norm"] > 0 and calibrated < max_calibration
        actual = {}
        if do_calibrate:
            for factor in (1., .5):
                eta = learning_rate * factor
                actual[factor] = measure_sgd_step(model, gradient, probes, eta, max_length=max_length,
                                                 probe_gradients=gradients)
            calibrated += 1
        source_pairs, source_calibration = source_effect_rows(
            source, probes, inner, learning_rate=learning_rate, noise_floor=noise_floor,
            baselines=baselines, no_update=no_update, measurements=actual)
        pairs.extend(source_pairs)
        calibration.extend(source_calibration)
        log(f"source {index + 1}/{len(selection['groups'])}: {source['difficulty']} S={stats['S']:.6g} calibrated={do_calibrate}")
    return summary_report(sources, pairs, calibration, baselines, no_update, learning_rate=learning_rate,
                          max_calibration=max_calibration, noise_floor=noise_floor)


def plot_report(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figure, axes = plt.subplots(1, 4, figsize=(16, 4.3), constrained_layout=True)
    count = len(report["sources"])
    labels = [s["difficulty"].capitalize() for s in report["sources"]]
    axes[0].barh(range(count), [s["S"] for s in report["sources"]], color="#527fa7")
    axes[0].set(yticks=range(count), yticklabels=labels, xlabel=r"$S=\|\mathcal{G}\|_2$", title="(a) PG signal")
    axes[0].invert_yaxis()
    for ax, metric, title in ((axes[1], "kappa", "(b) Signed effective transfer"),
                             (axes[2], "predicted_delta", "(c) Predicted change")):
        array = np.array([np.nan if p[metric] is None else p[metric] for p in report["pairs"]]).reshape(count, count)
        finite = array[np.isfinite(array)]
        scale = max(float(np.max(np.abs(finite))) if finite.size else 0., 1e-30)
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#dddddd")
        handle = ax.imshow(np.ma.masked_invalid(array), vmin=-scale, vmax=scale, cmap=cmap)
        ax.set(xticks=range(count), xticklabels=labels, yticks=range(count), yticklabels=labels, title=title,
               xlabel="Fixed probe response", ylabel="Source group")
        ax.tick_params(axis="x", rotation=60)
        for i in range(count):
            for j in range(count):
                if not np.isfinite(array[i, j]):
                    ax.text(j, i, "N/A", ha="center", va="center", fontsize=7)
        figure.colorbar(handle, ax=ax, shrink=.7)
    calib = report["calibration"]
    ax = axes[3]
    for factor, marker in ((1., "o"), (.5, "^")):
        selected = [r for r in calib if r["step_factor"] == factor]
        ax.scatter([r["implemented_delta_prediction"] for r in selected], [r["actual_delta"] for r in selected],
                   marker=marker, label="eta" if factor == 1. else "eta/2", s=25)
    if calib:
        values = [v for r in calib for v in (r["implemented_delta_prediction"], r["actual_delta"])]
        lim = max(max(abs(v) for v in values), 1e-12) * 1.1
        ax.plot([-lim, lim], [-lim, lim], "--", color="#777777", linewidth=1)
        ax.legend(fontsize=8)
    ax.set(title="(d) Independent step check", xlabel="Prediction for stored parameter step", ylabel="Measured change")
    figure.suptitle(f"Single-anchor illustration: {count} frozen source groups and {count} fixed responses", fontsize=12)
    figure.savefig(output / "transfer_example.png", dpi=200)
    figure.savefig(output / "transfer_example.svg")
    plt.close(figure)


def write_report(output, report):
    write_json(output / "report.json", report)
    for key in ("sources", "pairs", "calibration"):
        csv_new(output / f"{key}.csv", report[key])
    for metric in ("kappa", "predicted_delta", "actual_delta"):
        matrix = []
        for source in [s["difficulty"] for s in report["sources"]]:
            matrix.append({"source": source, **{p["probe_difficulty"]: p[metric] for p in report["pairs"]
                                               if p["source_difficulty"] == source}})
        csv_new(output / f"matrix_{metric}.csv", matrix)
    resolved = sum(r["resolved"] for r in report["calibration"])
    agreed = sum(r["sign_agree"] is True for r in report["calibration"])
    lines = [f"# Chapter 3 {len(report['sources'])}-by-{len({r['response_id'] for r in report['pairs']})} "
             "local transfer example", "", report["scope"], "", report["interpretation"], "",
             f"{len(report['sources'])} real G8 source groups and "
             f"{len({r['response_id'] for r in report['pairs']})} fixed probe responses "
             f"({'/'.join(s['difficulty'] for s in report['sources'])}); "
             f"all {len(report['pairs'])} linear predictions are reported.",
             f"Calibrated {report['calibrated_source_count']} nonzero sources at eta and eta/2; "
             f"resolved probe comparisons: {resolved}/{len(report['calibration'])}; matching signs: {agreed}/{resolved}.",
             "Uncalibrated actual effects are blank, not zero. A zero PG signal has undefined kappa (N/A).", "",
             "The calibration compares actual forward changes against both the ideal SGD direction and the parameter step "
             "actually stored in fp32. Rounding error and unresolved output changes remain explicit.",
             "No statistical difficulty-level claim or automatic calibration-pass claim is made.", ""]
    if report.get("plot_requested", True):
        lines.append(f"![{len(report['sources'])} by {len({r['response_id'] for r in report['pairs']})} example](transfer_example.png)")
    _atomic_write_text_new(output / "report.md", "\n".join(lines) + "\n")


def run(args):
    if getattr(args, "gpus", None) is not None:
        from xrl_analysis.transfer_shards import run_sharded
        return run_sharded(args)
    import torch
    from xrl_analysis.sae.model_io import local_model, model_fingerprint

    selection = load_selection(args.selection)
    validate_experiment_options(args.learning_rate, args.calibration_sources, args.noise_floor)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; run on the GPU host or explicitly pass --device cpu for a tiny test")
    output = Path(args.output).expanduser().resolve()
    if output.exists():
        raise FileExistsError("output exists; choose a new run directory")
    if not args.no_plot:
        import matplotlib  # noqa: F401 -- fail before expensive model work if plotting is unavailable
    model_id = model_fingerprint(args.model)
    if model_id != selection["actor_id"]:
        raise ValueError("model fingerprint differs from the source rollout actor; use the exact common anchor")
    model = local_model(args.model, args.device, "float32", attention="sdpa")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "selection.json", selection)
    start = time.monotonic()
    print(f"PG-only {len(selection['groups'])}x{len(selection['probes'])} analysis started; "
          "no new rollouts or optimizer history", flush=True)
    report = experiment(model, selection, learning_rate=args.learning_rate, max_calibration=args.calibration_sources,
                        noise_floor=args.noise_floor, log=lambda message: print(message, flush=True))
    report.update(selection_id=selection["selection_id"], model_fingerprint=model_id, device=args.device,
                  torch_version=str(torch.__version__), script_sha256=digest(__file__),
                  core_sha256=digest(Path(__file__).resolve().parents[1] / "xrl_analysis/minimal_transfer.py"),
                  wall_seconds=time.monotonic() - start, plot_requested=not args.no_plot)
    write_report(output, report)
    if not args.no_plot:
        plot_report(report, output)
    print(f"Finished: {output / 'report.md'}", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="validate and freeze all five classes before loading a model")
    prep.add_argument("--groups", action="append", required=True, help="complete mechanisms group artifact directory; repeat to combine")
    prep.add_argument("--probe-bank", action="append", required=True, help="frozen SAE bank directory or D1 JSONL; repeat to supplement classes")
    prep.add_argument("--probe-families", help="sample_id/family_id JSONL or parquet for banks missing audited family IDs")
    prep.add_argument("--max-length", type=int, default=8192, help="exclude entire overlong examples; never truncate")
    prep.add_argument("--classes", help="comma-separated canonical-order subsequence of the five frozen difficulty "
                                        "classes; default keeps all five, e.g. hard,frontier-hard,frontier-easy,easy")
    prep.add_argument("--output", required=True, help="new immutable selection.json")
    prep.set_defaults(handler=prepare)
    analysis = commands.add_parser("run", help="one-anchor PG-only gradients and two-dose step calibration")
    analysis.add_argument("--selection", required=True)
    analysis.add_argument("--model", required=True, help="local merged HF safetensors anchor matching source actor_id")
    devices = analysis.add_mutually_exclusive_group()
    devices.add_argument("--device", default="cuda", help="single-device mode (default: cuda)")
    devices.add_argument("--gpus", help="independent GPU shards, e.g. 0,1,2,3,4,5,6,7; ordinals within CUDA_VISIBLE_DEVICES")
    analysis.add_argument("--worker-threads", type=int, default=1, help="CPU threads per shard worker")
    analysis.add_argument("--worker-timeout", type=float, default=7200., help="per-shard timeout in seconds; failure stops all workers")
    analysis.add_argument("--learning-rate", type=float, default=1e-3, help="illustrative SGD dose, not historical Adam learning rate")
    analysis.add_argument("--calibration-sources", type=int, choices=range(6), default=2)
    analysis.add_argument("--noise-floor", type=float, default=1e-7, help="minimum absolute delta-logp for resolved calibration")
    analysis.add_argument("--no-plot", action="store_true")
    analysis.add_argument("--output", required=True, help="new result directory; existing artifacts are never replaced")
    analysis.set_defaults(handler=run)
    worker = commands.add_parser("_shard-worker", help=argparse.SUPPRESS)
    worker.add_argument("--output", required=True)
    worker.add_argument("--kind", choices=("source", "probe", "result"), required=True)
    worker.add_argument("--index", type=int, choices=range(5), required=True)
    worker.add_argument("--worker-threads", type=int, default=1)
    worker.set_defaults(handler=run_shard_worker)
    return p


def run_shard_worker(args):
    from xrl_analysis.transfer_shards import worker
    return worker(args.output, args.kind, args.index, threads=args.worker_threads)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        args.handler(args)
    except (ValueError, FileNotFoundError, FileExistsError, KeyError, RuntimeError) as exc:
        p.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
