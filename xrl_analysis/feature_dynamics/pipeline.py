"""Freeze a full checkpoint inventory, encode once, and analyze real time grids."""
from __future__ import annotations

import csv
import math
import os
from pathlib import Path

import numpy as np

from xrl_analysis.chapter5.artifacts import fingerprint, identifier, read_json, seal, verify
from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.sae.data import digest, load_bank, within, write_json


def _path(value, base):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("paths must be nonempty local paths")
    return str((base / Path(value).expanduser()).resolve())


def _finite(value, name, low=0, high=None):
    if type(value) not in (int, float) or not math.isfinite(value) or value < low or (high is not None and value > high):
        raise ValueError(f"invalid {name}")


def _integer(value, name, low=1):
    if type(value) is not int or value < low:
        raise ValueError(f"invalid {name}")


def freeze(config_path, output):
    from xrl_analysis.feature_dynamics.inventory import discover
    from xrl_analysis.feature_dynamics.reduction import observation_rows
    from xrl_analysis.sae.dictionary import load_dictionary

    config_path, output = Path(config_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("freeze requires a new output directory")
    config = read_json(config_path)
    allowed = {"schema_version", "bank", "dictionary", "cache_roots", "checkpoint_roots", "base_model", "seeds",
               "contrasts", "split", "segment", "device", "dtype", "max_length", "encode_batch_size",
               "statistics", "trajectory", "similarity", "selection_note"}
    if not isinstance(config, dict) or set(config) - allowed or config.get("schema_version") != 1:
        raise ValueError("unknown configuration fields or schema_version")
    base = config_path.parent
    for key in ("bank", "dictionary", "base_model"):
        if config.get(key):
            config[key] = _path(config[key], base)
    config["cache_roots"] = [_path(p, base) for p in config.get("cache_roots", [])]
    config["checkpoint_roots"] = [dict(r, root=_path(r["root"], base)) for r in config.get("checkpoint_roots", [])]
    config.setdefault("seeds", [42])
    if (not isinstance(config["seeds"], list) or not config["seeds"] or len(set(config["seeds"])) != len(config["seeds"])
            or any(type(s) is not int or s < 0 for s in config["seeds"])):
        raise ValueError("seeds must be unique nonnegative integers")
    config.setdefault("split", "discovery")
    config.setdefault("segment", "response")
    config.setdefault("device", "cpu")
    config.setdefault("dtype", "float32")
    config.setdefault("max_length", 8192)
    config.setdefault("encode_batch_size", 512)
    if config["split"] not in ("discovery", "validation", "confirmation"):
        raise ValueError("analysis requires a non-fit observation split")
    if config["segment"] not in ("response", "last_prompt", "reasoning", "answer", "format", "eos"):
        raise ValueError("segment must be an exact frozen activation label")
    if config["dtype"] not in ("float32", "bfloat16"):
        raise ValueError("dtype must be float32 or bfloat16")
    _integer(config["max_length"], "max_length", 2)
    _integer(config["encode_batch_size"], "encode_batch_size")
    if not isinstance(config.get("selection_note"), str) or not config["selection_note"].strip():
        raise ValueError("record the discovery/confirmation selection rationale")
    stats = config["statistics"]
    if set(stats) != {"effect_floor", "min_support", "top_k", "bootstrap_draws", "alpha", "seed", "feature_chunk", "inference_steps"}:
        raise ValueError("statistics must explicitly provide all documented fields")
    _finite(stats["effect_floor"], "effect_floor")
    for key in ("min_support", "top_k", "feature_chunk"):
        _integer(stats[key], key)
    _integer(stats["bootstrap_draws"], "bootstrap_draws", 100)
    _integer(stats["seed"], "statistics.seed", 0)
    _finite(stats["alpha"], "alpha", .000001, .5)
    if not isinstance(stats["inference_steps"], list) or len(set(stats["inference_steps"])) != len(stats["inference_steps"]):
        raise ValueError("inference_steps must be an explicit unique list, possibly empty")
    for step in stats["inference_steps"]:
        _integer(step, "inference step", 1)
    similarity = config.setdefault("similarity", {})
    if not isinstance(similarity, dict) or set(similarity) - {"arms", "top_ks", "cross_seed"}:
        raise ValueError("unknown similarity fields")
    similarity.setdefault("arms", [])
    similarity.setdefault("top_ks", [20, 50, 100])
    similarity.setdefault("cross_seed", True)
    if (not isinstance(similarity["arms"], list) or
            any(not isinstance(a, str) or not a.strip() for a in similarity["arms"]) or
            len(set(similarity["arms"])) != len(similarity["arms"])):
        raise ValueError("similarity.arms must be a unique list of arm names")
    if (not isinstance(similarity["top_ks"], list) or not similarity["top_ks"] or
            any(type(k) is not int or k < 1 for k in similarity["top_ks"]) or
            len(set(similarity["top_ks"])) != len(similarity["top_ks"])):
        raise ValueError("similarity.top_ks must be unique positive integers")
    if type(similarity["cross_seed"]) is not bool:
        raise ValueError("similarity.cross_seed must be boolean")
    trajectory = config["trajectory"]
    if set(trajectory) - {"features", "feature_selection_file", "top_k", "selection_step", "selection_seed", "off_threshold", "on_threshold", "min_late_points", "max_step_gap", "selection_mode", "transient_top_k"}:
        raise ValueError("unknown trajectory fields")
    trajectory.setdefault("selection_seed", 42)
    trajectory.setdefault("selection_mode", "endpoint")
    trajectory.setdefault("transient_top_k", trajectory["top_k"])
    if trajectory["selection_mode"] not in ("endpoint", "endpoint_and_transient"):
        raise ValueError("unknown trajectory.selection_mode")
    _integer(trajectory["transient_top_k"], "trajectory.transient_top_k")
    _integer(trajectory["selection_seed"], "trajectory.selection_seed", 0)
    for key in ("top_k", "selection_step", "min_late_points", "max_step_gap"):
        _integer(trajectory[key], "trajectory." + key, 2 if key == "min_late_points" else 1)
    _finite(trajectory["off_threshold"], "off_threshold", 0, 1)
    _finite(trajectory["on_threshold"], "on_threshold", 0, 1)
    if trajectory["on_threshold"] <= trajectory["off_threshold"]:
        raise ValueError("on_threshold must exceed off_threshold")
    if "features" in trajectory and trajectory.get("feature_selection_file"):
        raise ValueError("use either explicit features or a frozen selection file")
    rows, bank = load_bank(config["bank"])
    _, questions = observation_rows(rows, config["split"], config["segment"])
    dictionary = load_dictionary(config["dictionary"])
    if dictionary.metadata["bank_id"] != bank["bank_id"]:
        raise ValueError("dictionary and bank differ")
    if any(len(r["input_ids"]) > config["max_length"] for r in rows):
        raise ValueError("max_length does not cover the full frozen bank")
    if stats["min_support"] > len(questions):
        raise ValueError("min_support exceeds available questions")
    features = trajectory.get("features")
    inputs = {config["bank"]: fingerprint(config["bank"]), config["dictionary"]: fingerprint(config["dictionary"])}
    if trajectory.get("feature_selection_file"):
        path = _path(trajectory["feature_selection_file"], base)
        selection = read_json(path)
        verify(selection, "selection_id")
        if (selection["dictionary_id"] != dictionary.metadata["dictionary_id"] or selection["bank_id"] != bank["bank_id"]
                or selection.get("segment") != config["segment"] or selection["split"] == "confirmation"):
            raise ValueError("selection must come from the same dictionary/bank/segment before confirmation")
        features = selection["features"]
        trajectory["feature_selection_file"] = path
        inputs[path] = fingerprint(path)
    if features is not None:
        if not isinstance(features, list) or len(set(features)) != len(features) or any(type(f) is not int or not 0 <= f < len(dictionary.W_dec) for f in features):
            raise ValueError("invalid or duplicate trajectory features")
        trajectory["features"] = list(features)
    elif config["split"] != "discovery":
        raise ValueError("automatic feature selection is restricted to discovery; supply frozen features")
    contrasts = config.get("contrasts", [])
    if not contrasts or any(set(c) != {"id", "left", "right"} for c in contrasts):
        raise ValueError("supply explicit left/right matched contrasts")
    if len({identifier(c["id"]) for c in contrasts}) != len(contrasts) or any(c["left"] == c["right"] for c in contrasts):
        raise ValueError("contrast IDs must be unique and arms distinct")
    inventory = discover(config, base)
    states = [s for s in inventory["states"] if s["kind"] == "base" or s["seed"] in config["seeds"]]
    extraction_dtypes = {s["extraction_dtype"].removeprefix("torch.") for s in states if s.get("extraction_dtype")}
    if len(extraction_dtypes) > 1:
        raise ValueError("existing caches mix extraction dtypes; use a common numerical protocol")
    if extraction_dtypes and any(not s.get("cache") for s in states) and config["dtype"] not in extraction_dtypes:
        raise ValueError("new extraction dtype differs from existing caches")
    base_states = [s for s in states if s["kind"] == "base"]
    if len(base_states) != 1 or not any(s["kind"] == "rl" for s in states):
        raise ValueError("need exactly one base measurement and at least one RL state")
    if any(s["kind"] == "rl" and s["trainer_step"] == 0 for s in states):
        raise ValueError("RL step 0 aliases must be resolved to the single base measurement")
    arms = {s["arm"] for s in states if s["kind"] == "rl"}
    if set(similarity["arms"]) - arms:
        raise ValueError("a configured similarity arm has no discovered state")
    if any(c[k] not in arms for c in contrasts for k in ("left", "right")):
        raise ValueError("a configured contrast arm has no discovered state")
    sources = [Path(p) for p in [config["bank"], config["dictionary"], *config["cache_roots"],
                               *[r["root"] for r in config["checkpoint_roots"]], *([config["base_model"]] if config.get("base_model") else [])]]
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in sources):
        raise ValueError("run output and input roots must not contain one another")
    comparisons, gaps = [], []
    by_coordinate = {(s["arm"], s["seed"], s["trainer_step"]): s for s in states if s["kind"] == "rl"}
    for state in states:
        identifier(state["key"])
        if state["kind"] == "rl":
            comparisons.append({"kind": "base", "arm": state["arm"], "reference_arm": "base", "seed": state["seed"],
                                "step": state["trainer_step"], "new": state["key"], "old": base_states[0]["key"]})
    for contrast in contrasts:
        for seed in config["seeds"]:
            left = {t for (a, s, t) in by_coordinate if a == contrast["left"] and s == seed}
            right = {t for (a, s, t) in by_coordinate if a == contrast["right"] and s == seed}
            gaps.append({"contrast": contrast["id"], "seed": seed, "left_only_steps": sorted(left - right),
                         "right_only_steps": sorted(right - left), "common_steps": sorted(left & right)})
            if not left & right:
                raise ValueError(f"no actual common checkpoints for {contrast['id']}, seed {seed}")
            for step in sorted(left & right):
                comparisons.append({"kind": "matched", "contrast": contrast["id"], "arm": contrast["left"],
                                    "reference_arm": contrast["right"], "seed": seed, "step": step,
                                    "new": by_coordinate[contrast["left"], seed, step]["key"],
                                    "old": by_coordinate[contrast["right"], seed, step]["key"]})
    if features is None and not any(c["kind"] == "matched" and c["step"] == trajectory["selection_step"]
                                and c["seed"] == trajectory["selection_seed"] for c in comparisons):
        raise ValueError("automatic selection_step is absent from all matched comparisons")
    for comparison in comparisons:
        comparison["id"] = "cmp-" + canonical_fingerprint(comparison)[:20]
        comparison["infer"] = comparison["step"] in stats["inference_steps"]
    missing_inference = sorted(set(stats["inference_steps"]) - {c["step"] for c in comparisons})
    if missing_inference:
        raise ValueError(f"requested inference steps do not exist: {missing_inference}")
    for directory in (Path(__file__).parent, Path(__file__).parents[1] / "sae"):
        inputs.update({str(p): digest(p) for p in sorted(directory.glob("*.py"))})
    for source in (Path(__file__).parents[1] / "identity.py", Path(__file__).parents[1] / "output_dynamics.py",
                   Path(__file__).parents[1] / "third_party.py", Path(__file__).parents[1] / "chapter5/artifacts.py",
                   Path(__file__).parents[2] / "scripts/paper_figure_style.py"):
        inputs[str(source)] = digest(source)
    plan = seal({"schema_version": 1, "output_root": str(output), "config": config, "inventory": inventory,
                 "states": states, "comparisons": comparisons, "pairing_gaps": gaps,
                 "questions": questions, "bank_id": bank["bank_id"], "dictionary_id": dictionary.metadata["dictionary_id"],
                 "inputs": inputs, "created_from": str(config_path),
                 "scope": "all discovered checkpoints, frozen dictionary; no interpolation or missing-state imputation"}, "plan_id")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", plan)
    write_json(output / "inventory.json", inventory)
    write_json(output / "coverage.json", {"states": [{k: s.get(k) for k in ("key", "kind", "arm", "seed", "trainer_step", "cache", "model", "format")} for s in states],
                                           "pairing_gaps": gaps})
    return plan


def load_plan(root):
    root = Path(root).resolve()
    plan = read_json(root / "plan.json")
    verify(plan, "plan_id")
    if plan["output_root"] != str(root):
        raise ValueError("frozen plan output directory changed")
    for path, expected in plan["inputs"].items():
        if fingerprint(path) != expected:
            raise ValueError(f"frozen input changed: {path}")
    return plan


def run(root, *, device=None, max_states=None, worker_index=0, workers=1):
    from xrl_analysis.feature_dynamics.prepare import prepare_state
    from xrl_analysis.feature_dynamics.reduction import reduce_cache
    from xrl_analysis.sae.dictionary import load_dictionary

    root = Path(root).resolve()
    plan = load_plan(root)
    config = plan["config"]
    _integer(workers, "workers")
    _integer(worker_index, "worker_index", 0)
    if worker_index >= workers:
        raise ValueError("worker_index must be smaller than workers")
    if max_states is not None:
        _integer(max_states, "max_states")
    device = device or config["device"]
    bank, _ = load_bank(config["bank"])
    dictionary = load_dictionary(config["dictionary"], device)
    executed, verified_count = 0, 0
    assigned = [s for i, s in enumerate(plan["states"]) if i % workers == worker_index]
    for state in assigned:
        output = within(root, "readouts/" + identifier(state["key"]))
        existed = (output / "manifest.json").exists()
        if not existed and max_states is not None and executed >= max_states:
            break
        lock = within(root, "locks/" + state["key"] + ".lock")
        lock.parent.mkdir(parents=True, exist_ok=True)
        # COSEC: per-state exclusive locks also protect overlapping worker partitions.
        with lock.open("x") as stream:
            stream.write(f"pid={os.getpid()}\n")
        try:
            print(f"Reading {state['arm']} seed={state['seed']} step={state['trainer_step']}", flush=True)
            cache = state.get("cache") or prepare_state(state, config["bank"], config["dictionary"], within(root, "prepared"),
                                                        device=device, dtype=config["dtype"], max_length=config["max_length"])
            reduce_cache(cache, dictionary, bank, output, split=config["split"], segment=config["segment"],
                         batch_size=config["encode_batch_size"], device=device, expected_state=state)
            verified_count += 1
            executed += int(not existed)
        finally:
            lock.unlink()
    return {"plan_id": plan["plan_id"], "executed": executed, "verified": verified_count,
            "assigned": len(assigned), "complete": verified_count == len(assigned),
            "workers": workers, "worker_index": worker_index}


def _csv(path, records, fields):
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def summarize(root, output):
    from xrl_analysis.feature_dynamics.reduction import load_readout, validate_source
    from xrl_analysis.feature_dynamics.selection import select_trajectory_features
    from xrl_analysis.feature_dynamics.similarity import summarize_similarities
    from xrl_analysis.feature_dynamics.statistics import classify_trajectory, summarize_pair
    from xrl_analysis.sae.dictionary import load_dictionary

    root, output = Path(root).resolve(), Path(output).resolve()
    plan = load_plan(root)
    if output.exists():
        raise FileExistsError("summary requires a new directory")
    config, questions = plan["config"], plan["questions"]
    stats, trajectory = config["statistics"], config["trajectory"]
    dictionary = load_dictionary(config["dictionary"])
    norm = (dictionary.W_dec * dictionary.scale).norm(dim=1).cpu().numpy()
    # Validate EVERY expected state before creating a report or selecting features.
    readout_ids = {}
    for state in plan["states"]:
        data = load_readout(within(root, "readouts/" + state["key"]))
        m = data["manifest"]
        if (m["questions"] != questions or m["dictionary_id"] != plan["dictionary_id"] or m["bank_id"] != plan["bank_id"]
                or m["split"] != config["split"] or m["segment"] != config["segment"]):
            raise ValueError("states use different observations or dictionaries")
        validate_source(m, state)
        readout_ids[state["key"]] = m["readout_id"]
    cells = {"all": np.arange(len(questions))}
    for difficulty in sorted({q["difficulty_initial"] for q in questions}):
        cells[difficulty] = np.array([i for i, q in enumerate(questions) if q["difficulty_initial"] == difficulty])
    # Multiplicity spans every requested contrast/state and observation stratum;
    # summarize_pair supplies simultaneous feature intervals within each cell.
    tests = sum(c["infer"] for c in plan["comparisons"]) * len(cells)
    per_cell_alpha = stats["alpha"] / max(1, tests)
    output.mkdir(parents=True, exist_ok=False)
    (output / "comparisons").mkdir()
    comparisons, flat, selection_series = [], [], {}
    for comparison in plan["comparisons"]:
        new = load_readout(within(root, "readouts/" + comparison["new"]))
        old = load_readout(within(root, "readouts/" + comparison["old"]))
        rows, arrays = [], {}
        for cell_index, (stratum, indices) in enumerate(cells.items()):
            q = [questions[i] for i in indices]
            eligible = len({r["family_id"] for r in q}) >= 2 and len(q) >= stats["min_support"]
            infer = comparison["infer"] and eligible
            result = summarize_pair({k: new[k][indices] for k in ("mean_activation", "firing_rate")},
                                    {k: old[k][indices] for k in ("mean_activation", "firing_rate")}, q, norm,
                                    effect_floor=stats["effect_floor"], min_support=stats["min_support"],
                                    top_k=stats["top_k"], infer=infer, bootstrap_draws=stats["bootstrap_draws"],
                                    alpha=per_cell_alpha, seed=stats["seed"], feature_chunk=stats["feature_chunk"])
            row = {**result["summary"], "stratum": stratum, "infer": infer,
                   "inference_unavailable": comparison["infer"] and not eligible,
                   "array_prefix": f"cell_{cell_index}__"}
            rows.append(row)
            flat.append({**comparison, **row})
            arrays.update({f"cell_{cell_index}__{k}": v for k, v in result["arrays"].items()})
            if (stratum == "all" and comparison["kind"] == "matched" and comparison["step"] <= trajectory["selection_step"]
                    and comparison["seed"] == trajectory["selection_seed"]):
                selection_series.setdefault(comparison["contrast"], {})[comparison["step"]] = {
                    key: result["arrays"][key] for key in ("mean_delta", "descriptive_classification")}
        path = within(output, "comparisons/" + comparison["id"] + ".npz")
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        comparisons.append({**comparison, "cells": rows, "features_file": str(path.relative_to(output)), "sha256": digest(path)})
    features = trajectory.get("features")
    selection_details = {}
    if features is None:
        selection_details = select_trajectory_features(
            selection_series, selection_step=trajectory["selection_step"], top_k=trajectory["top_k"],
            mode=trajectory["selection_mode"], effect_floor=stats["effect_floor"], transient_top_k=trajectory["transient_top_k"])
        features = selection_details.pop("features")
    selection = seal({"schema_version": 1, "plan_id": plan["plan_id"], "dictionary_id": plan["dictionary_id"],
                      "bank_id": plan["bank_id"], "split": config["split"], "segment": config["segment"], "features": features,
                      "rule": "explicit frozen IDs" if trajectory.get("features") is not None else
                              "supported matched endpoint effects; optional separate transient quota through selection_step; discovery only",
                      "selection_mode": trajectory["selection_mode"], "top_k": trajectory["top_k"],
                      "transient_top_k": trajectory["transient_top_k"], **selection_details,
                      "selection_step": trajectory["selection_step"], "selection_seed": trajectory["selection_seed"],
                      "source_selection": trajectory.get("feature_selection_file")}, "selection_id")
    write_json(output / "feature_selection.json", selection)
    similarities, similarity_gaps = summarize_similarities(comparisons, output, config["similarity"])
    base = next(s for s in plan["states"] if s["kind"] == "base")
    means, firing, supports = {}, {}, {}
    for state in plan["states"]:
        data = load_readout(within(root, "readouts/" + state["key"]))
        means[state["key"]] = np.asarray(data["mean_activation"]).mean(0, dtype=np.float64)
        firing[state["key"]] = np.asarray(data["firing_rate"]).mean(0, dtype=np.float64)
        supports[state["key"]] = (np.asarray(data["firing_rate"]) > 0).sum(0)
    trajectories, trajectory_rows, events = [], [], []
    groups = sorted({(s["arm"], s["seed"]) for s in plan["states"] if s["kind"] == "rl"})
    for arm, seed in groups:
        states = [base, *sorted([s for s in plan["states"] if s["kind"] == "rl" and s["arm"] == arm and s["seed"] == seed],
                               key=lambda s: s["trainer_step"])]
        amplitudes = np.stack([means[s["key"]] * norm for s in states])
        rates = np.stack([firing[s["key"]] for s in states])
        event = classify_trajectory(states, amplitudes, rates, off_threshold=trajectory["off_threshold"],
                                    on_threshold=trajectory["on_threshold"], effect_floor=stats["effect_floor"],
                                    min_late_points=trajectory["min_late_points"], max_step_gap=trajectory["max_step_gap"])
        event_key = "trajectory-" + canonical_fingerprint([arm, seed])[:20]
        event_path = within(output, "comparisons/" + event_key + ".npz")
        with event_path.open("xb") as stream:
            np.savez_compressed(stream, **event["arrays"])
        events.append({"arm": arm, "seed": seed, "summary": event["summary"], "file": str(event_path.relative_to(output)),
                       "sha256": digest(event_path), "scope": "descriptive observed-time recruitment/suppression candidates"})
        for feature in features:
            points = [{"step": s["trainer_step"], "mean_activation": float(means[s["key"]][feature]),
                       "amplitude": float(amplitudes[i, feature]), "firing_rate": float(rates[i, feature]),
                       "conditional_mean_activation": (float(means[s["key"]][feature] / rates[i, feature])
                                                       if rates[i, feature] > 0 else None),
                       "active_questions": int(supports[s["key"]][feature]), "questions": len(questions)}
                      for i, s in enumerate(states)]
            trajectories.append({"feature_id": feature, "arm": arm, "seed": seed, "points": points})
            trajectory_rows.extend({"feature_id": feature, "arm": arm, "seed": seed, **point} for point in points)
    report = {"schema_version": 1, "plan_id": plan["plan_id"], "dictionary_id": plan["dictionary_id"],
              "bank_id": plan["bank_id"], "split": config["split"], "segment": config["segment"], "selection": selection,
              "comparisons": comparisons, "trajectories": trajectories, "events": events,
              "similarities": similarities, "similarity_pairing_gaps": similarity_gaps,
              "similarity_config": config["similarity"],
              "coverage": plan["inventory"].get("coverage", []), "pairing_gaps": plan["pairing_gaps"],
              "readout_ids": readout_ids, "max_step_gap": trajectory["max_step_gap"],
              "extraction_protocol": {"new_cache_dtype": config["dtype"],
                                      "existing_cache_dtypes": sorted({s["extraction_dtype"] for s in plan["states"] if s.get("extraction_dtype")}),
                                      "unknown_cache_dtype_states": [s["key"] for s in plan["states"] if s.get("cache") and not s.get("extraction_dtype")]},
              "inference": {"steps": stats["inference_steps"], "global_alpha": stats["alpha"],
                            "allocated_cell_alpha": per_cell_alpha, "planned_cells": tests,
                            "unit": "paired questions, resampled by family; RL seeds reported separately"},
              "limitations": ["All discovered times are described; only prespecified inference_steps receive simultaneous intervals.",
                              "Similarity metrics use descriptive supported changes, not significance or equivalence tests; empty comparisons are undefined.",
                              "Transient candidates return near zero mean at the declared endpoint; this is not evidence of population-level absence.",
                              "Candidate recruitment in sampled text does not establish new capability or persistent activity between observations.",
                              "Shared dictionary is fixed; feature changes do not explain all hidden-state changes or prove mediation."]}
    write_json(output / "summary.json", report)
    _csv(output / "comparison_summary.csv", flat, ["id", "kind", "arm", "reference_arm", "seed", "step", "stratum", "infer",
                                                   "questions", "families", "reinforced", "suppressed", "unresolved", "descriptive_reinforced",
                                                   "descriptive_suppressed", "descriptive_unresolved", "top_k_mass", "effective_features"])
    _csv(output / "trajectories.csv", trajectory_rows, ["feature_id", "arm", "seed", "step", "amplitude", "mean_activation", "firing_rate", "conditional_mean_activation", "active_questions", "questions"])
    similarity_fields = ["basis", "kind", "left_arm", "right_arm", "left_reference", "right_reference", "left_seed",
                         "right_seed", "step", "stratum", "left_comparison", "right_comparison"]
    similarity_rows, topk_rows = [], []
    for row in similarities:
        flattened = {key: value for key, value in row.items() if key not in ("reinforced", "suppressed", "changed", "top_k")}
        for name in ("reinforced", "suppressed", "changed"):
            flattened.update({name + "_" + key: value for key, value in row[name].items()})
        similarity_rows.append(flattened)
        topk_rows.extend({**{key: row[key] for key in similarity_fields}, **point} for point in row["top_k"])
    _csv(output / "feature_similarity.csv", similarity_rows,
         [*similarity_fields, "classification_kind", "features", "cosine", "left_l2", "right_l2", "l2_ratio_left_to_right",
          "shared_changed", "sign_agreement", "opposite_direction_count",
          *[name + "_" + key for name in ("reinforced", "suppressed", "changed")
            for key in ("left_count", "right_count", "intersection", "union", "jaccard")]])
    _csv(output / "feature_overlap_topk.csv", topk_rows,
         [*similarity_fields, "k", "left_count", "right_count", "intersection", "union", "jaccard",
          "overlap_fraction", "expected_random_intersection", "adjusted_overlap"])
    write_json(output / "completion.json", seal({"plan_id": plan["plan_id"], "report_sha256": digest(output / "summary.json"),
                                                "files": {str(p.relative_to(output)): digest(p) for p in sorted(output.rglob("*")) if p.is_file()}}, "summary_id"))
    return report


def status(root):
    root = Path(root).resolve()
    plan = load_plan(root)
    rows = []
    for state in plan["states"]:
        path = within(root, "readouts/" + state["key"])
        rows.append({"key": state["key"], "arm": state["arm"], "seed": state["seed"], "step": state["trainer_step"],
                     "status": "completed_manifest_present" if (path / "manifest.json").exists() else "partial" if path.exists() else "pending"})
    return {"plan_id": plan["plan_id"], "states": rows, "pairing_gaps": plan["pairing_gaps"]}
