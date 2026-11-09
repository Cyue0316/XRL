"""Freeze interpretation inputs without running a model or selecting on confirmation."""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

from xrl_analysis.chapter5.artifacts import fingerprint, read_json, seal, verify
from xrl_analysis.feature_dynamics.inventory import checkpoint_format, validate_cache
from xrl_analysis.feature_dynamics.pipeline import load_plan as load_dynamics_plan
from xrl_analysis.feature_dynamics.reduction import load_readout
from xrl_analysis.feature_explanations.measure import matched_controls, segment_records
from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.sae.data import ActivationCache, digest, load_bank, within, write_json
from xrl_analysis.sae.dictionary import load_dictionary
from xrl_analysis.sae.model_io import model_fingerprint
from xrl_analysis.third_party import REPO_ROOT


def _integer(value, name, low=1):
    if type(value) is not int or value < low:
        raise ValueError(f"invalid {name}")


def _number(value, name, low=0):
    if type(value) not in (int, float) or not math.isfinite(value) or value < low:
        raise ValueError(f"invalid {name}")


def _path(value, base):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected an explicit local path")
    return str((base / Path(value).expanduser()).resolve(strict=True))


def _options(value, defaults, name):
    if not isinstance(value, dict) or set(value) - defaults.keys():
        raise ValueError(f"unknown {name} options")
    return {**defaults, **value}


def balanced_rows(rows, split, limit, seed):
    """Freeze one response per question, round-robin over observation difficulties."""
    questions = defaultdict(list)
    for row in rows:
        if row["split"] == split:
            questions[row["sample_id"]].append(row)
    groups = defaultdict(list)
    for question, responses in questions.items():
        selected = min(responses, key=lambda r: canonical_fingerprint([seed, r["response_id"]]))
        groups[selected["difficulty_initial"]].append((canonical_fingerprint([seed, question]), selected))
    queues = {difficulty: [r for _, r in sorted(values)] for difficulty, values in sorted(groups.items())}
    result = []
    for index in range(max(map(len, queues.values()), default=0)):
        for values in queues.values():
            if index < len(values):
                result.append(values[index])
                if len(result) == limit:
                    return result
    return result


def choose_anchors(states, selection, contrasts, options):
    base = next(s for s in states if s["kind"] == "base")
    selected = {base["key"]: {"state": base, "reasons": ["base_reference"]}}
    by_coordinate = {(s["arm"], s["seed"], s["trainer_step"]): s for s in states if s["kind"] == "rl"}
    missing = []

    def add(arm, seed, step, reason):
        state = by_coordinate.get((arm, seed, step))
        if state is None:
            missing.append({"arm": arm, "seed": seed, "step": step, "reason": reason})
        else:
            selected.setdefault(state["key"], {"state": state, "reasons": []})["reasons"].append(reason)

    for arm in options["arms"]:
        for seed in options["seeds"]:
            for step in options["steps"]:
                add(arm, seed, step, "configured_step")
                if options["include_matched"]:
                    for contrast in contrasts:
                        if contrast["left"] == arm:
                            add(contrast["right"], seed, step, "matched_configured_step")
    if options["include_peaks"]:
        lookup = {c["id"]: c for c in contrasts}
        for candidate in selection.get("candidates", []):
            if candidate["reason"] != "transient":
                continue
            contrast = lookup[candidate["contrast"]]
            seed = selection["selection_seed"]
            if contrast["left"] not in options["arms"] or seed not in options["seeds"]:
                continue
            add(contrast["left"], seed, candidate["peak_step"], f"feature-{candidate['feature_id']}-peak")
            if options["include_matched"]:
                add(contrast["right"], seed, candidate["peak_step"], "matched_peak")
    return list(selected.values()), missing


def freeze(config_path, output):
    from transformers import AutoTokenizer

    config_path = Path(config_path).resolve(strict=True)
    output = Path(output).expanduser()
    if output.exists() or output.is_symlink():
        raise FileExistsError("explanation output must be a new directory")
    output = output.resolve()
    config = read_json(config_path)
    allowed = {"schema_version", "dynamics_plan", "dynamics_report", "tokenizer", "tokenizer_id", "tokenizer_note",
               "device", "dtype", "anchors", "cards", "lens", "validation", "model_overrides", "generation"}
    if not isinstance(config, dict) or set(config) - allowed or config.get("schema_version") != 1:
        raise ValueError("unknown explanation configuration/schema")
    for key in ("dynamics_plan", "dynamics_report", "tokenizer"):
        config[key] = _path(config[key], config_path.parent)
    config.setdefault("device", "cuda")
    config.setdefault("dtype", "float32")
    if config["dtype"] not in ("float32", "bfloat16"):
        raise ValueError("unsupported interpretation dtype")
    if not isinstance(config.get("tokenizer_note"), str) or not config["tokenizer_note"].strip():
        raise ValueError("record how tokenizer compatibility with the frozen bank was audited")
    source = load_dynamics_plan(config["dynamics_plan"])
    report_path = Path(config["dynamics_report"])
    report = read_json(report_path)
    completion = read_json(report_path.parent / "completion.json")
    verify(completion, "summary_id")
    if completion["report_sha256"] != digest(report_path) or completion["plan_id"] != source["plan_id"]:
        raise ValueError("dynamics report completion mismatch")
    selection = report["selection"]
    verify(selection, "selection_id")
    if (report["plan_id"] != source["plan_id"] or selection["plan_id"] != source["plan_id"] or
            report["split"] != "discovery" or selection["split"] != "discovery"):
        raise ValueError("explanations require a completed discovery dynamics report")
    bank_path, dictionary_path = source["config"]["bank"], source["config"]["dictionary"]
    rows, bank_manifest = load_bank(bank_path)
    dictionary = load_dictionary(dictionary_path)
    if any(report[k] != source[k] or selection[k] != source[k] for k in ("bank_id", "dictionary_id")):
        raise ValueError("selection dictionary/bank mismatch")
    if report["segment"] != source["config"]["segment"] or selection.get("segment") != report["segment"]:
        raise ValueError("selection segment mismatch")
    features = selection["features"]
    if not features or len(set(features)) != len(features) or any(type(f) is not int or not 0 <= f < len(dictionary.W_dec) for f in features):
        raise ValueError("need nonempty frozen discovery feature IDs")
    if {r["tokenizer_id"] for r in rows} != {config.get("tokenizer_id")}:
        raise ValueError("tokenizer_id must match the frozen bank contract")
    tokenizer = AutoTokenizer.from_pretrained(config["tokenizer"], local_files_only=True, trust_remote_code=False)
    vocab = tokenizer.get_vocab()
    vocabulary_ids = set(vocab.values())
    if any(i not in vocabulary_ids for r in rows for i in r["input_ids"]):
        raise ValueError("bank tokens are outside the supplied tokenizer vocabulary")
    config["tokenizer_vocabulary_hash"] = canonical_fingerprint(vocab)
    anchors = _options(config.get("anchors", {}), {"arms": source["config"].get("similarity", {}).get("arms") or
                                                   sorted({c["left"] for c in source["config"]["contrasts"]}),
                                                 "seeds": [selection["selection_seed"]], "steps": [selection["selection_step"]],
                                                 "include_peaks": True, "include_matched": True}, "anchors")
    if (not isinstance(anchors["arms"], list) or not anchors["arms"] or
            any(not isinstance(a, str) or not a.strip() for a in anchors["arms"]) or
            len(set(anchors["arms"])) != len(anchors["arms"])):
        raise ValueError("anchors.arms must be a nonempty list")
    for name in ("seeds", "steps"):
        if not isinstance(anchors[name], list) or not anchors[name]:
            raise ValueError(f"anchors.{name} must be nonempty")
        for value in anchors[name]:
            _integer(value, name, 0 if name == "seeds" else 1)
        if len(set(anchors[name])) != len(anchors[name]):
            raise ValueError(f"anchors.{name} must be unique")
    for name in ("include_peaks", "include_matched"):
        if type(anchors[name]) is not bool:
            raise ValueError(f"anchors.{name} must be boolean")
    cards = _options(config.get("cards", {}), {"scope": "anchors", "count": 8, "position_bins": 4, "context_tokens": 24}, "cards")
    if cards["scope"] not in ("anchors", "all"):
        raise ValueError("cards.scope must be anchors or all")
    for name in ("count", "position_bins", "context_tokens"):
        _integer(cards[name], "cards." + name)
    lens = _options(config.get("lens", {}), {"max_sequences": 100, "max_seq_len": 128, "skip_first": 16,
                                            "dim_batch": 8, "top_k": 20, "seed": 42}, "lens")
    for name, value in lens.items():
        _integer(value, "lens." + name, 0 if name in ("seed", "skip_first") else 1)
    if lens["top_k"] > len(tokenizer) or lens["max_seq_len"] <= lens["skip_first"] + 1:
        raise ValueError("invalid lens vocabulary or position budget")
    validation = _options(config.get("validation", {}), {"enabled": True, "split": "confirmation", "max_questions": 32,
                             "dose": .001, "fd_atol": .00001, "fd_rtol": .1, "noop_atol": .000001,
                             "scales": [0., .5, 1., 1.5], "restore": True, "norm_ratio": 1.25, "firing_ratio": 2.}, "validation")
    if any(type(validation[k]) is not bool for k in ("enabled", "restore")) or validation["split"] not in ("validation", "confirmation"):
        raise ValueError("invalid held-out validation options")
    _integer(validation["max_questions"], "validation.max_questions")
    for name in ("dose", "fd_atol", "fd_rtol", "noop_atol", "norm_ratio", "firing_ratio"):
        _number(validation[name], name, 1 if name.endswith("ratio") else 0)
    if validation["dose"] <= 0 or not isinstance(validation["scales"], list) or not validation["scales"] or 1 not in validation["scales"]:
        raise ValueError("validation needs a positive derivative dose and a scale=1 self-patch control")
    for scale in validation["scales"]:
        _number(scale, "feature scale")
    fit_rows = balanced_rows([r for r in rows if min(len(r["input_ids"]), lens["max_seq_len"]) > lens["skip_first"] + 1],
                             "fit", lens["max_sequences"], lens["seed"])
    validation_rows = balanced_rows(segment_records(rows, validation["split"], report["segment"]),
                                    validation["split"], validation["max_questions"], lens["seed"])
    if not fit_rows or (validation["enabled"] and not validation_rows):
        raise ValueError("no eligible fit or held-out validation observations")
    selected, missing = choose_anchors(source["states"], selection, source["config"]["contrasts"], anchors)
    if not any(a["state"]["kind"] == "rl" for a in selected):
        raise ValueError("no requested RL interpretation anchors were found")
    anchor_keys = {a["state"]["key"] for a in selected}
    wanted = source["states"] if cards["scope"] == "all" else [a["state"] for a in selected]
    overrides = config.get("model_overrides", {})
    if not isinstance(overrides, dict) or set(overrides) - anchor_keys:
        raise ValueError("model_overrides keys must name selected anchor state keys")
    overrides = {key: _path(path, config_path.parent) for key, path in overrides.items()}
    inputs = {str(report_path): digest(report_path), str(report_path.parent / "completion.json"): digest(report_path.parent / "completion.json"),
              str(Path(config["dynamics_plan"]) / "plan.json"): digest(Path(config["dynamics_plan"]) / "plan.json"),
              bank_path: fingerprint(bank_path), dictionary_path: fingerprint(dictionary_path), config["tokenizer"]: fingerprint(config["tokenizer"])}
    assets = {}
    for state in wanted:
        key = state["key"]
        readout_root = within(config["dynamics_plan"], "readouts/" + key)
        readout = load_readout(readout_root)
        if readout["manifest"]["readout_id"] != report["readout_ids"][key]:
            raise ValueError("readout differs from completed dynamics report")
        cache_path = Path(state["cache"]) if state.get("cache") else within(config["dynamics_plan"], "prepared/" + key + "/cache")
        cache = validate_cache(ActivationCache(cache_path), rows, dictionary)
        if cache.manifest["cache_id"] != readout["manifest"]["cache_id"]:
            raise ValueError("interpretation cache differs from dynamics readout")
        inputs[str(cache_path)] = fingerprint(cache_path)
        inputs[str(readout_root)] = fingerprint(readout_root)
        asset = {"state": state, "cache": str(cache_path), "cache_id": cache.manifest["cache_id"],
                 "cache_dtype": cache.manifest.get("dtype"),
                 "model_fingerprint": cache.manifest["state"]["model_fingerprint"]}
        if key in anchor_keys:
            candidates = [overrides[key]] if key in overrides else [
                str(within(config["dynamics_plan"], "prepared/" + key + "/model")), state.get("model")]
            for candidate in filter(None, candidates):
                path = Path(candidate)
                if path.is_dir():
                    fmt, details = checkpoint_format(path)
                    if fmt == "hf" and model_fingerprint(path) == asset["model_fingerprint"]:
                        asset.update(model=str(path), model_format="hf")
                        break
                    if (fmt == "fsdp" and cache.manifest["state"].get("source_fingerprint") == details.get("source_fingerprint")):
                        asset.update(model=str(path), model_format="fsdp", source_fingerprint=details["source_fingerprint"])
                        break
            if "model" not in asset:
                raise ValueError(f"no proven matching weights for {key}; provide a matching HF model_overrides entry")
            inputs[asset["model"]] = fingerprint(asset["model"])
        assets[key] = asset
    base = next(a for a in assets.values() if a["state"]["kind"] == "base")
    base_readout = load_readout(within(config["dynamics_plan"], "readouts/" + base["state"]["key"]))
    controls = matched_controls(dictionary, base_readout["firing_rate"].mean(0), features,
                                norm_ratio=validation["norm_ratio"], firing_ratio=validation["firing_ratio"])
    config.update(anchors=anchors, cards=cards, lens=lens, validation=validation, model_overrides=overrides)
    # Optional free-generation configuration is audited separately, before any job runs.
    from xrl_analysis.feature_explanations.generation import freeze_generation
    generation = freeze_generation(config.get("generation"), rows, config_path.parent, validation["split"], config["tokenizer_id"])
    if generation:
        inputs.update({path: fingerprint(path) for path in generation["input_paths"]})
        inputs[str(REPO_ROOT / "verl/utils/reward_score/math_verify.py")] = digest(REPO_ROOT / "verl/utils/reward_score/math_verify.py")
    directories = [Path(__file__).parent, REPO_ROOT / "xrl_analysis/mechanisms", REPO_ROOT / "xrl_analysis/sae",
                   REPO_ROOT / "xrl_analysis/feature_dynamics", REPO_ROOT / "3rdparty/jacobian-lens/jlens"]
    for directory in directories:
        inputs.update({str(p): digest(p) for p in directory.rglob("*.py")})
    for path in (REPO_ROOT / "xrl_analysis/adapters.py", REPO_ROOT / "xrl_analysis/third_party.py",
                 REPO_ROOT / "xrl_analysis/identity.py", REPO_ROOT / "xrl_analysis/chapter5/artifacts.py"):
        inputs[str(path)] = digest(path)
    for path in [*inputs, config["dynamics_plan"], str(report_path.parent)]:
        if output.is_relative_to(path) or Path(path).is_relative_to(output):
            raise ValueError("explanation output must be separate from input artifacts")
    jobs = [{"id": "cards-" + key, "kind": "cards", "state_key": key} for key in assets]
    jobs += [{"id": "model-" + a["state"]["key"], "kind": "model", "state_key": a["state"]["key"]} for a in selected]
    plan = seal({"schema_version": 1, "output_root": str(output), "config": config, "inputs": inputs,
                 "bank": bank_path, "dictionary": dictionary_path, "bank_id": bank_manifest["bank_id"],
                 "dictionary_id": dictionary.metadata["dictionary_id"], "segment": report["segment"],
                 "source_plan_id": source["plan_id"], "selection": selection, "features": features,
                 "anchors": selected, "missing_anchors": missing, "assets": assets, "jobs": jobs,
                 "fit_rows": fit_rows, "validation_rows": validation_rows, "controls": controls,
                 "generation": generation, "trajectories": report["trajectories"], "max_step_gap": report["max_step_gap"],
                 "max_length": source["config"]["max_length"]}, "plan_id")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", plan)
    return plan


def load_plan(root):
    root = Path(root).resolve()
    plan = read_json(root / "plan.json")
    verify(plan, "plan_id")
    if plan["output_root"] != str(root):
        raise ValueError("explanation plan moved; freeze a new plan")
    for path, expected in plan["inputs"].items():
        if fingerprint(path) != expected:
            raise ValueError(f"frozen explanation input changed: {path}")
    return plan
