"""Runnable preparation, attribution, calibration and intervention commands."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.output_dynamics import _read_jsonl
from xrl_analysis.sae.data import digest, load_bank, write_json
from xrl_analysis.third_party import REPO_ROOT


def read_json(path):
    return json.loads(Path(path).read_text())


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    names = ("freeze-target", "freeze-groups", "freeze-gradient", "target-check", "score", "calibrate", "marginal", "select",
             "cards", "lens", "output-link", "sample", "run", "generate-eval", "pathway")
    for name in names:
        c = commands.add_parser(name)
        c.add_argument("--output", required=True)
        if name in ("freeze-gradient", "target-check", "score", "calibrate", "marginal", "lens", "output-link", "sample", "run", "generate-eval"):
            c.add_argument("--model", required=True, help="local merged HF safetensors checkpoint")
            c.add_argument("--device", default="cpu")
            c.add_argument("--max-length", type=int, default=8192)
        if name in ("freeze-target", "freeze-gradient", "target-check", "score", "calibrate", "marginal", "cards", "lens", "output-link", "run"):
            c.add_argument("--dictionary", required=True)
        if name in ("freeze-target", "freeze-gradient", "target-check", "score", "calibrate", "marginal", "cards", "output-link", "sample", "run"):
            c.add_argument("--bank", required=True)
        if name in ("freeze-gradient", "target-check", "score", "calibrate", "marginal", "run"):
            c.add_argument("--target", required=True, help="immutable JSON from freeze-target")
            c.add_argument("--parameter-prefix", action="append", default=[])
        if name in ("freeze-groups", "target-check", "score", "calibrate", "marginal", "sample", "run", "generate-eval"):
            c.add_argument("--config", default=str(REPO_ROOT / "config/analysis/mechanisms_restart.json"))
        if name in ("score", "calibrate", "marginal"):
            c.add_argument("--groups", required=True)
        if name in ("calibrate", "marginal"):
            c.add_argument("--optimizer-state", help="safe optimizer directory exported by this runner")
        elif name == "run":
            state_route = c.add_mutually_exclusive_group()
            state_route.add_argument("--optimizer-state", help="continue the same branch from its saved optimizer")
            state_route.add_argument("--restart-optimizer-state", help="start a new branch from this common safe optimizer state")
        if name in ("cards", "lens", "output-link"):
            c.add_argument("--features", type=int, nargs="+", required=True)
        if name in ("cards", "output-link"):
            c.add_argument("--split", default="discovery", choices=("validation", "discovery", "confirmation"))
        if name in ("sample", "run", "generate-eval"):
            c.add_argument("--prompts", required=True, help="pretokenized prompt JSONL")
            c.add_argument("--tokenizer", required=True, help="local tokenizer directory")
            c.add_argument("--seed", type=int, default=42)
        if name in ("sample", "run"):
            c.add_argument("--reference", required=True, help="original frozen KL reference, distinct from actor anchor")
        if name == "freeze-target":
            c.add_argument("--spec", required=True)
        elif name == "freeze-groups":
            c.add_argument("--records", required=True)
            c.add_argument("--provenance", required=True)
        elif name == "target-check":
            c.add_argument("--epsilon", nargs="+", type=float, default=[.01, .003])
        elif name == "score":
            c.add_argument("--curvature-groups")
            c.add_argument("--damping", type=float)
            c.add_argument("--max-curvature-parameters", type=int, default=2_000_000)
            c.add_argument("--target-gradient", help="frozen gradient .pt from freeze-gradient; skip per-run recomputation")
        elif name == "calibrate":
            c.add_argument("--screening-report", required=True)
        elif name == "marginal":
            c.add_argument("--group-id", required=True)
            c.add_argument("--epsilon", nargs="+", type=float, default=[.01, .03])
        elif name == "select":
            c.add_argument("--report", required=True)
            c.add_argument("--count", type=int, default=1)
            c.add_argument("--seed", type=int, default=42)
            c.add_argument("--norm-ratio", type=float, default=1.25)
        elif name == "cards":
            c.add_argument("--cache", required=True)
            c.add_argument("--count", type=int, default=8)
        elif name == "lens":
            c.add_argument("--lens", required=True)
            c.add_argument("--top-k", type=int, default=20)
            c.add_argument("--tokenizer")
        elif name == "output-link":
            c.add_argument("--dose", type=float, default=.001)
        elif name == "sample":
            c.add_argument("--groups-per-prompt", type=int, default=4)
            c.add_argument("--phase", required=True, choices=("screening", "calibration", "curvature"))
        elif name == "run":
            route = c.add_mutually_exclusive_group(required=True)
            route.add_argument("--schedule", help="JSON list of prompt-ID lists, one update per outer element")
            route.add_argument("--prompt-id", help="one-prompt branch; repeat this prompt for --steps")
            c.add_argument("--steps", type=int, default=64)
            c.add_argument("--stop-after", type=int)
            c.add_argument("--condition", choices=("total", "task-zero", "no-update"), default="total")
            c.add_argument("--doses", type=int, nargs="+", default=[0, 1, 4, 16, 64])
            c.add_argument("--task-weights", help="JSON sample_id -> task weight; denominators unchanged")
        elif name == "generate-eval":
            c.add_argument("--samples-per-prompt", type=int, default=32)
            c.add_argument("--bank", help="frozen bank for held-out split membership audit")
            c.add_argument("--split", choices=("validation", "confirmation"), default="confirmation")
            c.add_argument("--exclude-prompts", action="append", default=[], help="training prompt JSONL; repeat for each pool")
            c.add_argument("--dictionary")
            c.add_argument("--features", nargs="+", type=int, default=[])
            c.add_argument("--feature-scale", type=float, default=0.)
        elif name == "pathway":
            c.add_argument("--positive", required=True)
            c.add_argument("--matched", required=True)
    return p


def _same_anchor(groups, actor_id):
    rows = [r for group in groups.values() for r in group]
    if {r["actor_id"] for r in rows} != {actor_id} or len({r["reference_id"] for r in rows}) != 1:
        raise ValueError("groups must come from this exact actor anchor and one reference")


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        if Path(args.output).exists():
            raise FileExistsError("output exists; choose a new artifact path")
        from xrl_analysis.mechanisms.contracts import LossContract, load_groups, runtime_metadata, save_groups
        from xrl_analysis.mechanisms.influence import score_groups, select_controls
        from xrl_analysis.mechanisms.readout import feature_cards, lens_directions, output_link, pathway_report
        from xrl_analysis.mechanisms.targets import FeatureTarget, TargetSpec, check_target, load_gradient, parameters, save_gradient
        from xrl_analysis.mechanisms.updates import OptimizerSpec, calibrate, load_optimizer, marginal
        from xrl_analysis.sae.dictionary import load_dictionary
        from xrl_analysis.sae.model_io import local_model, model_fingerprint

        report = None
        if args.command == "pathway":
            report = pathway_report(read_json(args.positive), read_json(args.matched))
        elif args.command == "select":
            report = select_controls(read_json(args.report), count=args.count, norm_ratio=args.norm_ratio, seed=args.seed)
        config = read_json(args.config) if hasattr(args, "config") else {}
        if set(config) - {"loss", "optimizer", "sampling", "description"}:
            raise ValueError("unknown mechanism config keys")
        contract = LossContract(**config.get("loss", {}))
        optimizer_spec = OptimizerSpec(**config.get("optimizer", {}))
        bank = load_bank(args.bank)[0] if getattr(args, "bank", None) else []
        dictionary = load_dictionary(args.dictionary, getattr(args, "device", "cpu")) if getattr(args, "dictionary", None) else None
        if args.command == "freeze-target":
            report = FeatureTarget(dictionary, bank, TargetSpec(**read_json(args.spec))).definition
        elif args.command == "freeze-groups":
            save_groups(args.output, _read_jsonl(Path(args.records)), contract, read_json(args.provenance))
            return 0
        elif args.command == "cards":
            from xrl_analysis.sae.data import ActivationCache
            report = feature_cards(dictionary, ActivationCache(args.cache), args.features, bank, split=args.split, count=args.count)
        model, model_id, target, named = None, None, None, None
        if hasattr(args, "model"):
            model_id = model_fingerprint(args.model)
            model = local_model(args.model, args.device, "float32",
                                attention="eager" if getattr(args, "curvature_groups", None) else None)
            if hasattr(args, "target"):
                frozen = read_json(args.target)
                target = FeatureTarget(dictionary, bank, TargetSpec(**frozen["spec"]))
                if canonical_fingerprint(target.definition) != canonical_fingerprint(frozen):
                    raise ValueError("target definition changed; freeze a new discovery target explicitly")
                named = parameters(model, args.parameter_prefix)
        if args.command == "freeze-gradient":
            baseline, gradient = target.gradient(model, named, args.max_length)
            save_gradient(args.output, baseline, gradient, {"model_fingerprint": model_id,
                          **{key: target.definition[key] for key in ("target_id", "hook", "bank_id", "dictionary_id")}})
            return 0
        if args.command == "target-check":
            report = check_target(model, target, named, epsilons=args.epsilon, max_length=args.max_length)
        groups = None
        if hasattr(args, "groups"):
            groups, saved_contract, manifest = load_groups(args.groups, bank=bank)
            if saved_contract != contract:
                raise ValueError("config and recorded loss contract differ")
            _same_anchor(groups, model_id)
        if args.command == "score":
            curvature = None
            if args.curvature_groups:
                curvature, curvature_contract, _ = load_groups(args.curvature_groups, bank=bank)
                if curvature_contract != contract:
                    raise ValueError("curvature objective contract differs")
                _same_anchor(curvature, model_id)
                if {g[0]["reference_id"] for g in curvature.values()} != {g[0]["reference_id"] for g in groups.values()}:
                    raise ValueError("curvature and candidate KL references differ")
            precomputed = None
            if args.target_gradient:
                gradient_manifest, gradient = load_gradient(args.target_gradient, named)
                if gradient_manifest["model_fingerprint"] != model_id:
                    raise ValueError("frozen gradient model fingerprint differs from this actor")
                if gradient_manifest["target_id"] != target.definition["target_id"]:
                    raise ValueError("frozen gradient target differs; refreeze explicitly")
                precomputed = (gradient_manifest["baseline"], gradient)
            report = score_groups(model, named, groups, contract, target, learning_rate=optimizer_spec.lr,
                                  curvature_groups=curvature, damping=args.damping,
                                  max_parameters=args.max_curvature_parameters, max_length=args.max_length,
                                  precomputed_gradient=precomputed)
            if precomputed is not None:
                report["frozen_gradient_sha256"] = gradient_manifest["gradient_sha256"]
            report.update(groups_artifact_id=manifest["artifact_id"], actor_id=model_id, loss_contract=asdict(contract),
                          reference_id=next(iter(groups.values()))[0]["reference_id"])
        optimizer, state = None, None
        if args.command in ("calibrate", "marginal", "run"):
            optimizer = optimizer_spec.build(named)
            state_path = args.optimizer_state or getattr(args, "restart_optimizer_state", None)
            if state_path:
                state = load_optimizer(state_path, optimizer, named, optimizer_spec)
                if state["metadata"]["model_fingerprint"] != model_id:
                    raise ValueError("optimizer continuation weights do not match this model")
        if args.command == "calibrate":
            screening = read_json(args.screening_report)
            if screening["target"]["target_id"] != target.definition["target_id"] or screening["parameter_names"] != list(named):
                raise ValueError("screening target or parameter scope differs")
            if screening["actor_id"] != model_id or canonical_fingerprint(screening["loss_contract"]) != canonical_fingerprint(asdict(contract)):
                raise ValueError("screening actor or loss contract differs")
            if {g[0]["reference_id"] for g in groups.values()} != {screening["reference_id"]}:
                raise ValueError("screening and calibration use different KL references")
            candidates = {r["sample_id"] for r in screening["group_records"]}
            if any(g[0]["sample_id"] not in candidates for g in groups.values()):
                raise ValueError("calibration prompt was not in the screening pool")
            old_seeds = {r["rollout_seed"] for r in screening["group_records"]}
            if any(r["phase"] != "calibration" or r["rollout_seed"] in old_seeds for g in groups.values() for r in g):
                raise ValueError("calibration requires new groups and disjoint screening/validation seeds")
            report = calibrate(model, optimizer, named, groups, contract, optimizer_spec, target, max_length=args.max_length)
            report["screening_sha256"] = digest(args.screening_report)
            report.update(groups_artifact_id=manifest["artifact_id"], loss_contract=asdict(contract),
                          optimizer_initialization="own-state continuation" if state else "common fresh restart",
                          optimizer_state_id=state["state_id"] if state else None)
        elif args.command == "marginal":
            report = marginal(model, optimizer, named, _read_jsonl(Path(args.groups) / "groups.jsonl"), args.group_id,
                              contract, optimizer_spec, target, epsilons=args.epsilon, max_length=args.max_length)
        elif args.command == "output-link":
            report = output_link(model, dictionary, bank, args.features, split=args.split, dose=args.dose, max_length=args.max_length)
        elif args.command == "lens":
            import torch
            lens_path = Path(args.lens)
            sidecar = _read_jsonl(lens_path.with_suffix(lens_path.suffix + ".manifest.jsonl"))[0]
            if sidecar.get("model_fingerprint") != model_id or sidecar.get("lens_sha256") != digest(lens_path):
                raise ValueError("lens lacks matching model/weight provenance; refit with the current fit-jlens bridge")
            # COSEC: tensor-only loading of the locally fitted lens; no arbitrary pickle.
            payload = torch.load(lens_path, map_location="cpu", weights_only=True)
            layer = int(dictionary.metadata["hook"].rsplit(".", 1)[-1])
            if layer not in payload["J"]:
                raise ValueError("lens has no Jacobian for the SAE hook")
            tokenizer = None
            if args.tokenizer:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
            report = lens_directions(model, dictionary, args.features, payload["J"][layer], tokenizer=tokenizer, top_k=args.top_k)
            report.update(lens_sha256=digest(lens_path), lens_anchor=sidecar)
        if args.command in ("sample", "run", "generate-eval"):
            from transformers import AutoTokenizer

            from xrl_analysis.mechanisms.rollout import (
                SamplingSpec,
                audit_evaluation_prompts,
                evaluate_generation,
                math_verifier,
                sample_group,
                validate_prompts,
            )
            prompts = _read_jsonl(Path(args.prompts))
            excluded = []
            if args.command == "generate-eval":
                for path in args.exclude_prompts:
                    excluded.extend(_read_jsonl(Path(path)))
                audit_evaluation_prompts(prompts, bank, args.split, excluded)
            else:
                validate_prompts(prompts, bank=bank)
            if args.seed < 0:
                raise ValueError("seed must be nonnegative")
            sampling = SamplingSpec(**config.get("sampling", {}))
            if sampling.max_length != args.max_length:
                raise ValueError("CLI max_length and sampling config disagree")
            tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
            grader = math_verifier()
            reference, reference_id = None, None
            if args.command != "generate-eval":
                reference_id = model_fingerprint(args.reference)
                reference = local_model(args.reference, args.device, "float32")
                reference.requires_grad_(False)
            if args.command == "sample":
                if args.groups_per_prompt < 1:
                    raise ValueError("groups_per_prompt must be positive")
                rows = []
                for prompt in prompts:
                    for occurrence in range(args.groups_per_prompt):
                        seed = int(canonical_fingerprint([args.seed, prompt["sample_id"], occurrence])[:15], 16)
                        group_id = canonical_fingerprint([model_id, args.phase, prompt["sample_id"], seed])
                        rows.extend(sample_group(model, reference, prompt, tokenizer, contract, sampling, seed=seed,
                                    group_id=group_id, actor_id=model_id, reference_id=reference_id, phase=args.phase, grader=grader))
                save_groups(args.output, rows, contract, {"actor_id": model_id, "reference_id": reference_id,
                            "sampling": asdict(sampling), "prompts_sha256": digest(args.prompts),
                            "tokenizer_vocabulary_hash": canonical_fingerprint(tokenizer.get_vocab()),
                            "bank_id": bank[0]["bank_id"], "phase": args.phase})
                return 0
            if args.command == "run":
                from xrl_analysis.mechanisms.runner import run_branch
                schedule = read_json(args.schedule) if args.schedule else [[args.prompt_id] for _ in range(args.steps)]
                run_branch(model, reference, optimizer, named, prompts, schedule, contract, optimizer_spec, sampling, target,
                           tokenizer, grader, args.output, actor_id=model_id, reference_id=reference_id, seed=args.seed,
                           condition=args.condition, doses=args.doses, task_weights=read_json(args.task_weights) if args.task_weights else None,
                           resume_metadata=state["metadata"] if state and args.optimizer_state else None,
                           stop_after=args.stop_after)
                return 0
            report = evaluate_generation(model, prompts, tokenizer, sampling, grader, seed=args.seed,
                                         samples_per_prompt=args.samples_per_prompt, dictionary=dictionary,
                                         features=args.features, feature_scale=args.feature_scale,
                                         bank=bank, split=args.split, excluded_prompts=excluded)
            tokenizer_files = sorted(path for path in Path(args.tokenizer).iterdir()
                                     if path.is_file() and (path.suffix in (".json", ".model", ".txt", ".tiktoken")))
            report.update(prompts_sha256=digest(args.prompts), config_sha256=digest(args.config),
                          tokenizer_vocabulary_hash=canonical_fingerprint(tokenizer.get_vocab()),
                          tokenizer_files_hash=canonical_fingerprint({path.name: digest(path) for path in tokenizer_files}),
                          tokenizer_id=prompts[0]["tokenizer_id"],
                          excluded_prompt_files=[{"path": str(Path(path).resolve()), "sha256": digest(path)}
                                                 for path in args.exclude_prompts])
        if report is None:
            raise ValueError("command produced no report")
        if model_id is not None:
            report["model_fingerprint"] = model_id
        if args.command != "freeze-target":
            report["runtime"] = runtime_metadata()
        write_json(args.output, report)
        return 0
    except (ValueError, KeyError, TypeError, OSError, ImportError) as error:
        p.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
