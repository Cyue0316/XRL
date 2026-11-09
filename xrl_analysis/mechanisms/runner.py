"""One-prompt / mixed-schedule restarts with fresh groups and real update counts."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from xrl_analysis.identity import canonical_fingerprint
from xrl_analysis.mechanisms.contracts import runtime_metadata, save_groups
from xrl_analysis.mechanisms.rollout import sample_group, validate_prompts
from xrl_analysis.mechanisms.updates import save_optimizer, update
from xrl_analysis.output_dynamics import _write_jsonl_new
from xrl_analysis.sae.data import write_json
from xrl_analysis.sae.model_io import model_fingerprint


def run_branch(model, reference, optimizer, named, prompts, schedule, contract, optimizer_spec, sampling, target,
               tokenizer, grader, output, *, actor_id, reference_id, seed, condition="total", doses=(0, 1, 4, 16, 64),
               task_weights=None, resume_metadata=None, sampler=None, stop_after=None):
    """Caller loads a common anchor separately for every independent branch.

    A schedule is a list of prompt-ID lists, one complete optimizer batch per
    step; repeated slots receive distinct occurrence IDs. No cached replay.
    """
    if condition not in ("total", "task-zero", "no-update"):
        raise ValueError("unknown branch condition")
    validate_prompts(prompts)
    by_id = {p["sample_id"]: p for p in prompts}
    if not schedule or any(not step or any(s not in by_id for s in step) for step in schedule):
        raise ValueError("schedule contains empty or unknown prompt slots")
    if not doses or any(type(d) is not int or d < 0 for d in doses):
        raise ValueError("dose must be a nonnegative integer update index")
    weights = task_weights or {}
    if set(weights) - by_id.keys():
        raise ValueError("task weight refers to unknown prompt")
    initial_actor_id = resume_metadata["initial_actor_id"] if resume_metadata else actor_id
    identity = {"initial_actor_id": initial_actor_id, "target_id": target.definition["target_id"], "contract_id": contract.identifier,
                "optimizer": asdict(optimizer_spec), "sampling": asdict(sampling), "reference_id": reference_id,
                "schedule_hash": canonical_fingerprint(schedule), "prompts_hash": canonical_fingerprint(prompts),
                "seed": seed, "condition": condition, "task_weights": weights, "parameter_names": list(named)}
    run_id = canonical_fingerprint(identity)
    start = 0
    if resume_metadata is not None:
        if resume_metadata["run_id"] != run_id:
            raise ValueError("resume schedule, target, reference or run settings changed")
        start = resume_metadata["attempted_steps"]
    end = len(schedule) if stop_after is None else stop_after
    if not start <= end <= len(schedule):
        raise ValueError("invalid stop_after or resume step")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    trace = []
    updates = resume_metadata["optimizer_steps"] if resume_metadata else 0
    generated_tokens = resume_metadata.get("generated_tokens", 0) if resume_metadata else 0
    optimization_tokens = resume_metadata.get("optimization_tokens", 0) if resume_metadata else 0

    def checkpoint(step):
        destination = output / f"step_{step}"
        destination.mkdir()
        model.save_pretrained(destination / "model", safe_serialization=True)
        fingerprint = model_fingerprint(destination / "model")
        metadata = {"run_id": run_id, "identity": identity, "attempted_steps": step, "optimizer_steps": updates,
                    "generated_tokens": generated_tokens, "optimization_tokens": optimization_tokens,
                    "model_fingerprint": fingerprint, "initial_actor_id": initial_actor_id,
                    "rng": "per-occurrence seed derived from run seed, step, slot; model eval, constant LR"}
        save_optimizer(destination / "optimizer", optimizer, named, optimizer_spec, metadata)
        write_json(destination / "measurement.json", {"target_id": target.definition["target_id"],
                   "target": target.value(model, sampling.max_length), **metadata})

    checkpoint(start)
    for index in range(start, end):
        step = index + 1
        rows, group_weights = [], {}
        if condition != "no-update":
            state_id = canonical_fingerprint([initial_actor_id, run_id, index])
            for slot, sample in enumerate(schedule[index]):
                group_seed = int(canonical_fingerprint([seed, index, slot])[:15], 16)
                group_id = f"{run_id[:16]}:step{step}:slot{slot}"
                kwargs = {"sampler": sampler} if sampler is not None else {}
                rows.extend(sample_group(model, reference, by_id[sample], tokenizer, contract, sampling,
                                         seed=group_seed, group_id=group_id, actor_id=state_id, reference_id=reference_id,
                                         phase="training", grader=grader, **kwargs))
                group_weights[group_id] = weights.get(sample, 1.)
            save_groups(output / "rollouts" / f"step_{step}", rows, contract, {"run_id": run_id, "step": step,
                        "generated_with_current_policy": True, "reference_id": reference_id})
            metrics = update(model, optimizer, named, rows, contract, optimizer_spec,
                             task_zero=condition == "task-zero", task_weights=group_weights, max_length=sampling.max_length)
            updates += 1
            generated_tokens += sum(len(r["response_mask"]) for r in rows)
            optimization_tokens += sum(sum(r["response_mask"]) for r in rows)
        else:
            metrics = {"optimizer_steps": 0, "no_update": True}
        value = target.value(model, sampling.max_length)
        trace.append({"attempted_step": step, "optimizer_steps": updates, "target": value, "update": metrics,
                      "groups": len(schedule[index]) if rows else 0,
                      "reward_mean": sum(r["reward"] for r in rows) / len(rows) if rows else None,
                      "generated_tokens_cumulative": generated_tokens, "optimization_tokens_cumulative": optimization_tokens})
        _write_jsonl_new(output / "trace" / f"step_{step}.jsonl", [trace[-1]])
        if step in doses or step == end:
            checkpoint(step)
        print(f"mechanisms step={step} optimizer_updates={updates} target={value['value']:.6g}", flush=True)
    manifest = {"run_id": run_id, "identity": identity, "attempted_steps": end, "optimizer_steps": updates,
                "generated_tokens": generated_tokens, "optimization_tokens": optimization_tokens,
                "trace": trace, "runtime": runtime_metadata(), "complete": True,
                "scope": "single-device HF controlled restart/own-state continuation"}
    write_json(output / "run.json", manifest)
    return manifest
