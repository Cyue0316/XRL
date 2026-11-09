"""EXP-006 D2 signed transfer: source-group decomposition of one GRPO step.

Decomposes the actual parameter update of one global step (2 AdamW substeps)
into additive source-difficulty-group contributions and projects each onto
fixed-probe functional targets:

    transfer_g->target = <grad F_target(anchor), u_g>
    u_g = -lr * (1-beta1) * G_g / D        (per substep)
    D   = bc1 * (sqrt(v_hat) + eps)        from the FULL update (v_hat bias-corrected)

Design constraints (runbook §17-19 + normalization discussion):

1. Frozen denominators: the trainer's token-mean loss normalizes each
   micro-batch by its own valid-token count, accumulates with a fixed
   1/grad_accumulation factor, and FSDP averages gradients across ranks, so
   w(row) = 1 / (world_size * grad_accum * tokens_micro(row)) with the
   ORIGINAL dispatch layout (DataProto.chunk order, TensorDict.split order).
   Groups are isolated by zeroing other rows' loss terms, never by deleting
   rows: micro denominators and row order are untouched and
   sum_g G_g == G_full holds exactly (asserted in assemble).

2. KL terms belong to their row: PG and KL are masked together per group.
   Weight decay (-lr*wd*theta_anchor) is reported as its own row.

3. AdamW non-additivity: the preconditioner is fixed to the actual full
   update's; per-group terms vary only the fresh-gradient part. The momentum
   carryover (-lr*beta1*m_prev/D) is a separate row, so rows sum exactly to
   the predicted update. This is the additive-attribution convention; the
   per-group-replay counterfactual is a different question (see docs).

End-to-end validation (non-circular): rebuild Delta_theta_pred on CPU from
the dumped optimizer state and reconstructed group gradients, compare against
the actual fp32 displacement (weight-space), and compare <grad F, Delta_theta_pred>
against the measured bank delta (function-space).

CLI: row-weights | group-grads | probe-dots | assemble
"""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

import numpy as np
import torch

SCHEMA_VERSION = 1

# exp006_d2probe loss contract (re-read from snapshot meta in assemble; these
# are only fallbacks for standalone unit tests).
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
WORLD_SIZE = 8
MINI_ROWS_PER_RANK = 32
MICRO_ROWS_PER_RANK = 4
GRAD_ACCUM = MINI_ROWS_PER_RANK // MICRO_ROWS_PER_RANK  # 8


# ---------------------------------------------------------------------------
# Row layout and weights (pure CPU, unit-tested)


def compute_row_weights(snapshot_path: str, world_size: int = WORLD_SIZE) -> list[dict]:
    """Rebuild the original micro-batch layout and per-row gradient weights.

    Dispatch is DataProto.chunk(world_size) (in-order); each rank shard splits
    into mini-batches of MINI_ROWS_PER_RANK and micro-batches of
    MICRO_ROWS_PER_RANK; token-mean normalizes per micro-batch; FSDP averages
    gradients across ranks. Therefore w = 1/(world*accum*tokens_micro).
    """
    payload = torch.load(snapshot_path, map_location="cpu", weights_only=False)
    tensors = payload["tensors"]
    resp_tokens = tensors["response_mask"].sum(dim=-1).cpu().numpy().astype(np.int64)
    n = len(resp_tokens)
    if n % world_size:
        raise ValueError(f"row count {n} not divisible by world size {world_size}")
    per_rank = n // world_size

    rows = []
    for idx in range(n):
        rows.append(
            dict(
                row_index=idx,
                rank=idx // per_rank,
                substep=(idx % per_rank) // MINI_ROWS_PER_RANK,
                micro=((idx % per_rank) % MINI_ROWS_PER_RANK) // MICRO_ROWS_PER_RANK,
                resp_tokens=int(resp_tokens[idx]),
            )
        )
    micro_tokens: dict[tuple[int, int, int], int] = {}
    for r in rows:
        key = (r["rank"], r["substep"], r["micro"])
        micro_tokens[key] = micro_tokens.get(key, 0) + r["resp_tokens"]
    for r in rows:
        r["weight"] = 1.0 / (world_size * GRAD_ACCUM * micro_tokens[(r["rank"], r["substep"], r["micro"])])
    return rows


# ---------------------------------------------------------------------------
# Per-token loss (replicates compute_policy_loss + kl_penalty formulas)


def per_token_loss(log_prob, old_log_prob, ref_log_prob, advantages, response_mask,
                   clip=0.2, clip_low=0.2, clip_high=0.2, clip_c=3.0, kl_coef=1e-3):
    """Per-token PG+KL loss matrix, exactly the verl core_algos formulas."""
    negative_approx_kl = torch.clamp(log_prob - old_log_prob, min=-20.0, max=20.0)
    ratio = torch.exp(negative_approx_kl)
    pg1 = -advantages * ratio
    pg2 = -advantages * torch.clamp(ratio, 1 - clip_low, 1 + clip_high)
    clip1 = torch.maximum(pg1, pg2)
    pg3 = -advantages * clip_c
    clip2 = torch.minimum(pg3, clip1)
    pg = torch.where(advantages < 0, clip2, clip1)

    kl_diff = torch.clamp(ref_log_prob - log_prob, min=-20.0, max=20.0)
    kld = torch.exp(kl_diff) - kl_diff - 1
    kld = torch.clamp(kld, min=-10.0, max=10.0)

    return (pg + kl_coef * kld) * response_mask


def _forward_response_logp(model, input_ids, attention_mask, position_ids, use_autocast=True, temperature=1.0):
    """Forward returning per-token log-softmax in fp32.

    use_autocast=True mimics the training mixed-precision compute (bf16 matmuls
    on fp32 masters); use_autocast=False is the clean fp32 reference — use it
    for probe gradients, which are OUR measurement instrument, while training
    gradients must go through the faithful bf16 path (scripts/replay_update_step.py
    --group-grads).
    """
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_autocast else contextlib.nullcontext()
    with ctx:
        logits = model(
            input_ids=input_ids, attention_mask=attention_mask,
            position_ids=position_ids, use_cache=False,
        ).logits
    # verl divides logits by the rollout temperature before log_softmax; old_log_probs
    # in the snapshot were computed that way, so the PPO ratio needs the same scaling.
    return torch.log_softmax(logits.float() / temperature, dim=-1)


def compute_group_gradient(model, snapshot, rows, *, substep: int, group: str | None,
                           device: str = "cuda", batch_rows: int = 4,
                           progress: bool = True) -> dict[str, torch.Tensor]:
    """Gradient of the weighted loss for one (substep, group) at the anchor.

    group=None means all rows of the substep (the full-update gradient). Rows
    keep their ORIGINAL weights and micro denominators; only the selected
    rows are forwarded (losses are row-separable, so this is exact).
    """
    tensors = snapshot["tensors"]
    temperature = float(snapshot.get("meta_info", {}).get("temperature", 1.0))
    sel = [r for r in rows if r["substep"] == substep and (group is None or r["group"] == group)]
    if not sel:
        raise ValueError(f"no rows for substep={substep} group={group}")

    model.eval()
    model.zero_grad(set_to_none=True)
    for bi, start in enumerate(range(0, len(sel), batch_rows)):
        chunk = sel[start : start + batch_rows]
        idx = torch.tensor([r["row_index"] for r in chunk], dtype=torch.long)
        input_ids = tensors["input_ids"][idx].to(device)
        attention_mask = tensors["attention_mask"][idx].to(device)
        position_ids = tensors["position_ids"][idx].to(device)
        response_mask = tensors["response_mask"][idx].to(device).float()
        old_logp = tensors["old_log_probs"][idx].to(device).float()
        ref_logp = tensors["ref_log_prob"][idx].to(device).float()
        advantages = tensors["advantages"][idx].to(device).float()
        weights = torch.tensor([r["weight"] for r in chunk], dtype=torch.float64, device=device)

        logps = _forward_response_logp(model, input_ids, attention_mask, position_ids, temperature=temperature)
        resp_len = response_mask.shape[1]
        prompt_len = input_ids.shape[1] - resp_len
        resp_ids = input_ids[:, prompt_len:]
        resp_logp = torch.gather(logps[:, prompt_len - 1 : -1, :], 2, resp_ids.unsqueeze(-1)).squeeze(-1)

        loss_mat = per_token_loss(resp_logp, old_logp, ref_logp, advantages, response_mask)
        loss = (weights * loss_mat.sum(dim=-1)).sum(dtype=torch.float64)
        loss.backward()
        if progress and (bi + 1) % 16 == 0:
            print(f"    substep={substep} group={group or 'all'}: {bi + 1}/{len(range(0, len(sel), batch_rows))} batches", flush=True)

    grads = {}
    for name, p in model.named_parameters():
        g = p.grad
        grads[name] = (g.detach().float().cpu() if g is not None else torch.zeros(p.shape, dtype=torch.float32))
    model.zero_grad(set_to_none=True)
    return grads


# ---------------------------------------------------------------------------
# Probe target dots: <grad F_response, u> per response and u vector


def compute_response_dots(model, bank_records, u_vectors: dict[str, dict[str, torch.Tensor]],
                          device: str = "cuda", use_autocast: bool = False) -> list[dict]:
    """Dot products between per-response probe gradients and update vectors.

    Default use_autocast=False: clean fp32 probe gradients (our instrument).
    """
    model.eval()
    u_dev = {k: {n: t.to(device) for n, t in vec.items()} for k, vec in u_vectors.items()}
    out = []
    for i, rec in enumerate(bank_records):
        model.zero_grad(set_to_none=True)
        input_ids = torch.tensor([rec["input_ids"]], dtype=torch.long, device=device)
        attention_mask = torch.tensor([rec["attention_mask"]], dtype=torch.long, device=device)
        position_ids = torch.arange(input_ids.shape[1], device=device).unsqueeze(0)
        logps = _forward_response_logp(model, input_ids, attention_mask, position_ids, use_autocast=use_autocast)
        targets = torch.tensor(rec["response_content_target_indices"], dtype=torch.long, device=device)
        sel = torch.gather(logps[0, targets - 1, :], 1, input_ids[0, targets].unsqueeze(-1)).squeeze(-1)
        f_value = sel.mean()
        f_value.backward()
        dots = {}
        for uname, uvec in u_dev.items():
            total = torch.zeros((), dtype=torch.float64, device=device)
            for name, p in model.named_parameters():
                if p.grad is not None:
                    total = total + torch.sum(p.grad.detach().double() * uvec[name].double())
            dots[uname] = float(total.cpu())
        out.append(
            dict(
                response_id=rec["response_id"],
                sample_id=rec["sample_id"],
                difficulty_initial=rec.get("difficulty_initial"),
                source_score=float(rec.get("source_score", 0.0)),
                f_value=float(f_value.detach().cpu()),
                dots=dots,
            )
        )
        if (i + 1) % 16 == 0:
            print(f"  probe dots: {i + 1}/{len(bank_records)}", flush=True)
    return out


# ---------------------------------------------------------------------------
# AdamW reconstruction and additive decomposition (CPU, float64)


def adamw_substep(theta, m, v, step, g, *, lr, beta1=BETA1, beta2=BETA2, eps=EPS, weight_decay=0.01):
    """One torch.AdamW substep in float64; returns (update, m_new, v_new)."""
    m_new = {k: beta1 * m[k].double() + (1 - beta1) * g[k].double() for k in g}
    v_new = {k: beta2 * v[k].double() + (1 - beta2) * g[k].double() ** 2 for k in g}
    bc1 = 1 - beta1**step
    bc2 = 1 - beta2**step
    update = {}
    for k in g:
        m_hat = m_new[k] / bc1
        v_hat = v_new[k] / bc2
        update[k] = -lr * m_hat / (v_hat.sqrt() + eps) - lr * weight_decay * theta[k].double()
    return update, m_new, v_new


def decompose_substep(m_prev, v_prev, step, g_full, g_groups, *, lr, beta1=BETA1, beta2=BETA2,
                      eps=EPS, weight_decay=0.01, theta_anchor=None):
    """Additive decomposition of one substep's update into per-group terms.

    Returns (terms, m_full, v_full): terms maps group names plus
    'momentum_carryover'/'weight_decay' to update vectors; they sum to the
    full update up to float64 rounding because the preconditioner is fixed to
    the full update's v_hat.
    """
    m_full = {k: beta1 * m_prev[k].double() + (1 - beta1) * g_full[k].double() for k in g_full}
    v_full = {k: beta2 * v_prev[k].double() + (1 - beta2) * g_full[k].double() ** 2 for k in g_full}
    bc1 = 1 - beta1**step
    bc2 = 1 - beta2**step
    inv_d = {}
    for k in g_full:
        v_hat = v_full[k] / bc2
        inv_d[k] = 1.0 / (bc1 * (v_hat.sqrt() + eps))

    terms = {}
    for gname, g in g_groups.items():
        terms[gname] = {k: (-lr * (1 - beta1)) * g[k].double() * inv_d[k] for k in g}
    terms["momentum_carryover"] = {k: (-lr * beta1) * m_prev[k].double() * inv_d[k] for k in g_full}
    if theta_anchor is not None and weight_decay:
        terms["weight_decay"] = {k: (-lr * weight_decay) * theta_anchor[k].double() for k in g_full}
    return terms, m_full, v_full


# ---------------------------------------------------------------------------
# CLI


def _load_model(model_dir: str, device: str):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.float32, local_files_only=True, trust_remote_code=False
    )
    return model.to(device)


def _load_snapshot_rows(snapshot_path: str):
    payload = torch.load(snapshot_path, map_location="cpu", weights_only=False)
    rows = compute_row_weights(snapshot_path)
    groups = payload["non_tensor"]["difficulty_layer"]
    if len(groups) != len(rows):
        raise ValueError(f"difficulty_layer has {len(groups)} entries for {len(rows)} snapshot rows")
    for r, g in zip(rows, groups):
        r["group"] = str(g)
    return payload, rows


def _cmd_row_weights(args):
    _, rows = _load_snapshot_rows(args.snapshot)
    import pandas as pd

    df = pd.DataFrame(rows)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output)
    print(df.groupby(["substep", "group"]).agg(n=("row_index", "count"), total_w=("weight", "sum")).to_string())
    print(f"wrote {args.output}")


def _cmd_group_grads(args):
    snapshot, rows = _load_snapshot_rows(args.snapshot)
    model = _load_model(args.model, args.device)
    groups = sorted({r["group"] for r in rows})
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for substep in (0, 1):
        for group in [None] + groups:
            tag = group or "all"
            print(f"substep={substep} group={tag}", flush=True)
            grads = compute_group_gradient(
                model, snapshot, rows, substep=substep, group=group, device=args.device
            )
            path = out_dir / f"grads_ss{substep}_{tag}.pt"
            torch.save(grads, path)
            print(f"  saved {path}", flush=True)
    print("group-grads done")


def _cmd_probe_dots(args):
    model = _load_model(args.model, args.device)
    records = [json.loads(l) for l in open(args.bank)]
    u_vectors = {}
    for f in sorted(Path(args.u_dir).glob("uvec_*.pt")):
        u_vectors[f.stem.removeprefix("uvec_")] = torch.load(f, map_location="cpu", weights_only=False)
    if not u_vectors:
        raise ValueError(f"no uvec_*.pt in {args.u_dir}")
    print(f"u vectors: {sorted(u_vectors)}")
    out = compute_response_dots(model, records, u_vectors, device=args.device)
    import pandas as pd

    df = pd.DataFrame(out)
    dots = pd.json_normalize(df["dots"])
    df = pd.concat([df.drop(columns=["dots"]), dots.add_prefix("dot_")], axis=1)
    df.to_parquet(args.output)
    print(f"wrote {args.output}")


def build_u_vectors(optim_state: dict, grads: dict[tuple[int, str], dict], theta_anchor: dict,
                    *, lr: float, beta1=BETA1, beta2=BETA2, eps=EPS, weight_decay=0.01):
    """Build per-term update vectors u for both substeps + full-update check.

    Args:
        optim_state: from --dump-optim (exp_avg, exp_avg_sq, step per name).
        grads: {(substep, tag): {param: grad}}; tag 'all' is the full gradient.
        theta_anchor: fp32 anchor weights {param: tensor}.

    Returns:
        u_vectors: {f"ss{substep}/{term}": {param: fp64 tensor}}
        state: (m, v, step) after both substeps, for chaining intervals.
        checks: closure diagnostics.
    """
    m = {k: v.double() for k, v in optim_state["exp_avg"].items()}
    v = {k: v.double() for k, v in optim_state["exp_avg_sq"].items()}
    step0 = float(next(iter(optim_state["step"].values())))
    theta = {k: v.double() for k, v in theta_anchor.items()}

    u_vectors: dict[str, dict[str, torch.Tensor]] = {}
    checks = {}
    for substep in (0, 1):
        g_full = {k: t.double() for k, t in grads[(substep, "all")].items()}
        g_groups = {
            tag: {k: t.double() for k, t in grads[(substep, tag)].items()}
            for (ss, tag) in grads
            if ss == substep and tag != "all"
        }
        # group-sum closure: sum_g G_g == G_full (computed in float64)
        keys = list(g_full)
        max_dev = 0.0
        for k in keys:
            s = sum(g[k] for g in g_groups.values())
            max_dev = max(max_dev, float((s - g_full[k]).abs().max()))
        denom = max(1e-30, max(float(g_full[k].abs().max()) for k in keys))
        checks[f"ss{substep}/group_sum_max_abs_dev"] = max_dev
        checks[f"ss{substep}/group_sum_rel"] = max_dev / denom

        terms, m, v = decompose_substep(
            m, v, step0 + 1 + substep, g_full, g_groups,
            lr=lr, beta1=beta1, beta2=beta2, eps=eps,
            weight_decay=weight_decay, theta_anchor=theta,
        )
        for term, vec in terms.items():
            u_vectors[f"ss{substep}/{term}"] = vec
        # full update of this substep for the additivity check
        u_full = {}
        for k in keys:
            u_full[k] = sum(vec[k] for vec in terms.values())
        u_vectors[f"ss{substep}/full"] = u_full
        theta = {k: theta[k] + u_full[k] for k in keys}

    return u_vectors, (m, v, step0 + 2), checks


def _cmd_build_uvecs(args):
    optim_state = torch.load(args.optim, map_location="cpu", weights_only=False)
    theta_anchor = torch.load(args.anchor_weights, map_location="cpu", weights_only=False)
    grads = {}
    for f in sorted(Path(args.grads_dir).glob("grads_ss*_*.pt")):
        stem = f.stem  # grads_ss0_frontier-easy
        rest = stem.removeprefix("grads_ss")
        ss, tag = rest.split("_", 1)
        grads[(int(ss), tag)] = torch.load(f, map_location="cpu", weights_only=False)
    needed = {(0, "all"), (1, "all")}
    if not needed.issubset(grads):
        raise ValueError(f"missing full gradients: have {sorted(grads)}")

    meta = json.loads(Path(args.snapshot_meta).read_text())
    contract = meta["loss_contract"]
    opt = contract["optimizer"]
    lr = float(args.lr if args.lr is not None else torch.load(args.optim, map_location="cpu", weights_only=False)["lr_last"])
    if abs(float(opt["lr"]) - lr) / lr > 0.5:
        raise ValueError(f"scheduler lr {lr} inconsistent with contract lr {opt['lr']} (check schedule)")

    u_vectors, state, checks = build_u_vectors(
        optim_state, grads, theta_anchor,
        lr=lr, beta1=BETA1, beta2=BETA2, eps=EPS,
        weight_decay=float(opt["weight_decay"]),
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, vec in u_vectors.items():
        safe = name.replace("/", "_")
        torch.save({k: v.float() for k, v in vec.items()}, out_dir / f"uvec_{safe}.pt")

    # weight-space reconstruction check vs actual displacement
    result = {"checks": checks, "lr": lr, "u_vectors": sorted(u_vectors)}
    if args.actual_weights:
        actual = torch.load(args.actual_weights, map_location="cpu", weights_only=False)

        def _alias(key, mapping):
            # tied lm_head.weight shares model.embed_tokens.weight (one grad)
            if key in mapping:
                return key
            if key == "lm_head.weight" and "model.embed_tokens.weight" in mapping:
                return "model.embed_tokens.weight"
            return None

        pred, d_act = {}, {}
        for k in actual:
            ka = _alias(k, u_vectors["ss0/full"])
            if ka is None:
                raise ValueError(f"unmapped state-dict key: {k}")
            pred[k] = sum(u_vectors[f"ss{s}/full"][ka].double() for s in (0, 1))
            d_act[k] = actual[k].double() - theta_anchor[k].double()
        dot = sum(float((pred[k] * d_act[k]).sum()) for k in actual)
        n1 = sum(float((d_act[k] ** 2).sum()) for k in actual) ** 0.5
        n2 = sum(float((pred[k] ** 2).sum()) for k in actual) ** 0.5
        resid = sum(float(((pred[k] - d_act[k]) ** 2).sum()) for k in actual) ** 0.5
        result["reconstruction"] = {
            "pearson_pred_vs_actual": dot / (n1 * n2),
            "relative_residual": resid / n1,
            "actual_rms": n1,
            "pred_rms": n2,
        }
    with open(out_dir / "build_uvecs.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("row-weights")
    p.add_argument("--snapshot", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(fn=_cmd_row_weights)

    p = sub.add_parser("group-grads")
    p.add_argument("--snapshot", required=True)
    p.add_argument("--model", required=True, help="anchor model HF dir (fp32)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--output-dir", required=True)
    p.set_defaults(fn=_cmd_group_grads)

    p = sub.add_parser("probe-dots")
    p.add_argument("--bank", required=True)
    p.add_argument("--model", required=True, help="anchor model HF dir (fp32)")
    p.add_argument("--u-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", required=True)
    p.set_defaults(fn=_cmd_probe_dots)

    p = sub.add_parser("build-uvecs")
    p.add_argument("--optim", required=True, help="optim_state_full.pt from --dump-optim")
    p.add_argument("--grads-dir", required=True)
    p.add_argument("--anchor-weights", required=True, help="fp32 anchor_full_model.pt")
    p.add_argument("--actual-weights", default=None, help="fp32 actual next-step weights (closure check)")
    p.add_argument("--snapshot-meta", required=True, help="step meta.json (loss contract)")
    p.add_argument("--lr", type=float, default=None, help="override lr; default = scheduler lr_last in the optim dump")
    p.add_argument("--output-dir", required=True)
    p.set_defaults(fn=_cmd_build_uvecs)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
