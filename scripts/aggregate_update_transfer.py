"""EXP-006 D2: aggregate S/K/I decomposition across arms and steps.

Reads <root>/<arm>/step<NN>/groups_step<NN>.parquet + summary_step<NN>.json
for the three d2probe arms and produces:

  cells.csv            one row per (arm, step, substep, group): scalar S/K/I
  arm_step_summary.csv per (arm, step): group-mean stats, zero-signal share,
                       gate metrics, drift/batch bookkeeping
  cross_arm_tau1.csv   trainer-step-1/substep-1 cross-arm comparison with
                       group-cluster bootstrap CIs (the cleanest contrast:
                       same anchor theta, fresh Adam, only the training
                       distribution differs)
  probe_breakdown.csv  per (arm, step, substep) x probe (difficulty x
                       correctness) means of realized I / target dlogp / KT
  decomposition.csv    per (arm, step): across-group log-log fit of I on
                       S and KT (which component drives I variation)
  gates.csv            per (arm, step): gate A/B/D/E outcomes
  report.md            tables ready to paste into the experiment doc

Usage:
  python3 scripts/aggregate_update_transfer.py \
      --root /home/admin/analysis/EXP-006/update_transfer --out <agg dir>
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

ARMS = ["easy_only", "frontier_only", "hard_only"]
LAYER_ORDER = ["easy", "frontier-easy", "frontier-hard", "hard"]
RNG_SEED = 20260922
N_BOOT = 10000


def load_arm(root: str, arm: str) -> tuple[pd.DataFrame, list[dict]]:
    frames, summaries = [], []
    arm_dir = os.path.join(root, arm)
    if not os.path.isdir(arm_dir):
        return pd.DataFrame(), []
    for name in sorted(os.listdir(arm_dir)):
        if not name.startswith("step"):
            continue
        step = int(name[4:])
        gpath = os.path.join(arm_dir, name, f"groups_step{step:02d}.parquet")
        spath = os.path.join(arm_dir, name, f"summary_step{step:02d}.json")
        if not (os.path.exists(gpath) and os.path.exists(spath)):
            continue
        df = pd.read_parquet(gpath)
        df["trainer_step"] = step
        frames.append(df)
        with open(spath) as f:
            summaries.append(json.load(f))
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), summaries


def scalarize_cells(df: pd.DataFrame) -> pd.DataFrame:
    out = df.drop(columns=[c for c in df.columns if c.endswith("_per_probe")]).copy()
    out["I_pos_norm_mean"] = df["I_pos_norm_per_probe"].map(np.mean)
    out["I_dlogp_mean"] = df["I_target_dlogp_per_probe"].map(np.mean)
    out["I_lin_pos_norm_mean"] = df["I_lin_pos_norm_per_probe"].map(np.mean)
    out["I_lin_dlogp_mean"] = df["I_lin_target_dlogp_per_probe"].map(np.mean)
    out["zero_signal"] = out["S_pg"] < 1e-12
    return out


def boot_ci(vals: np.ndarray, fn=np.mean, n_boot: int = N_BOOT, seed: int = RNG_SEED):
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, dtype=np.float64)
    if len(vals) == 0:
        return (np.nan, np.nan, np.nan)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    stats = fn(vals[idx], axis=1) if fn is np.mean else np.array([fn(vals[i]) for i in idx])
    return float(fn(vals)), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def ratio_ci(a: np.ndarray, b: np.ndarray, n_boot: int = N_BOOT, seed: int = RNG_SEED):
    """Bootstrap CI for mean(a)/mean(b) (independent group clusters)."""
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ia = rng.integers(0, len(a), size=(n_boot, len(a)))
    ib = rng.integers(0, len(b), size=(n_boot, len(b)))
    r = a[ia].mean(axis=1) / b[ib].mean(axis=1)
    point = a.mean() / max(b.mean(), 1e-300)
    return float(point), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/admin/analysis/EXP-006/update_transfer")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    all_cells, all_summaries = [], {}
    for arm in ARMS:
        df, summaries = load_arm(args.root, arm)
        if df.empty:
            print(f"WARNING: no data for {arm}")
            continue
        cells = scalarize_cells(df)
        all_cells.append(cells)
        all_summaries[arm] = summaries
    cells = pd.concat(all_cells, ignore_index=True)
    cells.to_csv(os.path.join(args.out, "cells.csv"), index=False)

    # ---------------- arm x step summary
    rows = []
    for (arm, step), g in cells.groupby(["arm", "trainer_step"]):
        row = {"arm": arm, "step": step, "n_cells": len(g), "n_groups": g.group_idx.nunique()}
        for col in ("S_tokmean", "S_realized", "S_pg", "S_kl", "KT_mean",
                    "I_pos_norm_mean", "I_dlogp_mean", "I_lin_pos_norm_mean", "I_lin_dlogp_mean",
                    "gateD_pearson_dlogp"):
            row[f"{col}_mean"] = g[col].mean()
            row[f"{col}_med"] = g[col].median()
        row["zero_signal_frac"] = g["zero_signal"].mean()
        rows.append(row)
    arm_step = pd.DataFrame(rows)
    # attach gate metrics from summaries
    gate_rows = []
    for arm, summaries in all_summaries.items():
        for s in summaries:
            grow = {"arm": arm, "step": s["step"]}
            for sm in s["substep_meta"]:
                sub = sm["substep"]
                for k in ("gateB_rel", "grad_norm", "clip_hits", "gateE_rel",
                          "I_drift_pos_norm_mean", "I_drift_target_dlogp_mean",
                          "I_batch_pos_norm_mean", "I_batch_target_dlogp_mean"):
                    if k in sm:
                        grow[f"sub{sub}_{k}"] = sm[k]
                if "gateA" in sm:
                    for k, v in sm["gateA"].items():
                        grow[f"gateA_{k}"] = v
            gate_rows.append(grow)
    gates = pd.DataFrame(gate_rows)
    arm_step = arm_step.merge(gates, on=["arm", "step"], how="left")
    arm_step.to_csv(os.path.join(args.out, "arm_step_summary.csv"), index=False)
    gates.to_csv(os.path.join(args.out, "gates.csv"), index=False)

    # ---------------- cross-arm comparison at tau=1 substep-1 (primary)
    rows = []
    t1 = cells[(cells.trainer_step == 1) & (cells.substep == 1)]
    for metric in ("S_tokmean", "S_pg", "KT_mean", "I_pos_norm_mean", "I_dlogp_mean"):
        for num, den in (("frontier_only", "easy_only"), ("hard_only", "easy_only"),
                         ("frontier_only", "hard_only"), ("easy_only", "frontier_only")):
            a = t1[t1.arm == num][metric].to_numpy()
            b = t1[t1.arm == den][metric].to_numpy()
            if len(a) == 0 or len(b) == 0:
                continue
            pt, lo, hi = ratio_ci(a, b)
            rows.append({"metric": metric, "ratio": f"{num}/{den}",
                         "point": pt, "ci_lo": lo, "ci_hi": hi,
                         "mean_num": a.mean(), "mean_den": b.mean()})
    for arm in ARMS:
        g = t1[t1.arm == arm]
        for metric in ("S_tokmean", "S_pg", "KT_mean", "I_pos_norm_mean", "I_dlogp_mean"):
            pt, lo, hi = boot_ci(g[metric].to_numpy())
            rows.append({"metric": metric, "ratio": f"{arm} mean", "point": pt,
                         "ci_lo": lo, "ci_hi": hi, "mean_num": pt, "mean_den": np.nan})
    cross = pd.DataFrame(rows)
    cross.to_csv(os.path.join(args.out, "cross_arm_tau1.csv"), index=False)

    # ---------------- probe-side breakdown (realized I, target dlogp, KT)
    raw = {}
    for arm in ARMS:
        df, summaries = load_arm(args.root, arm)
        if not df.empty:
            raw[arm] = (df, summaries)
    probe_rows = []
    for arm, (df, summaries) in raw.items():
        meta_by_step = {s["step"]: s for s in summaries}
        for _, r in df.iterrows():
            s = meta_by_step[r["trainer_step"]]
            pmeta = s["probe_meta"]
            tmeta = s.get("tangent_subset", {}).get("response_ids",
                                                    [m["response_id"] for m in pmeta])
            tsub = [i for i, m in enumerate(pmeta) if m["response_id"] in set(tmeta)]
            tpos = {rid: i for i, rid in enumerate(tmeta)}
            for i, m in enumerate(pmeta):
                probe_rows.append({
                    "arm": arm, "step": r["trainer_step"], "substep": r["substep"],
                    "group_idx": r["group_idx"],
                    "probe_difficulty": m["difficulty"], "probe_correct": m["correct"],
                    "I_pos_norm": r["I_pos_norm_per_probe"][i],
                    "I_dlogp": r["I_target_dlogp_per_probe"][i],
                    "I_lin_pos_norm": r["I_lin_pos_norm_per_probe"][i],
                    "KT": (r["KT_per_probe"][tpos[m["response_id"]]]
                           if m["response_id"] in tpos and len(r["KT_per_probe"]) else np.nan),
                })
    probe_long = pd.DataFrame(probe_rows)
    pb = (probe_long.groupby(["arm", "step", "substep", "probe_difficulty", "probe_correct"])
          [["I_pos_norm", "I_dlogp", "I_lin_pos_norm", "KT"]].mean().reset_index())
    pb.to_csv(os.path.join(args.out, "probe_breakdown.csv"), index=False)
    probe_long.groupby(["arm", "step", "probe_difficulty"])[["I_pos_norm", "KT"]].mean().to_csv(
        os.path.join(args.out, "probe_breakdown_by_layer.csv"))

    # ---------------- decomposition: which component drives I variation
    dec_rows = []
    for (arm, step), g in cells.groupby(["arm", "trainer_step"]):
        ok = (g["S_realized"] > 0) & (g["KT_mean"] > 0) & (g["I_pos_norm_mean"] > 0)
        gg = g[ok]
        if len(gg) < 8:
            continue
        ls = np.log(gg["S_realized"])
        lk = np.log(gg["KT_mean"])
        li = np.log(gg["I_pos_norm_mean"])
        dec_rows.append({
            "arm": arm, "step": step, "n": len(gg),
            "corr_logI_logS": np.corrcoef(li, ls)[0, 1],
            "corr_logI_logKT": np.corrcoef(li, lk)[0, 1],
            "corr_logS_logKT": np.corrcoef(ls, lk)[0, 1],
            "corr_S_KT_levels": np.corrcoef(gg["S_realized"], gg["KT_mean"])[0, 1],
            "I_over_SxKT_mean": (gg["I_pos_norm_mean"] / (gg["S_realized"] * gg["KT_mean"])).mean(),
        })
    pd.DataFrame(dec_rows).to_csv(os.path.join(args.out, "decomposition.csv"), index=False)

    # ---------------- report.md
    lines = ["# EXP-006 D2 S/K/I aggregation", ""]
    lines.append("## tau=1 substep-1 cross-arm (group-mean, bootstrap 95% CI)")
    lines.append("")
    lines.append(cross.to_markdown(index=False, floatfmt="%.3e"))
    lines.append("")
    lines.append("## arm x step headline metrics")
    lines.append("")
    cols = ["arm", "step", "n_cells", "S_tokmean_mean", "S_pg_mean", "zero_signal_frac",
            "KT_mean_mean", "I_pos_norm_mean_mean", "I_dlogp_mean_mean", "gateD_pearson_dlogp_mean"]
    lines.append(arm_step[cols].to_markdown(index=False, floatfmt="%.3e"))
    lines.append("")
    lines.append("## gates")
    lines.append("")
    lines.append(gates.to_markdown(index=False, floatfmt="%.3e"))
    lines.append("")
    lines.append("## decomposition (across-group correlations)")
    lines.append("")
    lines.append(pd.DataFrame(dec_rows).to_markdown(index=False, floatfmt="%.3f"))
    with open(os.path.join(args.out, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"aggregate written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
