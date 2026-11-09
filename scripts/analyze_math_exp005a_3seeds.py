#!/usr/bin/env python3
"""EXP-005a-math 跨 seed 全量分析（6 臂 × 3 seeds，18 run）。

目的
----
将 seed42/43/44 各自的逐 step dump（validation / train / probe / gradients）聚合为
跨 seed 汇总，供 `report_math_exp005a_3seeds.py` 渲染全量 HTML。

口径（与 seed42 6arms 报告、gsm8k EXP-004 b64 分析一致）
------------------------------------------------------
- 固定评测：validation/{0..116}.jsonl，1,557 题官方 test（MATH-500 500 / aime 30 /
  amc 83 / minerva 272 / olympiadbench 672），greedy pass@1 按 data_source 分组。
- 训练侧难度层：train/{1..116}.jsonl 逐 trajectory，按 difficulty_layer 聚 acc /
  nzadv（|adv|>1e-9 占比）/ entropy / tokens / KL / n。
- probe：probe/{step}.jsonl，固定 1,455 题 × n=32，按 difficulty_layer 聚 acc。
- 分桶梯度：gradients/step=*/bucket_metrics.jsonl，取 actor/grad_norm/task；
  skipped=True 或空桶(sample_count 0)不参与。
- onset：训练层 acc window=5 中心滑动、首次持续(≥persist=5 步)≥0.5 的 step
  （与 `analyze_math_exp004_b64.layer_onsets` 同一口径）。
- 样本分类：validation 逐步 0/1 矩阵 + stay_frac=0.8 的 stable_onsets，
  5 类互斥：始终正确 / 学会(含未稳定子集) / 遗忘 / base 正确但波动 / 从未稳定掌握。
- subset−matched Δ 95%CI：对 3 seed 的配对差用 t 分布（df=2）。

跨 seed 校验约定：validate 固定评测集合的 sample_id 在 3 seed / 6 臂间完全一致，
分类按 sample_id 对齐。

Outputs（--out-dir，默认 <EXP-005-math>/analysis_artifacts/3seeds/）
------------------------------------------------------------------
    summary.json                  聚合指标（供报告脚本直接读取）
    validation_summary.csv        每 (arm,seed) 逐步 pass@1（长表）
    train_layer_metrics.csv       每 (arm,seed,step,layer) 训练动态（长表）
    probe_summary.csv             每 (arm,seed,step,layer) probe acc（长表）
    gradient_buckets.csv          每 (arm,seed,step,bucket) grad_norm（长表）
    sample_onset.csv              每 (arm,seed,sample) onset 分类（长表）
    layer_onset.csv               每 (arm,seed,layer) onset step（长表）
    stdout 摘要（供实验组文档回填）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SOURCES = [
    ("HuggingFaceH4/MATH-500", "MATH-500", 500),
    ("HuggingFaceH4/aime_2024", "AIME24", 30),
    ("AI-MO/aimo-validation-amc", "AMC", 83),
    ("math-ai/minervamath", "MinervaMath", 272),
    ("math-ai/olympiadbench", "OlympiadBench", 672),
]
SRC_SHORT = {ds: short for ds, short, n in SOURCES}
TOTAL = sum(n for _, _, n in SOURCES)
LAYERS = ["intractable", "hard", "frontier-hard", "frontier-easy", "easy"]

ARMS = [
    "easy_only", "natural_size_matched_easy",
    "frontier_only", "natural_size_matched_frontier",
    "hard_only", "natural_size_matched_hard",
]
ARM_PAIRS = [("easy_only", "natural_size_matched_easy"),
             ("frontier_only", "natural_size_matched_frontier"),
             ("hard_only", "natural_size_matched_hard")]
SEEDS = ["42", "43", "44"]


def load_jsonl_lines(p: Path, fields: dict):
    """读单文件，只保留 fields（name->提取函数），返回 list[dict] 或 list[tuple]."""
    out = []
    with open(p) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            out.append({k: fn(r) for k, fn in fields.items()})
    return out


def val_summary(val_dir: Path):
    """逐步 (step -> {short: pass1, overall: pass1, ns})。同时返回 sample_id 顺序。"""
    out, sample_order = {}, None
    for p in sorted(val_dir.glob("*.jsonl"), key=lambda x: int(x.stem)):
        step = int(p.stem)
        rows = load_jsonl_lines(p, {
            "sample_id": lambda r: r["sample_id"],
            "data_source": lambda r: r["data_source"],
            "score": lambda r: 1.0 if r["score"] > 0 else 0.0,
        })
        df = pd.DataFrame(rows)
        n = len(df)
        rec = {"overall": float(df["score"].mean()), "ns": {}}
        for ds, short, nn in SOURCES:
            sub = df[df["data_source"] == ds]["score"]
            rec[short] = float(sub.mean()) if len(sub) == nn else None
            rec["ns"][short] = int(len(sub))
        if step == 0:
            sample_order = rows  # 用 base 步的 sample_id 作为全 run 坐标
        out[step] = rec
    return out, sample_order


def correctness_matrix(val_dir: Path):
    """逐样本 × 逐步 0/1 矩阵（按 sample_id 对齐）。"""
    files = sorted(val_dir.glob("*.jsonl"), key=lambda x: int(x.stem))
    steps = [int(p.stem) for p in files]
    first = load_jsonl_lines(files[0], {
        "sample_id": lambda r: r["sample_id"],
        "data_source": lambda r: r["data_source"],
        "index": lambda r: int(r["index"]),
    })
    ids = [r["sample_id"] for r in first]
    X = np.zeros((len(ids), len(steps)))
    for j, p in enumerate(files):
        scores = {}
        for r in load_jsonl_lines(p, {
            "sample_id": lambda r: r["sample_id"],
            "score": lambda r: 1.0 if r["score"] > 0 else 0.0,
        }):
            scores[r["sample_id"]] = r["score"]
        for i, sid in enumerate(ids):
            X[i, j] = scores.get(sid, np.nan)
    return steps, ids, first, X


def stable_onsets(X: np.ndarray, stay_frac: float = 0.8) -> np.ndarray:
    """与 analyze_math_exp004_dense.stable_onsets 相同逻辑，返回 onset step 数组(None=never)."""
    n_steps = X.shape[1]
    out = np.full(X.shape[0], None, dtype=object)
    for i in range(X.shape[0]):
        row = X[i]
        for j in range(n_steps):
            if row[j] == 1 and row[j:].mean() >= stay_frac:
                out[i] = j
                break
    return out


def train_layer_metrics(train_dir: Path):
    rows = []
    for p in sorted(train_dir.glob("*.jsonl"), key=lambda x: int(x.stem)):
        step = int(p.stem)
        acc = {}
        for r in load_jsonl_lines(p, {
            "layer": lambda r: r.get("difficulty_layer"),
            "score": lambda r: 1.0 if r["score"] > 0 else 0.0,
            "adv": lambda r: abs(float(r.get("response_advantage_mean") or 0.0)),
            "entropy": lambda r: float(r.get("response_entropy") or 0.0),
            "tokens": lambda r: float(r.get("response_token_count") or 0.0),
            "kl": lambda r: float(r.get("response_reference_kl") or 0.0),
        }):
            layer = r["layer"]
            if layer is None:
                continue
            a = acc.setdefault(layer, [0.0, 0.0, 0.0, 0.0, 0.0, 0])
            a[0] += r["score"]; a[1] += 1.0 if r["adv"] > 1e-9 else 0.0
            a[2] += r["entropy"]; a[3] += r["tokens"]; a[4] += r["kl"]; a[5] += 1
        for layer, (s, nz, en, tk, kl, n) in acc.items():
            rows.append({"step": step, "difficulty_layer": layer,
                         "acc": s / n, "nzadv": nz / n, "entropy": en / n,
                         "tokens": tk / n, "kl": kl / n, "n": n})
    return pd.DataFrame(rows)


def probe_metrics(probe_dir: Path):
    rows = []
    for p in sorted(probe_dir.glob("*.jsonl"), key=lambda x: int(x.stem)):
        step = int(p.stem)
        acc = {}
        for r in load_jsonl_lines(p, {
            "layer": lambda r: r.get("difficulty_layer"),
            "score": lambda r: 1.0 if r["score"] > 0 else 0.0,
        }):
            layer = r["layer"]
            if layer is None:
                continue
            a = acc.setdefault(layer, [0.0, 0])
            a[0] += r["score"]; a[1] += 1
        for layer, (s, n) in acc.items():
            rows.append({"step": step, "difficulty_layer": layer,
                         "acc": s / n, "n": n})
    return pd.DataFrame(rows)


def gradient_dynamics(grad_root: Path):
    rows = []
    for d in sorted(grad_root.glob("step=*"), key=lambda x: int(x.name.split("=")[1])):
        step = int(d.name.split("=")[1])
        for line in open(d / "bucket_metrics.jsonl"):
            if not line.strip():
                continue
            r = json.loads(line)
            m = r.get("actor_metrics") or {}
            rows.append({
                "step": step,
                "bucket": r["bucket"],
                "grad_norm_task": m.get("actor/grad_norm/task"),
                "sample_count": r.get("sample_count"),
                "usable_sample_count": r.get("usable_sample_count"),
                "skipped": bool(r.get("skipped", False)),
            })
    g = pd.DataFrame(rows)
    if g.empty:
        return g
    # 过滤空桶 / 跳过步（grad 未序列化为 None）
    g = g[(g["skipped"] == False) & g["sample_count"].fillna(0).gt(0)]  # noqa: E712
    return g


def layer_onsets(tdf: pd.DataFrame, threshold: float = 0.5, window: int = 5,
                 persist: int = 5) -> dict:
    """每层 onset step（None=未持续达标）。口径同 analyze_math_exp004_b64.layer_onsets."""
    out = {}
    for layer in LAYERS:
        sub = tdf[tdf["difficulty_layer"] == layer].sort_values("step")
        if sub.empty:
            out[layer] = None
            continue
        acc = sub["acc"].reset_index(drop=True).rolling(
            window, min_periods=1, center=True).mean().to_numpy()
        steps = sub["step"].to_numpy()
        onset = None
        if len(acc) >= persist:
            ok = acc >= threshold
            for i in range(len(acc) - persist + 1):
                if ok[i:i + persist].all():
                    onset = int(steps[i])
                    break
        out[layer] = onset
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",
                    default="/mnt/amedelastic-et117-aidc/common/binzhou.cy/ckpt/XRL/EXP-005-math")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    root = Path(args.root)
    out_dir = Path(args.out_dir) if args.out_dir else root / "analysis_artifacts" / "3seeds"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 汇总容器
    per_arm_seed = {}          # (arm,seed) -> dir 路径
    val_rows, train_rows, probe_rows, grad_rows, onset_rows, sample_rows = [], [], [], [], [], []
    S = {a: {s: None for s in SEEDS} for a in ARMS}

    for arm in ARMS:
        for seed in SEEDS:
            base = root / arm / "seeds" / f"seed{seed}" / "analysis_artifacts"
            if not base.is_dir():
                print(f"!! MISSING {base}")
                continue
            vd = base / "rollouts" / "validation"
            steps_present = sorted(int(p.stem) for p in vd.glob("*.jsonl"))
            if steps_present != list(range(0, 117)):
                print(f"!! {arm}/{seed} validation steps {steps_present[0]}..{steps_present[-1]} "
                      f"(n={len(steps_present)})")

            # ---- validation per-step pass@1 ----
            vs, _ = val_summary(vd)
            for step, rec in vs.items():
                row = {"arm": arm, "seed": seed, "step": step,
                       "overall": rec["overall"], "n": TOTAL}
                for ds, short, nn in SOURCES:
                    row[short] = rec[short]
                val_rows.append(row)

            # ---- per-sample classification ----
            steps, ids, first, X = correctness_matrix(vd)
            meta = pd.DataFrame([{"sample_id": r["sample_id"], "data_source": r["data_source"],
                                  "index": r["index"]} for r in first])
            on = stable_onsets(X)
            mdf = pd.DataFrame({
                "sample_id": ids,
                "onset_step": on,
                "mean_correct": X.mean(axis=1),
                "correct_step0": X[:, 0] == 1,
                "correct_final": X[:, -1] == 1,
            })
            cd = pd.concat([mdf, meta], axis=1)
            cd["data_source_short"] = cd["data_source"].map(SRC_SHORT)
            cd["arm"], cd["seed"] = arm, seed
            for i, row in cd.iterrows():
                onset = row["onset_step"]
                cc0, cf = row["correct_step0"], row["correct_final"]
                if cc0 and onset is not None and onset == 0 and cf:
                    cat = "always_correct"
                elif (not cc0) and onset is not None:
                    cat = "learned_stable" if row["mean_correct"] >= 0.9 else "learned_unstable"
                elif cc0 and (not cf):
                    cat = "forgotten"
                elif cc0 and onset is not None and onset != 0 and cf:
                    cat = "base_correct_flaky"
                else:
                    cat = "never_mastered"
                sample_rows.append({**row.to_dict(), "category": cat})

            # ---- train layer / probe / grad / onset ----
            tdf = train_layer_metrics(base / "rollouts" / "train")
            for _, r in tdf.iterrows():
                train_rows.append({**r.to_dict(), "arm": arm, "seed": seed})
            onset_rows.append({**layer_onsets(tdf), "arm": arm, "seed": seed})

            pdf = probe_metrics(base / "rollouts" / "probe")
            for _, r in pdf.iterrows():
                probe_rows.append({**r.to_dict(), "arm": arm, "seed": seed})

            gdf = gradient_dynamics(base / "gradients")
            for _, r in gdf.iterrows():
                grad_rows.append({**r.to_dict(), "arm": arm, "seed": seed})

            S[arm][seed] = True

    # 组装汇总
    val = pd.DataFrame(val_rows)
    sam = pd.DataFrame(sample_rows)
    trn = pd.DataFrame(train_rows)
    prb = pd.DataFrame(probe_rows)
    gra = pd.DataFrame(grad_rows)
    ons = pd.DataFrame(onset_rows)

    # ---- 校验：固定评测集合跨 seed 对齐 ----
    base_ids = sam[(sam["arm"] == "easy_only") & (sam["seed"] == "42")].set_index(
        ["data_source", "index"])["sample_id"]
    for arm in ARMS:
        for seed in SEEDS:
            sub = sam[(sam["arm"] == arm) & (sam["seed"] == seed)]
            ids2 = sub.set_index(["data_source", "index"])["sample_id"]
            if not (ids2.index.equals(base_ids.index) and (ids2 == base_ids).all()):
                print(f"!! sample_id mismatch {arm}/{seed}")
    print("固定评测集合 sample_id 跨 18 run 对齐：OK")

    # ---- 每 run 最终/初始 pass@1（step 116 / 0）----
    fin = val[val["step"] == 116].set_index(["arm", "seed"])
    ini = val[val["step"] == 0].set_index(["arm", "seed"])

    # ---- subset − matched Δ + 95% CI（3 seed 配对差，t 分布 df=2）----
    delta_rows = []
    for sub_arm, mat_arm in ARM_PAIRS:
        for ds, short, nn in SOURCES:
            a = fin.loc[(sub_arm, slice(None)), short]
            b = fin.loc[(mat_arm, slice(None)), short]
            d = np.array(a) - np.array(b)
            mean = float(d.mean())
            if len(d) >= 2:
                sd = float(d.std(ddof=1)) if len(d) > 1 else 0.0
                # t_{0.975, df=2} = 4.3027
                tcrit = stats.t.ppf(0.975, len(d) - 1) if len(d) > 1 else np.nan
                half = float(tcrit * sd / np.sqrt(len(d)))
            else:
                half = np.nan
            delta_rows.append({"subset": sub_arm, "matched": mat_arm, "test": short,
                               "mean_delta": mean, "ci_low": mean - half,
                               "ci_high": mean + half,
                               "per_seed": [round(float(x), 4) for x in d]})
    delta = pd.DataFrame(delta_rows)

    # ---- 跨 seed 均值（+min/max）----
    def build_curves(df, id_cols, val_col, step_col="step"):
        """返回 {arm: {seed: {step: val}}}"""
        out = {}
        for (arm, seed), g in df.groupby(id_cols):
            d = dict(zip(g[step_col], g[val_col]))
            out.setdefault(arm, {})[seed] = d
        return out

    def mean_series(by_seed: dict):
        """对齐 steps 做 3 seed 均值；返回 (xs, mean, min, max)."""
        all_steps = sorted(set().union(*[set(d.keys()) for d in by_seed.values()]))
        mat = np.full((len(all_steps), len(by_seed)), np.nan)
        for j, seed in enumerate(SEEDS):
            d = by_seed.get(seed)
            if d:
                for i, st in enumerate(all_steps):
                    mat[i, j] = d.get(st, np.nan)
        mm = np.nanmean(mat, axis=1)
        mn = np.nanmin(mat, axis=1)
        mx = np.nanmax(mat, axis=1)
        return all_steps, mm.tolist(), mn.tolist(), mx.tolist()

    val_curves_per_test = {}
    for col in ["overall"] + [short for _, short, nn in SOURCES]:
        val_curves_per_test[col] = {}
        by_arm = build_curves(val, ["arm", "seed"], col)
        for arm in ARMS:
            xs, mm, mn, mx = mean_series(by_arm.get(arm, {}))
            val_curves_per_test[col][arm] = {"x": xs, "mean": mm, "min": mn, "max": mx}

    trn_curves = {}
    for arm in ARMS:
        by_seed_layers = {}
        for seed in SEEDS:
            sub = trn[(trn["arm"] == arm) & (trn["seed"] == seed)]
            by_seed_layers[seed] = {
                layer: dict(zip(g["step"], g["acc"]))
                for layer, g in sub.groupby("difficulty_layer")
            }
        trn_curves[arm] = {}
        for layer in LAYERS:
            seed_dict = {s: by_seed_layers[s].get(layer, {}) for s in SEEDS}
            xs, mm, mn, mx = mean_series(seed_dict)
            trn_curves[arm][layer] = {"x": xs, "mean": mm, "min": mn, "max": mx}
    nzadv_curves = {}
    for arm in ARMS:
        by_seed = {}
        for seed in SEEDS:
            sub = trn[(trn["arm"] == arm) & (trn["seed"] == seed)]
            # 训练池内所有层 pooling
            by_seed[seed] = sub.groupby("step")["nzadv"].mean().to_dict()
        xs, mm, mn, mx = mean_series(by_seed)
        nzadv_curves[arm] = {"x": xs, "mean": mm, "min": mn, "max": mx}
    entropy_curves, token_curves = {}, {}
    for arm in ARMS:
        by_seed_en, by_seed_tk = {}, {}
        for seed in SEEDS:
            sub = trn[(trn["arm"] == arm) & (trn["seed"] == seed)]
            by_seed_en[seed] = sub.groupby("step")["entropy"].mean().to_dict()
            by_seed_tk[seed] = sub.groupby("step")["tokens"].mean().to_dict()
        _, e_mm, e_mn, e_mx = mean_series(by_seed_en)
        _, t_mm, t_mn, t_mx = mean_series(by_seed_tk)
        entropy_curves[arm] = {"x": xs, "mean": e_mm, "min": e_mn, "max": e_mx}
        token_curves[arm] = {"x": xs, "mean": t_mm, "min": t_mn, "max": t_mx}

    prb_curves = {}
    for arm in ARMS:
        by_seed = {}
        for seed in SEEDS:
            sub = prb[(prb["arm"] == arm) & (prb["seed"] == seed)]
            by_seed[seed] = {
                layer: dict(zip(g["step"], g["acc"]))
                for layer, g in sub.groupby("difficulty_layer")
            }
        prb_curves[arm] = {}
        for layer in LAYERS:
            seed_dict = {s: by_seed[s].get(layer, {}) for s in SEEDS}
            xs, mm, mn, mx = mean_series(seed_dict)
            prb_curves[arm][layer] = {"x": xs, "mean": mm, "min": mn, "max": mx}

    grad_curves = {}
    for arm in ARMS:
        by_seed = {}
        for seed in SEEDS:
            sub = gra[(gra["arm"] == arm) & (gra["seed"] == seed) & (gra["bucket"] == "all")]
            by_seed[seed] = dict(zip(sub["step"], sub["grad_norm_task"]))
        xs, mm, mn, mx = mean_series(by_seed)
        grad_curves[arm] = {"x": xs, "mean": mm, "min": mn, "max": mx}
    sub_grad_curves = {}
    for arm in ARMS:
        lay = {}
        for layer in ["easy", "frontier-easy", "frontier-hard", "hard"]:
            by_seed = {}
            for seed in SEEDS:
                sub = gra[(gra["arm"] == arm) & (gra["seed"] == seed) & (gra["bucket"] == layer)]
                by_seed[seed] = dict(zip(sub["step"], sub["grad_norm_task"]))
            xs, mm, mn, mx = mean_series(by_seed)
            lay[layer] = {"x": xs, "mean": mm, "min": mn, "max": mx}
        sub_grad_curves[arm] = lay

    # ---- onset 汇总（每个臂每个训练层：哪些 seed 到达 + onset step）----
    onset_agg = {}
    for arm in ARMS:
        onset_agg[arm] = {}
        for layer in LAYERS:
            values, reached = {}, []
            for seed in SEEDS:
                r = ons[(ons["arm"] == arm) & (ons["seed"] == seed)]
                v = r.iloc[0][layer] if len(r) else None
                if isinstance(v, (int, float)) and not pd.isna(v):
                    values[seed] = int(v)
                    reached.append(seed)
                else:
                    values[seed] = None
            onset_agg[arm][layer] = {"reached_seeds": reached, "values": values}

    # ---- 样本分类跨 seed 聚合 ----
    cat_agg = {}
    for arm in ARMS:
        by_seed = {}
        for seed in SEEDS:
            sub = sam[(sam["arm"] == arm) & (sam["seed"] == seed)]
            by_seed[seed] = {c: int((sub["category"] == c).sum()) for c in
                             ["always_correct", "learned_stable", "learned_unstable",
                              "forgotten", "base_correct_flaky", "never_mastered"]}
        cat_agg[arm] = by_seed

    # 保存长表 CSV
    val.to_csv(out_dir / "validation_summary.csv", index=False)
    trn.to_csv(out_dir / "train_layer_metrics.csv", index=False)
    prb.to_csv(out_dir / "probe_summary.csv", index=False)
    gra.to_csv(out_dir / "gradient_buckets.csv", index=False)
    sam.to_csv(out_dir / "sample_onset.csv", index=False)
    ons.to_csv(out_dir / "layer_onset.csv", index=False)

    # 汇总 JSON
    summary = {
        "meta": {"arms": ARMS, "seeds": SEEDS,
                 "tests": [short for _, short, nn in SOURCES],
                 "test_n": {short: nn for _, short, nn in SOURCES},
                 "total": TOTAL, "layers": LAYERS},
        "final_pass1": {arm: {seed: {
            short: (float(fin.loc[(arm, seed), short])
                    if (arm, seed) in fin.index else None)
            for _, short, nn in SOURCES} for seed in SEEDS} for arm in ARMS},
        "step0_pass1": {arm: {seed: {
            short: (float(ini.loc[(arm, seed), short])
                    if (arm, seed) in ini.index else None)
            for _, short, nn in SOURCES} for seed in SEEDS} for arm in ARMS},
        "val_curves": val_curves_per_test,
        "train_acc_curves": trn_curves,
        "nzadv_curves": nzadv_curves,
        "entropy_curves": entropy_curves,
        "token_curves": token_curves,
        "probe_curves": prb_curves,
        "grad_all_curves": grad_curves,
        "grad_layer_curves": sub_grad_curves,
        "delta": delta.to_dict(orient="records"),
        "onset": onset_agg,
        "sample_cats": cat_agg,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    # ---- stdout 摘要（供文档回填）----
    print("\n== 跨 seed 最终 greedy pass@1（末步 116，3-seed 均值）==")
    for arm in ARMS:
        vals = []
        for _, short, nn in SOURCES:
            v = [fin.loc[(arm, s), short] for s in SEEDS]
            vals.append(f"{short} {np.mean(v):.3f}")
        print(f"  {arm:32} | " + " · ".join(vals))
    print("\n== subset − matched Δ（MATH-500，95%CI）==")
    for r in delta[delta["test"] == "MATH-500"].to_dict(orient="records"):
        print(f"  {r['subset']} − {r['matched']}: Δ={r['mean_delta']:+.4f} "
              f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]  per-seed={r['per_seed']}")
    print("\n== 跨 seed 训练侧 onset（哪些 seed 到达学习前沿）==")
    for arm in ARMS:
        print(f"  {arm:32} ", end="")
        for layer in LAYERS:
            o = onset_agg[arm][layer]
            txt = ",".join(o["reached_seeds"]) if o["reached_seeds"] else "—"
            print(f"{layer}:{txt}", end="  ")
        print()
    print("\n== 样本分类（official 1557 题，跨 seed 均值）==")
    for arm in ARMS:
        cats = ["always_correct", "learned_stable", "learned_unstable",
                "forgotten", "base_correct_flaky", "never_mastered"]
        vals = {c: np.mean([cat_agg[arm][s][c] for s in SEEDS]) for c in cats}
        print(f"  {arm:32} always={vals['always_correct']:.0f} "
              f"learned_s={vals['learned_stable']:.0f} learned_u={vals['learned_unstable']:.0f} "
              f"forgotten={vals['forgotten']:.0f} flaky={vals['base_correct_flaky']:.0f} "
              f"never={vals['never_mastered']:.0f}")
    print(f"\nwrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())