#!/usr/bin/env python3
"""Difficulty -> feature-set mapping (EXP-006-rep-diffmap, P0).

Question-level one-vs-rest standardized effects per static difficulty layer,
family-cluster (question-level) bootstrap max-t calibration, per-question
top-k feature sets, and a layer-discrimination probe. Descriptive evidence
only; see docs/rlvr/difficulty-feature-map.md for boundaries.

usage: analyze_difficulty_feature_map.py --readout <readout_dir> --output <out_dir>
                                          [--probe-input <selected_features.json>] [--split discovery]
"""
import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

TOP_K = 64          # matches frozen dictionary k (per-question feature set)
EFFECT_FLOOR = 1e-3  # pre-registered along chapter-4 template
MIN_SUPPORT = 20     # minimum questions above firing floor within a layer
BOOT_DRAWS = 2000
BOOT_SEED = 42
TARGET_FEATURE = 1614  # mech-chain target, reported separately


def load_readout(readout_dir):
    man = json.loads((Path(readout_dir) / "manifest.json").read_text())
    questions = man["questions"]
    labels = np.array([q["difficulty_initial"] for q in questions])
    fams = [q["family_id"] for q in questions]
    mean_act = np.load(Path(readout_dir) / "mean_activation.npy")
    firing = np.load(Path(readout_dir) / "firing_rate.npy")
    assert mean_act.shape == firing.shape == (len(labels), mean_act.shape[1])
    assert len(set(fams)) == len(fams), "readout rows must be distinct questions"
    return man, questions, labels, mean_act, firing


def one_vs_rest_effects(X, labels, layers):
    """Question-level standardized mean difference (d) per layer vs rest, per feature."""
    n = len(labels)
    effects, supports = {}, {}
    for layer in layers:
        m = labels == layer
        a, b = X[m], X[~m]
        p1, p0 = m.mean(), 1 - m.mean()
        pooled = np.sqrt((a.var(axis=0, ddof=1) * m.sum() + b.var(axis=0, ddof=1) * (n - m.sum())) / (n - 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            d = (a.mean(axis=0) - b.mean(axis=0)) / pooled
        effects[layer] = d
        supports[layer] = m
    return effects, supports


def bootstrap_max_t(X, labels, layers, draws=BOOT_DRAWS, seed=BOOT_SEED):
    """Resample questions within each layer (family-cluster = question),
    recompute one-vs-rest d, take |max| across all features x layers per draw."""
    rng = np.random.default_rng(seed)
    n, f = X.shape
    max_t = np.empty(draws)
    # 预先对每个层做行索引，X 视作题级单元（已聚合、题独立）
    for draw in range(draws):
        idx = np.empty(n, dtype=int)
        for layer in layers:
            li = np.flatnonzero(labels == layer)
            idx[li] = li[rng.integers(0, len(li), len(li))]
        Xb = X[idx]
        local_max = 0.0
        for layer in layers:
            m = labels == layer
            a, b = Xb[m], Xb[~m]
            na, nb = m.sum(), n - m.sum()
            pooled = np.sqrt((a.var(axis=0, ddof=1) * na + b.var(axis=0, ddof=1) * nb) / (n - 2))
            with np.errstate(divide="ignore", invalid="ignore"):
                d = np.abs((a.mean(axis=0) - b.mean(axis=0)) / pooled)
            d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
            local_max = max(local_max, d.max())
        max_t[draw] = local_max
    return max_t


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--readout", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--split", default="discovery")
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    man, questions, labels, mean_act, firing = load_readout(args.readout)
    layers = sorted(set(labels))
    n, f = mean_act.shape
    print(f"readout: {n} questions x {f} features; layers: {dict(Counter(labels))}")

    X = firing.astype(np.float64)  # 判别与效应主指标用 firing_rate（激活占比），mean 同步导出
    effects, supports = one_vs_rest_effects(X, labels, layers)
    effects_mean = one_vs_rest_effects(mean_act.astype(np.float64), labels, layers)[0]

    print("bootstrap max-t ...")
    max_t = bootstrap_max_t(X, labels, layers)
    crit = np.quantile(max_t, 0.95)
    print(f"max-t 95% critical value: {crit:.3f}")

    selected = {}
    table_rows = []
    for layer in layers:
        d = effects[layer]
        support = (X[supports[layer]] > EFFECT_FLOOR).sum(axis=0)
        strong = np.flatnonzero((np.abs(d) > crit) & (support >= MIN_SUPPORT))
        # 排序：|d| 降序，正负分开报
        order = strong[np.argsort(-np.abs(d[strong]))]
        selected[layer] = order.tolist()
        print(f"{layer}: enriched/depleted (|d|>max-t crit, support>={MIN_SUPPORT}): {len(strong)}")
        for fe in order[:200]:
            table_rows.append({"feature": int(fe), "layer": layer, "d_firing": float(d[fe]),
                               "d_mean_activation": float(effects_mean[layer][fe]),
                               "direction": "up" if d[fe] > 0 else "down",
                               "support_questions": int(support[fe])})
    with open(out / f"difficulty_effects_{args.split}.json", "w") as fh:
        json.dump({"critical_value_95": float(crit), "bootstrap_draws": BOOT_DRAWS,
                   "layers": layers, "selected": {k: [int(i) for i in v] for k, v in selected.items()},
                   "top_rows": table_rows}, fh)

    # 效应量排序表（描述性导出，未过族级校正——设计文档边界：只报方向/排序）
    ranked_rows = []
    for layer in layers:
        d = effects[layer]
        support = (X[supports[layer]] > EFFECT_FLOOR).sum(axis=0)
        for fe in np.argsort(-np.abs(d))[:50]:
            ranked_rows.append({"feature": int(fe), "layer": layer, "d_firing": float(d[fe]),
                                "direction": "up" if d[fe] > 0 else "down",
                                "support_questions": int(support[fe])})
    with open(out / f"effect_ranking_{args.split}.json", "w") as fh:
        json.dump({"note": "descriptive ranking; NO feature passed family-wise max-t correction",
                   "rows": ranked_rows}, fh)

    # 逐题特征集（top-k firing + above-floor mean_activation），逐题导出
    per_q = []
    for i, q in enumerate(questions):
        fr = firing[i]
        top = np.argsort(-fr)[:TOP_K]
        per_q.append({"sample_id": q["sample_id"], "family_id": q["family_id"],
                      "difficulty_initial": q["difficulty_initial"],
                      "top_features": [int(t) for t in top],
                      "top_firing": [float(fr[t]) for t in top]})
    with open(out / f"per_question_features_{args.split}.json", "w") as fh:
        json.dump(per_q, fh)

    # 1614 联动单列
    row1614 = {"feature": TARGET_FEATURE}
    for layer in layers:
        row1614[f"d_firing_{layer}"] = float(effects[layer][TARGET_FEATURE])
        row1614[f"firing_mean_{layer}"] = float(X[supports[layer]][:, TARGET_FEATURE].mean())
    with open(out / f"feature_1614_{args.split}.json", "w") as fh:
        json.dump(row1614, fh)
    print("1614:", {k: round(v, 4) for k, v in row1614.items() if k != "feature"})

    # 判别初评（当前 split 内部题级 CV；独立切片验证由 P0b 提供）
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, f1_score

    feats = sorted({fe for v in selected.values() for fe in v})
    result = {"n_features_selected": len(feats), "split": args.split}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=BOOT_SEED)
    # 全特征判别（无条件下运行——回答"难度信息是否存在、量级多大"）
    pred_all = cross_val_predict(LogisticRegression(max_iter=3000, C=0.1),
                                 StandardScaler().fit_transform(X), labels, cv=cv)
    result["cv_macro_accuracy_all_features"] = float(accuracy_score(labels, pred_all))
    result["f1_all_features"] = float(f1_score(labels, pred_all, average="macro"))
    result["confusion_all"] = {f"{t}|{p}": int(c) for (t, p), c in
                                Counter(zip(labels, pred_all)).items()}
    if len(feats) >= 4:
        Xs = StandardScaler().fit_transform(X[:, feats])
        clf = LogisticRegression(max_iter=2000, C=1.0)
        pred = cross_val_predict(clf, Xs, labels, cv=cv)
        result["cv_macro_accuracy"] = float(accuracy_score(labels, pred))
        result["cv_macro_f1"] = float(f1_score(labels, pred, average="macro"))
        result["confusion"] = {f"{t}|{p}": int(c) for (t, p), c in
                                Counter(zip(labels, pred)).items()}
    with open(out / f"probe_{args.split}.json", "w") as fh:
        json.dump(result, fh)
    print("probe:", {k: v for k, v in result.items() if k != "confusion"})


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "16")
    main()