#!/usr/bin/env python3
"""EXP-006-rep-diffmap P0b: cross-split validation of the difficulty->feature map.

Trains the full-feature layer probe on the discovery readout, evaluates on the
held-out validation and confirmation readouts; checks the 1614 difficulty
monotonicity and the sign stability of the frozen discovery top-40 effects.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

FROZEN = json.load(open("/tmp/c4diffmap_frozen_features.json"))  # 1614 + top-10/layer by |d|


def load(readout_dir):
    man = json.loads((Path(readout_dir) / "manifest.json").read_text())
    labels = np.array([q["difficulty_initial"] for q in man["questions"]])
    X = np.load(Path(readout_dir) / "firing_rate.npy")
    return labels, X


def effects(X, labels, layers):
    out = {}
    n = len(labels)
    for layer in layers:
        m = labels == layer
        a, b = X[m], X[~m]
        pooled = np.sqrt((a.var(axis=0, ddof=1) * m.sum() + b.var(axis=0, ddof=1) * (n - m.sum())) / (n - 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            out[layer] = (a.mean(axis=0) - b.mean(axis=0)) / pooled
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--discovery", required=True)
    p.add_argument("--validation", required=True)
    p.add_argument("--confirmation", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    yd, Xd = load(args.discovery)
    yv, Xv = load(args.validation)
    yc, Xc = load(args.confirmation)
    layers = sorted(set(yd))
    result = {"n": {"discovery": len(yd), "validation": len(yv), "confirmation": len(yc)}}

    # 1) 全特征判别：discovery 训练 → 独立切片测试
    scaler = StandardScaler().fit(Xd)
    clf = LogisticRegression(max_iter=3000, C=0.1).fit(scaler.transform(Xd), yd)
    for name, y, X in (("validation", yv, Xv), ("confirmation", yc, Xc)):
        pred = clf.predict(scaler.transform(X))
        result[f"macro_accuracy_{name}"] = float(accuracy_score(y, pred))
        result[f"macro_f1_{name}"] = float(f1_score(y, pred, average="macro"))
        result[f"confusion_{name}"] = {f"{t}|{p_}": int(c) for (t, p_), c in
                                       Counter(zip(y, pred)).items()}

    # 2) 1614 难度单调性：各层 firing 均值（三个切片分别）
    f1614 = {}
    for name, y, X in (("discovery", yd, Xd), ("validation", yv, Xv), ("confirmation", yc, Xc)):
        f1614[name] = {layer: float(X[y == layer][:, 1614].mean()) for layer in layers}
    result["f1614_layer_means"] = f1614

    # 3) 冻结名单的效应符号稳定性：d 相关系数（discovery vs 独立切片，逐层）
    ed, ev, ec = effects(Xd, yd, layers), effects(Xv, yv, layers), effects(Xc, yc, layers)
    frozen = np.array(FROZEN)
    stability = {}
    for layer in layers:
        dv, dc = ev[layer][frozen], ec[layer][frozen]
        dd = ed[layer][frozen]
        def pearson(a, b):
            if a.std() > 0 and b.std() > 0:
                return float(np.corrcoef(a, b)[0, 1])
            return None
        stability[layer] = {
            "spearman_discovery_validation": pearson(np.argsort(np.argsort(dd)), np.argsort(np.argsort(dv))),
            "spearman_discovery_confirmation": pearson(np.argsort(np.argsort(dd)), np.argsort(np.argsort(dc))),
            "sign_agreement_validation": float((np.sign(dd) == np.sign(dv)).mean()),
            "sign_agreement_confirmation": float((np.sign(dd) == np.sign(dc)).mean()),
            "d1614_validation": float(ev[layer][1614]), "d1614_confirmation": float(ec[layer][1614]),
            "d1614_discovery": float(ed[layer][1614]),
        }
    result["frozen_effect_stability"] = stability

    with open(args.output, "w") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result, indent=1)[:2400])


if __name__ == "__main__":
    main()
