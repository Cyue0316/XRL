"""EXP-006 D2: weight-space closure between replayed and actual updates.

Compares full-precision (fp32) state dicts:
  anchor   = checkpoint N (dump-only mode of replay_update_step.py)
  actual   = checkpoint N+1 (dump-only)
  replay   = replayed weights from snapshot step N+1

Reports, over all parameter weights and per tensor:
  pearson r / sign agreement between Δactual and Δreplay (both vs anchor)
  relative residual ||Δactual - Δreplay|| / ||Δactual||
A second replay (same inputs) can be passed as --replay2 to measure the
hardware-nondeterminism floor: ||Δreplay1 - Δreplay2|| / ||Δactual||.

    python3 scripts/compare_replay_closure.py \
      --anchor .../anchor_full_model.pt --actual .../anchor_full_model.pt \
      --replay .../replayed_full_model.pt [--replay2 ...] --output closure.json
"""

from __future__ import annotations

import argparse
import json

import torch


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _pair_stats(d_ref, d_cmp):
    dot = s1 = s2 = 0.0
    agree = moved = 0
    for k in d_ref:
        fa = d_ref[k].flatten().float()
        fr = d_cmp[k].flatten().float()
        dot += float((fa * fr).sum())
        s1 += float((fa**2).sum())
        s2 += float((fr**2).sum())
        m = (fa != 0) | (fr != 0)
        agree += int(((fa.sign() == fr.sign()) & m).sum())
        moved += int(m.sum())
    return {
        "pearson_r": dot / (s1**0.5 * s2**0.5) if s1 > 0 and s2 > 0 else None,
        "sign_agreement_moved": agree / moved if moved else None,
        "moved_fraction": moved,
        "rms_ref": s1**0.5,
        "rms_cmp": s2**0.5,
    }


def _residual(d_ref, d_cmp):
    num = den = 0.0
    for k in d_ref:
        num += float(((d_ref[k].float() - d_cmp[k].float()) ** 2).sum())
        den += float((d_ref[k].float() ** 2).sum())
    return (num**0.5, den**0.5, num**0.5 / den**0.5 if den > 0 else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", required=True)
    ap.add_argument("--actual", required=True)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--replay2", default=None)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    anchor = _load(args.anchor)
    actual = _load(args.actual)
    replay = _load(args.replay)
    keys = list(anchor.keys())
    assert set(keys) == set(actual.keys()) == set(replay.keys()), "state dict key mismatch"

    d_actual = {k: actual[k].float() - anchor[k].float() for k in keys}
    d_replay = {k: replay[k].float() - anchor[k].float() for k in keys}

    result = {"anchor": args.anchor, "actual": args.actual, "replay": args.replay}
    result["actual_vs_replay"] = _pair_stats(d_actual, d_replay)
    res, disp, rel = _residual(d_actual, d_replay)
    result["residual"] = {"rms": res, "displacement_rms": disp, "relative": rel}

    if args.replay2:
        replay2 = _load(args.replay2)
        assert set(replay2.keys()) == set(keys)
        d_replay2 = {k: replay2[k].float() - anchor[k].float() for k in keys}
        result["replay_vs_replay2"] = _pair_stats(d_replay, d_replay2)
        res2, _, rel2 = _residual(d_replay, d_replay2)
        result["replay_jitter"] = {"rms": res2, "relative_to_displacement": res2 / disp if disp > 0 else None}
        result["actual_vs_replay2"] = _pair_stats(d_actual, d_replay2)

    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
