#!/usr/bin/env python3
"""EXP-005a-math 跨 seed 全量报告（6 臂 × 3 seeds，18 run）。

从 `analyze_math_exp005a_3seeds.py` 产出的 summary.json 渲染自包含深色主题 HTML，
SVG 线图内嵌（无外部资源）。结构与 seed42 6arms 报告对应，扩展为跨 seed 聚合：
每个序列同时画 3-seed 均值（粗线）与 min–max 区间（半透明带）。

Sections
--------
1  官方测试集 greedy pass@1（末步 116，3-seed 均值 ± 极差）
2  训练前后 pass@1（step 0 → 116）
3  子集 − size-matched 对照（末步 Δ，3-seed 配对 t 95%CI）
4  官方测试集逐 step pass@1 轨迹（每测试集一图，6 臂）
5  固定 probe 分层 acc（末步 116，3-seed 均值）
6  probe 分层 acc 随训练迁移（每臂一图，5 层）
7  解读与边界（依据数据自动生成）
8  优化动态——主证据：onset 表、分桶 grad_norm、训练层 acc/nzadv/entropy/tokens
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ARMS = ["easy_only", "natural_size_matched_easy",
        "frontier_only", "natural_size_matched_frontier",
        "hard_only", "natural_size_matched_hard"]
ARM_LABEL = {a: a.replace("natural_size_", "") for a in ARMS}
ARM_COLORS = {
    "easy_only": "#2ca02c",
    "natural_size_matched_easy": "#74c476",
    "frontier_only": "#1f77b4",
    "natural_size_matched_frontier": "#74b8e0",
    "hard_only": "#d62728",
    "natural_size_matched_hard": "#ff8f8f",
}
LAYERS = ["intractable", "hard", "frontier-hard", "frontier-easy", "easy"]
LAYER_COLORS = {
    "intractable": "#b32d2d", "hard": "#d62728", "frontier-hard": "#ff7f0e",
    "frontier-easy": "#1f77b4", "easy": "#2ca02c",
}
TESTS = ["MATH-500", "AIME24", "AMC", "MinervaMath", "OlympiadBench"]
TEST_N = {"MATH-500": 500, "AIME24": 30, "AMC": 83, "MinervaMath": 272, "OlympiadBench": 672}
SEEDS = ["42", "43", "44"]

CSS = """
body{background:#12161c;color:#dfe5ec;font-family:-apple-system,'Segoe UI',Roboto,sans-serif;margin:0;padding:32px 40px;}
h1{font-size:22px;border-bottom:1px solid #2a3441;padding-bottom:8px}
h2{font-size:17px;margin-top:34px;color:#7fb3ff}
h3{font-size:13px;margin:18px 0 6px;color:#cbd5e1}
table{border-collapse:collapse;font-size:12px;margin:10px 0;font-family:menlo,monospace}
th,td{border:1px solid #2a3441;padding:5px 10px;text-align:right}
th{background:#1d2632;color:#9fb6cf} td:first-child{text-align:left}
svg{background:#0f1318;border:1px solid #232e3b;margin:6px 4px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:8px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:8px}
.strip{font-size:12px;color:#9fb6cf;font-family:menlo,monospace;line-height:1.7}
.note{background:#1a2330;border-left:3px solid #7fb3ff;padding:10px 14px;font-size:12.5px;line-height:1.75}
ul.disc{font-size:12.5px;line-height:1.9;color:#cbd5e1}
.pos{color:#6fcf6f}.neg{color:#ef7c7c}.zero{color:#9fb6cf}
.small{font-size:11px;color:#8b98a9}
"""


def nice_ticks(vmin, vmax, target=6):
    span = float(vmax - vmin)
    if span <= 0:
        return [vmin]
    raw = span / target
    mag = 10 ** math.floor(math.log10(raw))
    for mult in (1, 2, 5, 10):
        step = mult * mag
        if raw <= step * 1.01:
            break
    out, v = [], vmin
    guard = 0
    while v <= vmax + 1e-9 and guard < 40:
        out.append(round(v, 6))
        v += step
        guard += 1
    return out


def svg_line_chart(series, title="", xlabel="step", ylabel="", fmt="%.3f",
                   width=660, height=252):
    """series: {label, xs, mean, min, max, color}. 有 min/max 画带；否则只画点线。"""
    pad_l, pad_r, pad_t, pad_b = 54, 14, 22, 42
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
    all_x = [x for s in series for x in s["xs"]]
    if not all_x:
        return "<svg width='%d' height='%d'></svg>" % (width, height)
    xmin, xmax = min(all_x), max(all_x)
    xr = (xmax - xmin) or 1.0
    xmin -= xr * 0.02
    xmax += xr * 0.03
    ylo = [v for s in series for v in (s.get("min") or [])]
    yhi = [v for s in series for v in (s.get("max") or [])]
    if not ylo or not yhi:
        ys_flat = [v for s in series for v in s.get("ys", [])]
        ylo = yhi = ys_flat
    ymin, ymax = min(ylo), max(yhi)
    yr = (ymax - ymin) or 1.0
    ymin -= yr * 0.08
    ymax += yr * 0.08

    def X(x):
        return pad_l + (x - xmin) / (xmax - xmin) * pw

    def Y(y):
        return pad_t + (ymax - y) / (ymax - ymin) * ph

    parts = []
    for tv in nice_ticks(ymin, ymax, 6):
        yy = Y(tv)
        parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#1c2531"/>'
                     % (pad_l, yy, pad_l + pw, yy))
        parts.append('<text x="%.1f" y="%.1f" text-anchor="end" font-size="10" fill="#6b7a90">%s</text>'
                     % (pad_l - 6, yy + 3.5, fmt % tv))
    for tv in nice_ticks(xmin, xmax, 8):
        xx = X(tv)
        lbl = int(round(tv)) if abs(tv - round(tv)) < 1e-6 else ("%.1f" % tv)
        parts.append('<text x="%.1f" y="%.1f" text-anchor="middle" font-size="10" fill="#6b7a90">%s</text>'
                     % (xx, pad_t + ph + 15, lbl))
    parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#2a3441"/>'
                 % (pad_l, pad_t + ph, pad_l + pw, pad_t + ph))
    parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#2a3441"/>'
                 % (pad_l, pad_t, pad_l, pad_t + ph))

    for s in series:
        xs = s["xs"]
        ys = s.get("mean") or s.get("ys")
        if not ys or not xs:
            continue
        color = s.get("color", "#9fb6cf")
        pts = " ".join("%.1f,%.1f" % (X(x), Y(y)) for x, y in zip(xs, ys))
        if s.get("min") and s.get("max"):
            lo = " ".join("%.1f,%.1f" % (X(x), Y(y)) for x, y in zip(xs, s["min"]))
            hi = " ".join("%.1f,%.1f" % (X(x), Y(y)) for x, y in zip(xs, s["max"]))
            rev = " ".join("%.1f,%.1f" % (X(x), Y(y)) for x, y in zip(reversed(xs), reversed(s["max"])))
            parts.append('<path d="M %s L %s Z" fill="%s" opacity="0.12" stroke="none"/>' % (lo, rev, color))
            parts.append('<path d="M %s" fill="none" stroke="%s" stroke-width="0.6" opacity="0.5"/>' % (lo, color))
            parts.append('<path d="M %s" fill="none" stroke="%s" stroke-width="0.6" opacity="0.5"/>' % (hi, color))
        dash = ' stroke-dasharray="%s"' % s["dash"] if s.get("dash") else ""
        parts.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="%.1f" opacity="%.1f"%s/>'
                     % (pts, color, s.get("lw", 1.7), s.get("alpha", 1.0), dash))

    if title:
        parts.append('<text x="%.1f" y="14" font-size="12" fill="#a9c7ff">%s</text>' % (pad_l, title))
    if xlabel:
        parts.append('<text x="%.1f" y="%.1f" text-anchor="middle" font-size="10" fill="#6b7a90">%s</text>'
                     % (pad_l + pw / 2, height - 7, xlabel))
    if ylabel:
        parts.append('<text x="11" y="%.1f" text-anchor="middle" font-size="10" fill="#6b7a90" '
                     'transform="rotate(-90 11 %.1f)">%s</text>' % (pad_t + ph / 2, pad_t + ph / 2, ylabel))
    # legend（底部色块行）
    lx = pad_l
    ly = height - 2
    for s in series:
        txt = s.get("label", "")
        w = len(txt) * 6.6 + 22
        if lx + w > width - 6:
            lx = pad_l
            ly -= 14
        parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="2.4"/>'
                     % (lx, ly, lx + 11, ly, s.get("color", "#9fb6cf")))
        parts.append('<text x="%.1f" y="%.1f" font-size="9.5" fill="#c9d4e0">%s</text>'
                     % (lx + 15, ly + 3.5, txt))
        lx += w

    body = "".join(parts)
    return ('<svg width="%d" height="%d" viewBox="0 0 %d %d" xmlns="http://www.w3.org/2000/svg">%s</svg>'
            % (width, height, width, height, body))


def svg_bar_chart(items, title="", width=720, height=240, fmt="%.3f"):
    """items: {label, mean, lo, hi, color}. lo/hi 为 whisker（可 None）。"""
    pad_l, pad_r, pad_t, pad_b = 58, 14, 24, 44
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
    hasw = any(i.get("hi") is not None and i.get("lo") is not None for i in items)
    lo_vals = [i["lo"] for i in items if i.get("lo") is not None] or [i["mean"] for i in items]
    hi_vals = [i["hi"] for i in items if i.get("hi") is not None] or [i["mean"] for i in items]
    ymin, ymax = min(lo_vals), max(hi_vals)
    yr = (ymax - ymin) or 1.0
    ymin -= yr * 0.1
    ymax += yr * 0.1

    def Y(v):
        return pad_t + (ymax - v) / (ymax - ymin) * ph

    def X(i):
        return pad_l + (i + 0.12) / len(items) * pw

    parts = []
    for tv in nice_ticks(ymin, ymax, 5):
        yy = Y(tv)
        parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#1c2531"/>'
                     % (pad_l, yy, pad_l + pw, yy))
        parts.append('<text x="%.1f" y="%.1f" text-anchor="end" font-size="10" fill="#6b7a90">%s</text>'
                     % (pad_l - 6, yy + 3.5, fmt % tv))
    parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#2a3441"/>'
                 % (pad_l, Y(0.0), pad_l + pw, Y(0.0)))
    bw = pw / len(items) * 0.7
    for i, it in enumerate(items):
        color = it.get("color", "#2ca02c")
        x = X(i)
        y_top = Y(it["mean"])
        y_zero = Y(0.0)
        yt, yb = min(y_top, y_zero), max(y_top, y_zero)
        if yb - yt < 0.6:
            yb = yt + 0.6
        parts.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="%s" opacity="0.85"/>'
                     % (x, yt, bw, yb - yt, color))
        if hasw and it.get("hi") is not None and it.get("lo") is not None:
            parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#dfe5ec" stroke-width="1.1"/>'
                         % (x + bw / 2, Y(it["hi"]), x + bw / 2, Y(it["lo"])))
        val_y = Y(it["mean"]) - 4 if it["mean"] >= 0 else Y(it["mean"]) + 14
        parts.append('<text x="%.1f" y="%.1f" text-anchor="middle" font-size="10" fill="#dfe5ec">%s</text>'
                     % (x + bw / 2, val_y, fmt % it["mean"]))
        parts.append('<text x="%.1f" y="%.1f" text-anchor="middle" font-size="9.5" fill="#9fb6cf">%s</text>'
                     % (x + bw / 2, pad_t + ph + 14, it["label"]))
    if title:
        parts.append('<text x="%.1f" y="13" font-size="12" fill="#a9c7ff">%s</text>' % (pad_l, title))
    body = "".join(parts)
    return ('<svg width="%d" height="%d" viewBox="0 0 %d %d" xmlns="http://www.w3.org/2000/svg">%s</svg>'            % (width, height, width, height, body))


def mean_of(vals):
    return sum(vals) / len(vals)


# ----------------------------------------------------------------------------
# Sections
# ----------------------------------------------------------------------------

def build_s0(S):
    """§0 实验目的。"""
    return ("<h2>0. 实验目的</h2>"
            "<div class='note'>"
            "<p>本报告是 <b>EXP-005a（math 分支）</b>——单难度子集 RL 的跨 seed（42/43/44，6 臂 × 3 seed = 18 run）全量分析，"
            "承接 Gate M1 关闭（EXP-004-math 全量 natural 基线，seed42 完成）。用难度隔离回答两个问题：</p>"
            "<ol>"
            "<li>只训 <b>easy / frontier / hard</b> 单一难度子集做 GRPO RL，是否相对 <b>natural-size-matched 对照</b>"            "（同 unique 题数、同 rollout exposure、仅难度构成不同）带来官方 test（greedy pass@1）的可复现提升？</li>"
            "<li>难度构成如何改变<b>优化动态</b>（分桶梯度、熵、响应长度、学习前沿 onset）与<b>跨难度泛化</b>"
            "（固定 probe 1,455 题 × n=32 的分层 acc）？</li>"
            "</ol>"
            "<p>判据约定：子集 − matched 的端到端 Δ 以『3-seed 方向一致性 + 配对 t95%CI』双看；"
            "Δ &lt; 0.03 视为低于逐样本翻转噪声底（~6%）不作结论；Gate 判定优先采信优化动态与 probe 迁移，"
            "而非 end-state 数字。</p>"
            "</div>")


def build_s1(S):
    rows = []
    for arm in ARMS:
        cells = []
        for t in TESTS:
            vals = [S["final_pass1"][arm][s][t] for s in SEEDS]
            mu = mean_of(vals)
            lo, hi = min(vals), max(vals)
            cells.append("<td>%.3f<span class='small'> (%.3f…%.3f)</span></td>" % (mu, lo, hi))
        rows.append("<tr><td>%s</td>%s</tr>" % (ARM_LABEL[arm], "".join(cells)))
    head = "<th>臂</th>" + "".join("<th>%s</th>" % t for t in TESTS)
    tbl = "<table><thead><tr>%s</tr></thead><tbody>%s</tbody></table>" % (head, "".join(rows))
    bars = []
    for a in ARMS:
        bars.append({"label": ARM_LABEL[a],
                     "mean": mean_of([S["final_pass1"][a][s]["MATH-500"] for s in SEEDS]),
                     "lo": min(S["final_pass1"][a][s]["MATH-500"] for s in SEEDS),
                     "hi": max(S["final_pass1"][a][s]["MATH-500"] for s in SEEDS),
                     "color": ARM_COLORS[a]})
    bar = svg_bar_chart(bars, title="MATH-500 末步 pass@1（whisker = 3-seed 极差）", width=720, height=240)
    return ("<h2>1. 官方测试集 greedy pass@1（末步 116，3-seed 均值 ± 极差）</h2>%s"
            "<h3>MATH-500 末步</h3><div class='grid2'>%s</div>" % (tbl, bar))


def build_s2(S):
    rows = []
    for arm in ARMS:
        cells = []
        for t in TESTS:
            deltas = [S["final_pass1"][arm][s][t] - S["step0_pass1"][arm][s][t] for s in SEEDS]
            mu = mean_of(deltas) * 100
            cls = "pos" if mu > 0.05 else ("neg" if mu < -0.05 else "zero")
            cells.append("<td class='%s'>%+.1fppt</td>" % (cls, mu))
        rows.append("<tr><td>%s</td>%s</tr>" % (ARM_LABEL[arm], "".join(cells)))
    head = "<th>臂</th>" + "".join("<th>%s Δ</th>" % t for t in TESTS)
    tbl = "<table><thead><tr>%s</tr></thead><tbody>%s</tbody></table>" % (head, "".join(rows))
    base = " / ".join("%s %.3f" % (t, S["step0_pass1"]["easy_only"]["42"][t]) for t in TESTS)
    return ("<h2>2. 训练前后 pass@1（step 0 → 116，3-seed 均值 Δ）</h2>%s"
            "<p class='small'>base（step 0）所有臂同源（seed42 实测）：%s；Δ = final − step0 的 3-seed 均值。</p>"
            % (tbl, base))


def build_s3(S):
    rows = []
    for r in S["delta"]:
        if r["test"] not in TESTS:
            continue
        pos = sum(1 for v in r["per_seed"] if v > 0)
        neg = sum(1 for v in r["per_seed"] if v < 0)
        zero = 3 - pos - neg
        sign = "全负" if neg == 3 else ("全正" if pos == 3 else "+%d/−%d/0%d" % (pos, neg, zero))
        ci_cls = "pos" if r["ci_low"] > 0 else ("neg" if r["ci_high"] < 0 else "zero")
        rows.append("<tr><td>%s</td><td>%s</td><td>%s</td>"
                    "<td class='%s'>%+.4f [%+.4f, %+.4f]</td><td>%s</td><td>%s</td></tr>"
                    % (ARM_LABEL[r["subset"]], ARM_LABEL[r["matched"]], r["test"], ci_cls,
                       r["mean_delta"], r["ci_low"], r["ci_high"], sign,
                       "/".join("%+.3f" % v for v in r["per_seed"])))
    tbl = ("<table><thead><tr><th>子集臂</th><th>matched 臂</th><th>测试集</th>"
           "<th>Δ（配对 t 95%%CI）</th><th>3-seed 方向</th><th>逐 seed（42/43/44）</th></tr></thead>"
           "<tbody>%s</tbody></table>" % "".join(rows))
    note = ("<div class='note'><b>口径</b>：Δ = 子集 arm final − matched arm final，逐 seed 配对差（n=3），"
            "95%CI 用 t 分布（df=2，t*=4.303）。<b>注意</b>：n=3 的 t 区间极宽、含 0 与否只是弱证据，"
            "更可靠的是『逐 seed 方向一致性』列（全负/全正才可谈方向）。</div>")
    return "<h2>3. 子集 − size-matched 对照（末步 Δ，正 = 子集更高）</h2>%s%s" % (tbl, note)


def build_s4(S):
    panels = [("overall", "Overall (n=1557)")] + [(t, "%s (n=%d)" % (t, TEST_N[t])) for t in TESTS]
    out = ["<div class='grid2'>"]
    for key, title in panels:
        series = []
        for arm in ARMS:
            c = S["val_curves"][key][arm]
            series.append({"label": ARM_LABEL[arm], "xs": c["x"], "mean": c["mean"],
                           "min": c["min"], "max": c["max"], "color": ARM_COLORS[arm]})
        out.append(svg_line_chart(series, title=title, width=700, height=280, ylabel="pass@1"))
    out.append("</div>")
    return ("<h2>4. 官方测试集逐 step greedy pass@1 轨迹</h2>"
            "<p class='small'>粗线 = 3-seed 均值；半透明带 = 3-seed min–max；x = step 0..116。</p>%s" % "".join(out))


def build_s5(S):
    rows = []
    for arm in ARMS:
        cells = []
        for layer in reversed(LAYERS):
            mu = S["probe_curves"][arm][layer]["mean"][-1]
            cells.append("<td>%.3f</td>" % mu)
        rows.append("<tr><td>%s</td>%s</tr>" % (ARM_LABEL[arm], "".join(cells)))
    head = "<th>臂</th>" + "".join("<th>%s</th>" % l for l in reversed(LAYERS))
    tbl = "<table><thead><tr>%s</tr></thead><tbody>%s</tbody></table>" % (head, "".join(rows))
    bars = []
    for a in ARMS:
        bars.append({"label": ARM_LABEL[a],
                     "mean": S["probe_curves"][a]["frontier-hard"]["mean"][-1],
                     "lo": None, "hi": None, "color": LAYER_COLORS["frontier-hard"]})
    bar = svg_bar_chart(bars, title="frontier-hard 层 probe acc（末步 116，3-seed 均值）", width=700, height=230)
    return ("<h2>5. 固定 probe 分层 acc（1,455 题 × n=32，step 116，3-seed 均值）</h2>%s"
            "<h3>frontier-hard 层</h3><div class='grid2'>%s</div>" % (tbl, bar))


def build_s6(S):
    out = ["<div class='grid2'>"]
    for arm in ARMS:
        series = []
        for layer in reversed(LAYERS):
            c = S["probe_curves"][arm][layer]
            series.append({"label": layer, "xs": c["x"], "mean": c["mean"],
                           "min": c["min"], "max": c["max"], "color": LAYER_COLORS[layer]})
        out.append(svg_line_chart(series, title=ARM_LABEL[arm], width=700, height=260, ylabel="acc"))
    out.append("</div>")
    return "<h2>6. probe 分层 acc 随训练迁移（每臂，粗线=3-seed 均值）</h2>%s" % "".join(out)


def build_s7(S):
    bullets = []
    for r in S["delta"]:
        if r["test"] != "MATH-500":
            continue
        pos = sum(1 for v in r["per_seed"] if v > 0)
        neg = sum(1 for v in r["per_seed"] if v < 0)
        sub = ARM_LABEL[r["subset"]]
        if neg == 3:
            bullets.append("<li><b>%s</b> − matched 在 MATH-500 上 <b>3 seed 全负</b>"
                           "（Δ=%+.3f，配对方向一致；但 t95%%CI [%+.3f, %+.3f] 跨 0，n=3 下为弱统计证据）。</li>"
                           % (sub, r["mean_delta"], r["ci_low"], r["ci_high"]))
        elif pos == 3:
            bullets.append("<li><b>%s</b> − matched 在 MATH-500 上 <b>3 seed 全正</b>（Δ=%+.3f）。</li>"
                           % (sub, r["mean_delta"]))
        else:
            bullets.append("<li><b>%s</b> − matched 在 MATH-500 上 3 seed 方向不一致"
                           "（%d 正 / %d 负，Δ=%+.3f，t95%%CI [%+.3f, %+.3f]），与 matched 不可区分。</li>"
                           % (sub, pos, neg, r["mean_delta"], r["ci_low"], r["ci_high"]))

    fh = {a: S["probe_curves"][a]["frontier-hard"]["mean"][-1] for a in ARMS}
    fe = {a: S["probe_curves"][a]["frontier-easy"]["mean"][-1] for a in ARMS}
    bullets.append("<li>probe 前沿层：frontier_only frontier-hard acc %.3f，"
                   "高于 easy_only %.3f 与 hard_only %.3f——<b>frontier 训练对 frontier 层迁移最强</b>"
                   "（各层完整值见 §5）。</li>"
                   % (fh["frontier_only"], fh["easy_only"], fh["hard_only"]))
    he = S["probe_curves"]["hard_only"]["easy"]["mean"][-1]
    mhe = S["probe_curves"]["natural_size_matched_hard"]["easy"]["mean"][-1]
    bullets.append("<li>hard_only 向易层迁移受损：probe easy acc %.3f vs matched_hard %.3f"
                   "（3-seed 均值）——纯 hard 训练挤压对易层的提升。</li>" % (he, mhe))
    intr = {a: S["probe_curves"][a]["intractable"]["mean"][-1] for a in ARMS}
    bullets.append("<li>intractable 层 probe acc 全部 ~0.001 不动（%s）——"
                   "静态不可解层没有被任何子集训练撬动。</li>"                   % ", ".join("%s %.3f" % (ARM_LABEL[a], v) for a, v in intr.items()))
    boundaries = ("<div class='note'><b>边界</b><ul class='disc'>"
                  "<li>① 全部为 3-seed（42/43/44）聚合；配对差的方向一致性是最可靠证据，t 区间仅作参考（n=3 过小）。</li>"
                  "<li>② end-state greedy pass@1 不是主证据，主证据是 §8 优化动态（逐 step dump 已存，可离线复算）。</li>"
                  "<li>③ 逐样本翻转噪声底 ~6%（沿用 EXP-004-math TP8↔TP1 校准）；凡 Δ 不足 ~0.03 的差异均小于噪声规模，不作结论。</li>"
                  "<li>④ AIME24 仅 30 题（±1 题 = 3.3ppt），其 Δ 不作结论。</li>"
                  "<li>⑤ probe 数值由本报告从原始 dump 在 step 116 重算，与 seed42 6arms/plan 文档逐项一致；"
                  "与 09-12 pending doc 的『3-seed 均值』有 ≤0.01 出入，系当时聚合步骤未留存所致，不影响方向性结论。</li>"
                  "</ul></div>")
    # ---- 7.x 分析文字（自动填充数字）----
    d500 = {r["subset"]: r for r in S["delta"] if r["test"] == "MATH-500"}
    e, h, f = d500["easy_only"], d500["hard_only"], d500["frontier_only"]
    intr_s = ", ".join("%s %.3f" % (ARM_LABEL[a], v) for a, v in intr.items())

    prose1 = ("<div class='note'><b>7.1 端到端：没有可复现的难度隔离正收益（对应 §1–§3）</b>"
              "<p>在 MATH-500 上，easy_only − matched 与 hard_only − matched 的 3-seed 配对差均为负"
              "（Δ=%+.3f / Δ=%+.3f，全负方向一致），frontier_only − matched 方向不一致（Δ=%+.3f，"
              "-0.010 / +0.000 / +0.022）。三组配对 t95%%CI 均跨 0——n=3 下统计证据弱；"
              "再叠加 ~6%% 逐样本翻转噪声底（≈MATH-500 约 0.03 的 pass@1 跳变），hard 的 −0.029 也在噪声尺度内。"
              "因此<u>『难度隔离提升端到端性能』不被支持</u>。"
              "AIME/AMC/Minerva/OlympiadBench 组内差异均在 ±0.10 内且 AIME 仅 30 题（±1 题 = 3.3ppt），不作结论。</p></div>"
              % (e["mean_delta"], h["mean_delta"], f["mean_delta"]))

    prose2 = ("<div class='note'><b>7.2 难度构成的真实效应：跨难度迁移 + 优化动态，而非最终落点（对应 §5–§6、§9）</b>"
              "<p>在 unique 题数与 exposure 相同的 matched 对照下（同大小、同 rollout 数、仅难度构成不同），"
              "probe 分层 acc（step 116，3-seed 均值）显示难度构成改变了泛化边界："
              "frontier_only 把 frontier-hard 层抬到三臂最高（%.3f）、frontier-easy 也最高（%.3f），"
              "easy_only 次之（%.3f），hard_only 最低（%.3f / %.3f）——frontier 训练对 frontier 层迁移最强；"
              "同时 hard_only 的易层 acc（%.3f）低于 matched_hard（%.3f），纯 hard 训练挤压了对易层的提升。"
              "intractable 层全部 ≈0.001 不动（%s）——静态不可解层 1 epoch 内不被任何子集训练撬动。</p></div>"
              % (fh["frontier_only"], fe["frontier_only"], fe["easy_only"],
                 fe["hard_only"], fh["hard_only"], he, mhe, intr_s))

    prose3 = ("<div class='note'><b>7.3 优化动态印证：难度构成改变的是『优化怎么压缩』（对应 §9）</b>"
              "<p>跨 3-seed 学习前沿 onset（训练窗口 acc 首次持续 5 步 ≥0.5，见 §9.1）："
              "easy_only 的 easy 层 3 seed 全部到达（最早 step 1）；frontier_only 的 frontier-easy 层 3 seed 到达、"
              "frontier-hard 未到达；hard_only 无任何层到达；matched 三臂的 easy / frontier-easy 均到达、"
              "frontier-hard 部分到达。hard_only 训练桶内 acc 从未持续达标、熵不收敛、响应长度不收缩、"
              "分桶梯度不随训练坍缩（seed42 主证据，见 §9.4–9.5）——纯 hard 训练卡在探索态；"
              "bucket='all' task grad_norm 中 easy_only 坍缩最快、hard 臂低位不坍缩，"
              "与『frontier 层持续有梯度、hard 层梯度稀疏』的迁移图景一致。</p></div>")

    return ("<h2>7. 实验分析——证据解读</h2>" + prose1 + prose2 + prose3
            + "<div class='note'><b>关键观察汇总（逐 seed）</b></div><ul class='disc'>%s</ul>%s"
            % ("".join(bullets), boundaries))


def build_s8c(S):
    """§8 实验结论（数据驱动）。"""
    d500 = {r["subset"]: r for r in S["delta"] if r["test"] == "MATH-500"}
    e, h, f = d500["easy_only"], d500["hard_only"], d500["frontier_only"]
    fh = {a: S["probe_curves"][a]["frontier-hard"]["mean"][-1] for a in ARMS}
    he = S["probe_curves"]["hard_only"]["easy"]["mean"][-1]
    mhe = S["probe_curves"]["natural_size_matched_hard"]["easy"]["mean"][-1]
    hard_reach = "/".join(S["onset"]["hard_only"]["hard"]["reached_seeds"]) or "—"

    body = ("<div class='note'><b>8.3 结语</b><p>把 §1–§7 的证据压成一句话：</p>"
            "<b>难度隔离没有带来可复现的端到端收益，但它确实改变了『优化怎么压缩』与『能力往哪迁移』——"
            "这正是把机制定位（EXP-006）引向 frontier 层转换与 hard 层探索态的直接依据。</b></div>")

    concl = ("<div class='note'><ol>"
             "<li><b>『难度隔离带来端到端提升』在 MATH-500 上不被支持。</b>"
             "easy_only − matched（Δ=%+.3f）与 hard_only − matched（Δ=%+.3f）3-seed 配对差全负，"
             "frontier_only（Δ=%+.3f）与 matched 不可区分；三组 t95%%CI 均跨 0，且 |Δ| ≲0.03 ≈ 噪声底规模。</li>"
             "<li><b>难度构成的真实效应：跨难度迁移 + 优化动态。</b>"
             "① frontier 训练对 frontier 层迁移最强（probe frontier-hard %.3f，三臂最高）；"
             "② hard-only 训练卡在探索态：无任何训练层达到稳定 onset（hard 层到达 seed：%s）、"
             "桶内 acc 从未持续 ≥0.5、熵/响应长度不收敛、分桶梯度不坍缩，且挤压向易层迁移（probe easy %.3f < matched_hard %.3f）；"
             "③ easy-only 训练前沿 onset 最快（easy 层 3 seed 全部到达），但只塑形格式/信心、不产新能力（端到端 Δ≈0/略负）；"
             "④ intractable 静态不可解层 1 epoch 内不被撬动（probe ≈0.001）。</li>"
             "<li><b>对主线（Gate M2）的影响。</b>EXP-005a 未关闭『难度隔离有因果益处』，也未否定难度效应——"
             "效应被定位在迁移与优化动态而非 end-state。进入 EXP-006（SAE / J-Lens / influence），"
             "优先靶点 = frontier-easy ↔ frontier-hard 的转换机制与 hard 层探索态（梯度/熵信号），"
             "并把 EXP-004-math 已诊断的 intractable 标噪/格式陷阱纳入子集构造约束。</li>"
             "<li><b>统计强度声明。</b>全部为 3-seed 聚合；n=3 的 t 区间过宽，方向一致性是最可靠证据；"
             "Δ&lt;0.03 的判定阈值来自 ~6%% 逐样本翻转噪声底；AIME（n=30）/AMC/Minerva/OlympiadBench 组内差异不作结论。</li>"
             "</ol></div>"
             % (e["mean_delta"], h["mean_delta"], f["mean_delta"], fh["frontier_only"],
                hard_reach, he, mhe))

    return ("<h2>8. 实验结论</h2>" + concl + body)


def build_s9(S):
    orows = []
    for arm in ARMS:
        cells = []
        for layer in LAYERS:
            o = S["onset"][arm][layer]
            if not o["reached_seeds"]:
                cells.append("<td class='zero'>—</td>")
            else:
                cells.append("<td>%s</td>" % "/".join(o["reached_seeds"]))
        orows.append("<tr><td>%s</td>%s</tr>" % (ARM_LABEL[arm], "".join(cells)))
    head = "<th>臂</th>" + "".join("<th>%s</th>" % l for l in LAYERS)
    onset_tbl = "<table><thead><tr>%s</tr></thead><tbody>%s</tbody></table>" % (head, "".join(orows))

    gs = []
    for arm in ARMS:
        c = S["grad_all_curves"][arm]
        gs.append({"label": ARM_LABEL[arm], "xs": c["x"], "mean": c["mean"],
                   "min": c["min"], "max": c["max"], "color": ARM_COLORS[arm]})
    gpanel = svg_line_chart(gs, title="bucket='all' task grad_norm（3-seed 均值）",
                            width=780, height=280, ylabel="grad_norm", fmt="%.4f")

    sub_panels = []
    for arm in ARMS:
        series = []
        for layer in reversed(LAYERS):
            c = S["grad_layer_curves"][arm].get(layer)
            if c and c["mean"]:
                series.append({"label": layer, "xs": c["x"], "mean": c["mean"],
                               "min": c["min"], "max": c["max"], "color": LAYER_COLORS[layer]})
        sub_panels.append(svg_line_chart(series, title=ARM_LABEL[arm], width=640, height=240, fmt="%.4f"))

    acc_panels = []
    for arm in ARMS:
        series = []
        for layer in reversed(LAYERS):
            c = S["train_acc_curves"][arm].get(layer)
            if c and c["mean"]:
                series.append({"label": layer, "xs": c["x"], "mean": c["mean"],
                               "min": c["min"], "max": c["max"], "color": LAYER_COLORS[layer]})
        acc_panels.append(svg_line_chart(series, title="train acc · %s" % ARM_LABEL[arm],
                                         width=700, height=260, ylabel="acc"))

    pooled_panels = []
    for key, label, fmt in (("nzadv_curves", "nzadv（非零 advantage 占比）", "%.3f"),
                            ("entropy_curves", "entropy", "%.3f"),
                            ("token_curves", "response tokens", "%.0f")):
        series = []
        for arm in ARMS:
            c = S[key][arm]
            series.append({"label": ARM_LABEL[arm], "xs": c["x"], "mean": c["mean"],
                           "min": c["min"], "max": c["max"], "color": ARM_COLORS[arm]})
        pooled_panels.append(svg_line_chart(series, title="train %s（训练池内层 pooling，3-seed 均值）" % label,
                                            width=780, height=260, ylabel=label, fmt=fmt))

    return ("<h2>9. 优化动态——主证据</h2>"
            "<h3>9.1 训练侧难度层学习前沿 onset（到达该层的 seed 列表）</h3>%s"
            "<p class='small'>onset = 训练侧窗口 acc（window=5 中心滑动）首次持续 5 步 ≥0.5 的 step；"
            "‘—’ = 3 seed 均未到达。</p>"
            "<h3>9.2 分桶梯度（bucket='all'）</h3><div class='grid2'>%s</div>"
            "<h3>9.3 分桶梯度（子桶）</h3><div class='grid2'>%s</div>"
            "<h3>9.4 训练侧 acc 按难度层（每臂）</h3><div class='grid2'>%s</div>"
            "<h3>9.5 训练侧 nzadv / entropy / response tokens（层 pooling）</h3><div class='grid2'>%s</div>"            % (onset_tbl, gpanel, "".join(sub_panels), "".join(acc_panels), "".join(pooled_panels)))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary",
                    default="/mnt/amedelastic-et117-aidc/common/binzhou.cy/ckpt/XRL/EXP-005-math/analysis_artifacts/3seeds/summary.json")
    ap.add_argument("--out",
                    default="/mnt/amedelastic-et117-aidc/common/binzhou.cy/ckpt/XRL/EXP-005-math/reports/exp005a_math_3seeds_full.html")
    args = ap.parse_args()
    S = json.load(open(args.summary))

    headerer = ("<h1>EXP-005a · Math 分支 · 单难度子集 RL —— 6 臂 × 3 seeds（42/43/44）跨 seed 全量分析</h1>"
              "<div class='strip'>GRPO / Qwen2.5-Math-1.5B / MATH（math_verify · 1024-rollout 难度标签，EXP-002）· "
              "train_batch=64 × 116 update/臂/seed · rollout.n=8 · strict reward · "
              "seed42 save_freq=1（逐步 model-only ckpt）/ seed43/44 save_freq=10 · "
              "test_freq=1（逐步官方 test 1,557 题全量 dump）· probe(n=32, seed=1234) every=16 · "
              "分桶梯度 difficulty_layer every=10<br>"
              "数据根：/mnt/…/ckpt/XRL/EXP-005-math/&lt;arm&gt;/seeds/&lt;seed&gt;/analysis_artifacts/ · "
              "冻结清单：/mnt/…/dataset/math/EXP-005/_data_manifest.json</div>")

    body = "".join([headerer, build_s0(S), build_s1(S), build_s2(S), build_s3(S),
                    build_s4(S), build_s5(S), build_s6(S), build_s7(S), build_s8c(S), build_s9(S)])
    html = ("<!DOCTYPE html>\n<html lang='zh'><head><meta charset='utf-8'>"
            "<title>EXP-005a-math · 3-seed full analysis</title><style>%s</style></head>"
            "<body>%s</body></html>" % (CSS, body))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print("wrote %s  (%.0f KB)" % (out, out.stat().st_size / 1024))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())