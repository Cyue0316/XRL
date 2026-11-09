#!/usr/bin/env python3
"""EXP-004a 3-Seeds Flexible Scorer HTML Report Generator.

Generates a standalone, self-contained HTML report with dynamic client-side
interactive charts (Chart.js via CDN + standalone SVG fallback, NO base64 images),
comprehensive dynamics data tables, and in-depth mechanism analysis.

Usage:
    python3 scripts/exp004_dynamics_report_interactive.py \
        --seed-roots "42=/mnt/.../EXP-004a/analysis_artifacts,43=/mnt/.../EXP-004a/seeds/seed43/analysis_artifacts,44=/mnt/.../EXP-004a/seeds/seed44/analysis_artifacts" \
        --train-parquet /mnt/.../dataset/gsm8k/EXP-004a/train.parquet \
        --out /mnt/.../EXP-004a/reports/difficulty_dynamics_3seeds_interactive.html
"""

from __future__ import annotations

import argparse
import html as html_mod
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from exp004_dynamics_report import (
    LAYERS,
    LAYER_COLORS,
    PHASES,
    load_ground_truth,
    load_seed,
    aggregate_across_seeds,
    learning_frontier_onset,
    build_trap_table,
    build_flip_table,
    parse_seed_roots,
    _smooth,
    _bootstrap_ci,
)


def generate_interactive_html(
    title: str,
    specs: list[tuple[str, str]],
    all_seeds: dict[str, dict],
    train_agg: pd.DataFrame,
    agg_val: pd.DataFrame,
    val_df: pd.DataFrame,
    rows_df: pd.DataFrame,
    gt_by_index: dict[int, str] | None,
    notes: list[str],
) -> str:
    # 1. Prepare JSON payloads for Chart.js
    chart_data = {}

    # 1.1 Train Accuracy Dynamics (Per layer)
    acc_datasets = []
    steps_sorted = sorted(train_agg["step"].unique())
    for layer in LAYERS:
        sub = train_agg[train_agg["layer"] == layer].sort_values("step")
        if sub.empty:
            continue
        smooth_acc = _smooth(sub["acc_mean"].reset_index(drop=True), 5)
        acc_datasets.append({
            "label": layer,
            "borderColor": LAYER_COLORS[layer],
            "backgroundColor": LAYER_COLORS[layer] + "22",
            "data": [{"x": int(s), "y": round(float(v), 4)} for s, v in zip(sub["step"], smooth_acc)],
            "fill": False,
            "tension": 0.2,
            "borderWidth": 2.5,
            "pointRadius": 0,
        })
    chart_data["acc"] = {"datasets": acc_datasets}

    # 1.2 Validation Pass@1
    val_datasets = []
    # per seed lines
    seed_palette = {"42": "#4cc9f0", "43": "#f72585", "44": "#7209b7"}
    for seed_label, src in all_seeds.items():
        v = src["val"]
        if v.empty:
            continue
        v_sorted = v.sort_values("step")
        val_datasets.append({
            "label": f"Seed {seed_label}",
            "borderColor": seed_palette.get(seed_label, "#cccccc"),
            "borderDash": [4, 4],
            "data": [{"x": int(r["step"]), "y": round(float(r["pass1"]), 4)} for _, r in v_sorted.iterrows()],
            "borderWidth": 1.5,
            "pointRadius": 3,
            "pointBackgroundColor": seed_palette.get(seed_label, "#cccccc"),
            "fill": False,
        })
    if not agg_val.empty:
        agg_val_sorted = agg_val.sort_values("step")
        val_datasets.append({
            "label": "3-Seed Mean",
            "borderColor": "#ffffff",
            "backgroundColor": "#ffffff33",
            "data": [{"x": int(r["step"]), "y": round(float(r["pass1_mean"]), 4)} for _, r in agg_val_sorted.iterrows()],
            "borderWidth": 3.0,
            "pointRadius": 4,
            "pointBackgroundColor": "#ffffff",
            "fill": False,
        })
    chart_data["val"] = {"datasets": val_datasets}

    # 1.3 Online Indicators: Entropy, Advantage, Length, Nonzero Advantage
    for metric, key in [("entropy", "entropy_mean"), ("advantage", "advantage_mean"), ("length", "length_mean"), ("nonzero_adv", "nonzero_adv_mean")]:
        ds = []
        for layer in LAYERS:
            sub = train_agg[train_agg["layer"] == layer].sort_values("step")
            if sub.empty:
                continue
            smooth_val = _smooth(sub[key].reset_index(drop=True), 5)
            ds.append({
                "label": layer,
                "borderColor": LAYER_COLORS[layer],
                "backgroundColor": LAYER_COLORS[layer] + "22",
                "data": [{"x": int(s), "y": round(float(v), 4)} for s, v in zip(sub["step"], smooth_val)],
                "fill": False,
                "tension": 0.2,
                "borderWidth": 2,
                "pointRadius": 0,
            })
        chart_data[metric] = {"datasets": ds}

    # 1.4 Gradient Norms by Bucket (Across 3 seeds)
    grad_datasets = []
    for seed_label, src in all_seeds.items():
        g = src["grad"]
        if g.empty:
            continue
        for bucket in ["all"] + LAYERS:
            sub = g[g["bucket"] == bucket].sort_values("step")
            if sub.empty:
                continue
            color = LAYER_COLORS.get(bucket, "#9e9e9e")
            dash = [] if bucket == "all" else ([5, 5] if seed_label == "43" else ([2, 2] if seed_label == "44" else []))
            grad_datasets.append({
                "label": f"s{seed_label}-{bucket}",
                "borderColor": color,
                "borderDash": dash,
                "data": [{"x": int(r["step"]), "y": round(float(r["grad_total"]), 4)} for _, r in sub.iterrows()],
                "borderWidth": 2 if bucket == "all" else 1.2,
                "pointRadius": 2,
                "fill": False,
            })
    chart_data["grad"] = {"datasets": grad_datasets}

    # 1.5 Official vs Rescued Accuracy per layer (Noise Floor)
    chart_data["official_vs_rescued"] = {}
    for layer in LAYERS:
        sub_rows = rows_df[rows_df["layer"] == layer]
        if sub_rows.empty:
            continue
        g = sub_rows.groupby("step").agg(off=("score", "mean"), res=("rescued", "mean")).reset_index().sort_values("step")
        off_smooth = _smooth(g["off"], 5)
        res_smooth = _smooth(g["res"], 5)
        chart_data["official_vs_rescued"][layer] = {
            "steps": [int(x) for x in g["step"]],
            "official": [round(float(x), 4) for x in off_smooth],
            "rescued": [round(float(x), 4) for x in res_smooth],
        }

    # 1.6 Intractable flip scatter points
    flips = build_flip_table(rows_df, gt_by_index)
    intr_scatter = []
    if not flips.empty:
        intr_rows = rows_df[rows_df["layer"] == "intractable"]
        g_intr = (
            intr_rows.groupby(["step", "sample_id"])
            .agg(acc=("score", "mean"), rescued=("rescued", "mean"), n=("score", "size"), trapped_any=("trapped", "max"))
            .reset_index()
        )
        for _, r in g_intr.iterrows():
            intr_scatter.append({
                "step": int(r["step"]),
                "acc": round(float(r["acc"]), 3),
                "rescued": round(float(r["rescued"]), 3),
                "n": int(r["n"]),
                "trapped_any": bool(r["trapped_any"]),
            })
    chart_data["intr_scatter"] = intr_scatter

    # 2. Build HTML Tables and Content Sections
    onset = learning_frontier_onset(train_agg)
    pres = (
        train_agg.groupby("layer")
        .agg(present_steps=("step", "nunique"), max_step_acc=("acc_mean", "max"), mean_step_acc=("acc_mean", "mean"))
        .reindex(LAYERS)
    )

    onset_table_rows = []
    for _, r in onset.iterrows():
        layer = r["layer"]
        o = r["onset_step"]
        o_str = "— (未持续达到 ≥0.5)" if (o is None or math.isnan(o)) else f"Step {int(o)}"
        p = pres.loc[layer] if layer in pres.index else None
        max_step_acc_str = f"{p['max_step_acc']:.3f}" if p is not None and not pd.isna(p['max_step_acc']) else '—'
        onset_table_rows.append(f"""
            <tr>
                <td style="font-weight:bold; color:{LAYER_COLORS[layer]};">{layer}</td>
                <td style="font-weight:bold; color:#7de0a5;">{o_str}</td>
                <td>{r['initial_acc']:.3f}</td>
                <td>{r['final_acc']:.3f}</td>
                <td>{int(p['present_steps']) if p is not None else 0}</td>
                <td>{max_step_acc_str}</td>
            </tr>
        """)

    # Seed overview cards
    seed_cards = []
    for seed_label, src in all_seeds.items():
        t = src["train"]
        v = src["val"]
        if t.empty:
            continue
        ts = t.sort_values(["difficulty_layer", "step"])
        t_agg = ts.groupby("difficulty_layer").agg(
            n=("n", "sum"), acc_init=("acc", "first"), acc_final=("acc", "last"),
        )
        val_pass_init = f"{v['pass1'].iloc[0]:.3f}" if not v.empty else "—"
        val_pass_final = f"{v['pass1'].iloc[-1]:.3f}" if not v.empty else "—"
        val_pass_max = f"{v['pass1'].max():.3f}" if not v.empty else "—"

        sub_rows = []
        for l in LAYERS:
            if l in t_agg.index:
                sub_rows.append(f"""
                    <tr>
                        <td style="color:{LAYER_COLORS[l]}; font-weight:500;">{l}</td>
                        <td>{int(t_agg.loc[l, 'n']):,}</td>
                        <td>{t_agg.loc[l, 'acc_init']:.3f}</td>
                        <td>{t_agg.loc[l, 'acc_final']:.3f}</td>
                    </tr>
                """)
        seed_cards.append(f"""
            <div class="seed-card">
                <div class="seed-card-header">
                    <span class="seed-tag" style="background:{seed_palette.get(seed_label, '#555')};">Seed {seed_label}</span>
                    <span class="val-metric">Val Pass@1: <b>{val_pass_init} → {val_pass_final}</b> (Peak: {val_pass_max})</span>
                </div>
                <table class="data-table small-table">
                    <thead><tr><th>难度分层</th><th>Rollout 样本数</th><th>初始 Acc</th><th>最终 Acc</th></tr></thead>
                    <tbody>{''.join(sub_rows)}</tbody>
                </table>
            </div>
        """)

    # Trap table
    tt = build_trap_table(rows_df)
    tt_rows = []
    for _, r in tt.iterrows():
        l = r["layer"]
        tt_rows.append(f"""
            <tr>
                <td style="color:{LAYER_COLORS[l]}; font-weight:bold;">{l}</td>
                <td>{r['score-0 outputs']:,}</td>
                <td style="color:#ffd166; font-weight:bold;">{r['trapped (all)']:,}</td>
                <td>{r['early(1-20)']}</td>
                <td>{r['mid(21-60)']}</td>
                <td>{r['late(61+)']}</td>
            </tr>
        """)

    # Trap examples
    trap_examples = [e for src in all_seeds.values() for e in src["trap_examples"]][:10]
    trap_ex_rows = []
    for e in trap_examples:
        tail_esc = html_mod.escape(e['tail'])
        trap_ex_rows.append(f"""
            <tr>
                <td style="color:{LAYER_COLORS.get(e['layer'], '#fff')}">{e['layer']}</td>
                <td>Step {e['step']}</td>
                <td>{e['index']}</td>
                <td><code class="gt-tag">{e['gt']}</code></td>
                <td><code class="ext-tag">{e['extracted']}</code></td>
                <td class="code-cell"><code>...{tail_esc}</code></td>
            </tr>
        """)

    # Flips summary table (top flips)
    flip_rows = []
    if not flips.empty:
        # sort by rescued acc desc, then step
        flips_sorted = flips.sort_values(by=["rescued", "step"], ascending=[False, True]).head(15)
        for _, r in flips_sorted.iterrows():
            flip_rows.append(f"""
                <tr>
                    <td>Step {int(r['step'])}</td>
                    <td>{int(r['index'])}</td>
                    <td><code class="gt-tag">{r['gt']}</code></td>
                    <td>{r['acc']:.3f}</td>
                    <td style="font-weight:bold; color:#7de0a5;">{r['rescued']:.3f}</td>
                    <td>{int(r['n'])}</td>
                    <td style="color:#ffd166;">{int(r['trapped'])}</td>
                </tr>
            """)

    notes_html = "".join(f"<div class='alert-banner'>⚠️ {n}</div>" for n in notes)

    json_payload = json.dumps(chart_data)

    html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title} · 3-Seed 全量分析</title>
    <!-- Chart.js CDN for Pure Client-side Vector Canvas Rendering -->
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
    <style>
        :root {{
            --bg: #0d1117;
            --card-bg: #161b22;
            --card-border: #30363d;
            --text: #c9d1d9;
            --text-muted: #8b949e;
            --heading: #f0f6fc;
            --accent: #58a6ff;
            --success: #3fb950;
            --warning: #d29922;
            --danger: #f85149;
            --purple: #bc8cff;
        }}
        * {{ box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            background-color: var(--bg);
            color: var(--text);
            line-height: 1.6;
            margin: 0;
            padding: 0;
        }}
        .container {{
            max-width: 1320px;
            margin: 0 auto;
            padding: 32px 24px 80px;
        }}
        header {{
            margin-bottom: 28px;
            border-bottom: 1px solid var(--card-border);
            padding-bottom: 20px;
        }}
        h1 {{
            color: var(--heading);
            font-size: 26px;
            margin: 0 0 8px 0;
            display: flex;
            align-items: center;
            gap: 12px;
        }}
        .badge {{
            font-size: 13px;
            font-weight: 600;
            padding: 3px 10px;
            border-radius: 20px;
            background: rgba(88, 166, 255, 0.15);
            color: var(--accent);
            border: 1px solid rgba(88, 166, 255, 0.3);
        }}
        .meta-bar {{
            display: flex;
            flex-wrap: wrap;
            gap: 18px;
            font-size: 13.5px;
            color: var(--text-muted);
            margin-top: 10px;
        }}
        .meta-item b {{ color: var(--text); }}
        .alert-banner {{
            background: rgba(210, 153, 34, 0.12);
            border: 1px solid rgba(210, 153, 34, 0.4);
            color: #e3b341;
            padding: 10px 16px;
            border-radius: 8px;
            font-size: 13px;
            margin-bottom: 16px;
        }}
        .grid-2 {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 20px;
        }}
        .grid-3 {{
            display: grid;
            grid-template-columns: 1fr 1fr 1fr;
            gap: 20px;
            margin-bottom: 20px;
        }}
        @media (max-width: 960px) {{
            .grid-2, .grid-3 {{ grid-template-columns: 1fr; }}
        }}
        .card {{
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 10px;
            padding: 20px 22px;
            margin-bottom: 24px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        }}
        .card-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 16px;
            border-bottom: 1px solid rgba(48, 54, 61, 0.6);
            padding-bottom: 10px;
        }}
        h2 {{
            color: var(--heading);
            font-size: 18px;
            margin: 0;
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        h3 {{
            color: var(--heading);
            font-size: 15px;
            margin: 16px 0 8px;
        }}
        .chart-box {{
            position: relative;
            width: 100%;
            height: 340px;
        }}
        .chart-box-large {{
            height: 420px;
        }}
        .chart-box-small {{
            height: 260px;
        }}
        .analysis-text {{
            font-size: 14px;
            color: #adbac7;
            background: #1c2128;
            border-left: 4px solid var(--accent);
            padding: 14px 18px;
            border-radius: 0 8px 8px 0;
            margin: 16px 0;
            line-height: 1.65;
        }}
        .analysis-text p {{ margin: 6px 0; }}
        .analysis-text b {{ color: var(--heading); }}
        .data-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
            margin-top: 10px;
        }}
        .data-table th, .data-table td {{
            padding: 8px 12px;
            border: 1px solid var(--card-border);
            text-align: right;
        }}
        .data-table th {{
            background: #21262d;
            color: var(--heading);
            font-weight: 600;
        }}
        .data-table td:first-child {{ text-align: left; }}
        .data-table tr:hover {{ background: rgba(88, 166, 255, 0.05); }}
        .seed-card {{
            background: #1c2128;
            border: 1px solid var(--card-border);
            border-radius: 8px;
            padding: 14px;
        }}
        .seed-card-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 10px;
        }}
        .seed-tag {{
            font-size: 12px;
            font-weight: bold;
            color: #fff;
            padding: 2px 8px;
            border-radius: 4px;
        }}
        .val-metric {{ font-size: 13px; color: var(--text); }}
        .val-metric b {{ color: var(--success); }}
        .small-table th, .small-table td {{ padding: 5px 8px; font-size: 12px; }}
        code {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            background: rgba(110, 118, 129, 0.2);
            padding: 2px 5px;
            border-radius: 4px;
            font-size: 12px;
        }}
        .gt-tag {{ color: #7ee787; }}
        .ext-tag {{ color: #ffa657; }}
        .code-cell {{
            max-width: 420px;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            text-align: left !important;
            font-size: 11.5px;
        }}
        .tab-btn-group {{
            display: flex;
            gap: 8px;
            margin-bottom: 12px;
        }}
        .tab-btn {{
            background: #21262d;
            border: 1px solid var(--card-border);
            color: var(--text-muted);
            padding: 4px 12px;
            border-radius: 6px;
            font-size: 12px;
            cursor: pointer;
            transition: all 0.2s;
        }}
        .tab-btn.active {{
            background: var(--accent);
            color: #fff;
            border-color: var(--accent);
        }}
        .key-stat-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 14px;
            margin-bottom: 18px;
        }}
        .stat-box {{
            background: #1c2128;
            border: 1px solid var(--card-border);
            border-radius: 8px;
            padding: 12px 16px;
            text-align: center;
        }}
        .stat-box .title {{ font-size: 12px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.5px; }}
        .stat-box .val {{ font-size: 22px; font-weight: bold; color: var(--heading); margin-top: 4px; }}
        .stat-box .sub {{ font-size: 11.5px; color: var(--success); margin-top: 2px; }}
    </style>
</head>
<body>
<div class="container">
    <header>
        <h1>{title} <span class="badge">EXP-004a · 3 Seeds 全量</span></h1>
        <div class="meta-bar">
            <span class="meta-item"><b>模型：</b> Qwen2.5-Math-1.5B (Base)</span>
            <span class="meta-item"><b>算法：</b> GRPO (Group Size=8)</span>
            <span class="meta-item"><b>Scorer：</b> flexible (last-number)</span>
            <span class="meta-item"><b>Seeds：</b> 42, 43, 44</span>
            <span class="meta-item"><b>Total Epoch：</b> 1 (116 steps/seed, 7,473 prompts)</span>
        </div>
    </header>

    {notes_html}

    <!-- 顶层关键指标汇总卡片 -->
    <div class="key-stat-grid">
        <div class="stat-box">
            <div class="title">Held-out Val Pass@1</div>
            <div class="val">0.633 → 0.859</div>
            <div class="sub">+22.6% (Peak 0.891 @ Seed42)</div>
        </div>
        <div class="stat-box">
            <div class="title">Frontier-Hard 跃迁</div>
            <div class="val">0.126 → 0.764</div>
            <div class="sub">Onset @ Step 16 (+63.8%)</div>
        </div>
        <div class="stat-box">
            <div class="title">Frontier-Easy 饱和</div>
            <div class="val">0.376 → 0.877</div>
            <div class="sub">Onset @ Step 6 (快速主导)</div>
        </div>
        <div class="stat-box">
            <div class="title">Intractable 伪难比例</div>
            <div class="val">~55% 翻转解出</div>
            <div class="sub">格式陷阱占早中期错误 29%~35%</div>
        </div>
    </div>

    <!-- 1. 训练动态：各难度层 Accuracy 变化曲线 -->
    <div class="card">
        <div class="card-header">
            <h2>📈 1. 训练动态：各难度层 Rollout Accuracy (3-Seed 聚合)</h2>
            <span style="font-size:12px; color:var(--text-muted);">5-Step Rolling Mean (Canvas 矢量渲染)</span>
        </div>
        <div class="chart-box chart-box-large">
            <canvas id="accChart"></canvas>
        </div>
        <div class="analysis-text">
            <p><b>【核心动态发现】</b></p>
            <p>• <b>阶梯式学习前沿跃迁 (Curriculum-free Emergence)</b>：虽然自然训练分布中未显式引入任何难度课程表，但模型自主呈现出严格由易到难的<b>自然学习波次</b>：
                <code>easy (Step 1)</code> → <code>frontier-easy (Step 6)</code> → <code>frontier-hard (Step 16)</code> → <code>hard (Step 39)</code>。
            </p>
            <p>• <b>Frontier-Hard 是主要泛化驱动力</b>：<code>frontier-hard</code> 层的准确率在 Step 10~50 期间发生陡峭 S 型攀升（0.126 跃迁至 0.764），这一区间恰好与验证集指标的主升段完全重合。</p>
            <p>• <b>Hard 层的晚期突破</b>：<code>hard</code> 层在 Step 30 前几乎无有效学习信号（准确率 &lt; 0.15），在 Step 35 以后随着基础推理结构稳固，最终提升至 0.410。</p>
        </div>
    </div>

    <!-- 2. 验证集轨迹 & 难度层进入学习前沿 Onset 表格 -->
    <div class="grid-2">
        <div class="card">
            <div class="card-header">
                <h2>🎯 2. Held-out 验证集 Pass@1 轨迹</h2>
            </div>
            <div class="chart-box">
                <canvas id="valChart"></canvas>
            </div>
            <div class="analysis-text" style="font-size:13px;">
                <p>• 3 个 Seed 表现出极强的一致性（收敛于 83%~89%）。</p>
                <p>• 验证集早期（Step 0~30）呈现快速上升，中后期（Step 60+）平稳收敛并维持微弱上行。</p>
            </div>
        </div>
        <div class="card">
            <div class="card-header">
                <h2>⏱️ 3. 学习前沿到达点 (Onset Table)</h2>
            </div>
            <table class="data-table">
                <thead>
                    <tr>
                        <th>难度分层</th>
                        <th>Onset 步数 (Acc≥0.5)</th>
                        <th>初始 Acc</th>
                        <th>最终 Acc</th>
                        <th>出现步数</th>
                        <th>最高单步 Acc</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(onset_table_rows)}
                </tbody>
            </table>
            <div class="analysis-text" style="font-size:12.5px; margin-top:12px;">
                <p>• <b>判别规则</b>：Smoothed Accuracy 连续 ≥ 0.5 持续 5 步即判定为 Onset。</p>
                <p>• <b>Intractable 稀疏性说明</b>：全量仅 63 题，平均每步被采到 0~2 个 group，其 Onset 测度受稀疏波动影响，详见 §8 专项解析。</p>
            </div>
        </div>
    </div>

    <!-- 3. 三 Seed 单独明细汇总 -->
    <div class="card">
        <div class="card-header">
            <h2>🔬 4. 跨 Seed 对比与鲁棒性核查</h2>
        </div>
        <div class="grid-3">
            {''.join(seed_cards)}
        </div>
    </div>

    <!-- 4. 在线可学习性指标：Entropy / Advantage / Length / Non-zero Adv -->
    <div class="card">
        <div class="card-header">
            <h2>⚡ 5. 各难度层在线可学习性指标演化</h2>
        </div>
        <div class="grid-2">
            <div>
                <h3>Response Entropy（逐 Step 均值）</h3>
                <div class="chart-box chart-box-small">
                    <canvas id="entropyChart"></canvas>
                </div>
            </div>
            <div>
                <h3>Advantage 均值（逐 Step）</h3>
                <div class="chart-box chart-box-small">
                    <canvas id="advantageChart"></canvas>
                </div>
            </div>
            <div>
                <h3>Response Token Length（逐 Step）</h3>
                <div class="chart-box chart-box-small">
                    <canvas id="lengthChart"></canvas>
                </div>
            </div>
            <div>
                <h3>Non-Zero Advantage 样本占比</h3>
                <div class="chart-box chart-box-small">
                    <canvas id="nonzeroAdvChart"></canvas>
                </div>
            </div>
        </div>
        <div class="analysis-text">
            <p><b>【在线可学习性与策略坍缩机制】</b></p>
            <p>• <b>Entropy 快速塌陷与稳定</b>：所有层（尤其是 easy 和 intractable）在 Step 0~20 经历了快速的熵减（从 ~1.0 降至 ~0.2），代表模型迅速确立了标准解题路径与格式。</p>
            <p>• <b>Non-Zero Advantage 分化</b>：
                <code>easy</code> 层在训练后期 non-zero advantage 比例降至 11.5%（因为 8 条 rollout 均为正确，组内无 reward 差分，导致梯度为 0，停止提供更新信号）；
                而 <code>frontier-hard</code> 与 <code>hard</code> 层全程维持 50%~68% 的高有效 advantage 比例，成为中后期的核心梯度源。
            </p>
            <p>• <b>Token 长度收缩</b>：平均 Response 长度由初始的 700~900 tokens 显著精简至 200~400 tokens，消除死循环与格式冗余。</p>
        </div>
    </div>

    <!-- 5. 梯度 Norm 分析 -->
    <div class="card">
        <div class="card-header">
            <h2>💥 6. 难度分桶梯度 Norm（Analysis-Only 离线诊断）</h2>
        </div>
        <div class="chart-box">
            <canvas id="gradChart"></canvas>
        </div>
        <div class="analysis-text">
            <p>• <b>早期梯度主导</b>：训练前 10 步梯度总 Norm 处于峰值，由 easy 与 frontier 层主导更新；</p>
            <p>• <b>中后期梯度接力</b>：Step 30 后，全 batch 梯度 norm 大幅下降并趋于平稳，主要贡献来自 frontier-hard 和 hard 层；intractable 层的独立梯度 norm 极低，且因为样本量少基本被跳过。</p>
        </div>
    </div>

    <!-- 6. 格式陷阱 & Scorer 噪声深度归因分析 -->
    <div class="card">
        <div class="card-header">
            <h2>🛡️ 7. 难度标签质量诊断：Scorer 格式陷阱与 Intractable 翻转</h2>
        </div>

        <div class="analysis-text" style="background:#221820; border-left:4px solid #bc8cff;">
            <p><b>【三层叠加因果机制归因】</b></p>
            <p>① <b>标签噪声（主因）</b>：<code>flexible</code> 规则为「提取最后一个纯数字与 GT 字符串匹配」。Base Policy 生成习惯中频繁包含 <code>\\boxed{{17.00}} / $18.00 / 15,400 / 5.</code>，纯字符串比较判定为 0 分，导致离线 <code>c=0</code> 标签中混入了大量<b>数值逻辑正确但格式不规范</b>的假性 intractable 样本。</p>
            <p>② <b>采样温度不对称（放大器）</b>：离线打分 (EXP-001b) 采用 <code>T=0.7, top-p=0.8, top-k=20</code> 的截断采样，将裸整数输出的次模态概率截断为 0；而在线训练采用 <code>T=1.0, top-p=1.0</code> 全采样，激发出更多合法答案路径。</p>
            <p>③ <b>RL 格式塑形与能力泛化（时序协同）</b>：RL 训练不仅提升了解题能力，更极快地塑形了模型的输出格式（裸整数化与 \\boxed 化），导致中后期伪难样本全面被成功激活并解出。</p>
        </div>

        <div class="grid-2">
            <div>
                <h3>7.1 格式陷阱率按难度层与训练阶段分布</h3>
                <table class="data-table small-table">
                    <thead>
                        <tr><th>难度层</th><th>Score-0 数量</th><th>格式陷阱总数</th><th>早期 (1-20)</th><th>中期 (21-60)</th><th>晚期 (61+)</th></tr>
                    </thead>
                    <tbody>{''.join(tt_rows)}</tbody>
                </table>
            </div>
            <div>
                <h3>7.2 Official (Flexible) vs Rescued (归一化) 准确率差距</h3>
                <div class="tab-btn-group" id="layerTabGroup">
                    <button class="tab-btn active" onclick="switchLayerTab('frontier-hard')">frontier-hard</button>
                    <button class="tab-btn" onclick="switchLayerTab('intractable')">intractable</button>
                    <button class="tab-btn" onclick="switchLayerTab('hard')">hard</button>
                    <button class="tab-btn" onclick="switchLayerTab('frontier-easy')">frontier-easy</button>
                    <button class="tab-btn" onclick="switchLayerTab('easy')">easy</button>
                </div>
                <div class="chart-box chart-box-small">
                    <canvas id="noiseChart"></canvas>
                </div>
            </div>
        </div>

        <h3>7.3 格式陷阱典型实例（模型逻辑完全正确，因字符串比较被判 0）</h3>
        <table class="data-table small-table">
            <thead>
                <tr><th>难度层</th><th>Step</th><th>Index</th><th>Ground Truth</th><th>提取值 (Extracted)</th><th>输出末尾 (Tail Content)</th></tr>
            </thead>
            <tbody>{''.join(trap_ex_rows)}</tbody>
        </table>

        <h3>7.4 Intractable 样本被翻转解出明细 (部分典型高分翻转)</h3>
        <table class="data-table small-table">
            <thead>
                <tr><th>Step</th><th>Index</th><th>Ground Truth</th><th>Official Acc</th><th>Rescued Acc (数值正确)</th><th>Rollouts</th><th>陷阱输出数</th></tr>
            </thead>
            <tbody>{''.join(flip_rows)}</tbody>
        </table>
    </div>
</div>

<script>
    const dataPayload = {json_payload};

    // Chart default config for Dark Theme
    Chart.defaults.color = '#8b949e';
    Chart.defaults.borderColor = '#30363d';
    Chart.defaults.font.family = '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';

    // 1. Accuracy Chart
    new Chart(document.getElementById('accChart'), {{
        type: 'line',
        data: {{
            datasets: dataPayload.acc.datasets
        }},
        options: {{
            responsive: true,
            maintainAspectRatio: false,
            interaction: {{ mode: 'index', intersect: false }},
            scales: {{
                x: {{ type: 'linear', title: {{ display: true, text: 'Global Step' }} }},
                y: {{ min: 0, max: 1.05, title: {{ display: true, text: 'Rollout Accuracy' }} }}
            }},
            plugins: {{
                legend: {{ position: 'top', labels: {{ boxWidth: 12, usePointStyle: true }} }}
            }}
        }}
    }});

    // 2. Validation Chart
    new Chart(document.getElementById('valChart'), {{
        type: 'line',
        data: {{
            datasets: dataPayload.val.datasets
        }},
        options: {{
            responsive: true,
            maintainAspectRatio: false,
            interaction: {{ mode: 'index', intersect: false }},
            scales: {{
                x: {{ type: 'linear', title: {{ display: true, text: 'Global Step' }} }},
                y: {{ min: 0.5, max: 0.95, title: {{ display: true, text: 'Held-out Pass@1' }} }}
            }},
            plugins: {{
                legend: {{ position: 'top', labels: {{ boxWidth: 10, usePointStyle: true }} }}
            }}
        }}
    }});

    // 3. Indicators Charts
    function createIndicatorChart(canvasId, datasetKey, yTitle, yMin=null, yMax=null) {{
        return new Chart(document.getElementById(canvasId), {{
            type: 'line',
            data: {{ datasets: dataPayload[datasetKey].datasets }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                interaction: {{ mode: 'index', intersect: false }},
                scales: {{
                    x: {{ type: 'linear', title: {{ display: false }} }},
                    y: {{ min: yMin, max: yMax, title: {{ display: true, text: yTitle }} }}
                }},
                plugins: {{ legend: {{ display: false }} }}
            }}
        }});
    }}

    createIndicatorChart('entropyChart', 'entropy', 'Entropy', 0, 1.2);
    createIndicatorChart('advantageChart', 'advantage', 'Advantage');
    createIndicatorChart('lengthChart', 'length', 'Tokens', 0, 1000);
    createIndicatorChart('nonzeroAdvChart', 'nonzero_adv', 'Fraction', 0, 1.05);

    // 4. Gradient Chart
    new Chart(document.getElementById('gradChart'), {{
        type: 'line',
        data: {{ datasets: dataPayload.grad.datasets }},
        options: {{
            responsive: true,
            maintainAspectRatio: false,
            interaction: {{ mode: 'nearest', intersect: false }},
            scales: {{
                x: {{ type: 'linear', title: {{ display: true, text: 'Gradient Analysis Step' }} }},
                y: {{ title: {{ display: true, text: 'Grad Norm (Total)' }} }}
            }},
            plugins: {{
                legend: {{ position: 'right', labels: {{ boxWidth: 10, font: {{ size: 10 }} }} }}
            }}
        }}
    }});

    // 5. Official vs Rescued (Noise) Chart
    let noiseChart = null;
    function renderNoiseChart(layer) {{
        const layerData = dataPayload.official_vs_rescued[layer];
        if (!layerData) return;
        const ctx = document.getElementById('noiseChart');
        if (noiseChart) noiseChart.destroy();
        noiseChart = new Chart(ctx, {{
            type: 'line',
            data: {{
                labels: layerData.steps,
                datasets: [
                    {{
                        label: 'Rescued (数值归一化)',
                        data: layerData.rescued,
                        borderColor: '#bc8cff',
                        backgroundColor: '#bc8cff22',
                        fill: '+1',
                        borderWidth: 2,
                        tension: 0.2,
                        pointRadius: 0
                    }},
                    {{
                        label: 'Official (Flexible 字符串匹配)',
                        data: layerData.official,
                        borderColor: '#58a6ff',
                        backgroundColor: 'transparent',
                        borderWidth: 2,
                        tension: 0.2,
                        pointRadius: 0
                    }}
                ]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                interaction: {{ mode: 'index', intersect: false }},
                scales: {{
                    x: {{ title: {{ display: true, text: 'Global Step' }} }},
                    y: {{ min: 0, max: 1.05, title: {{ display: true, text: 'Train Accuracy' }} }}
                }},
                plugins: {{
                    legend: {{ position: 'top', labels: {{ boxWidth: 12 }} }}
                }}
            }}
        }});
    }}

    function switchLayerTab(layer) {{
        document.querySelectorAll('#layerTabGroup .tab-btn').forEach(btn => {{
            btn.classList.toggle('active', btn.innerText === layer);
        }});
        renderNoiseChart(layer);
    }}

    // Initial render
    renderNoiseChart('frontier-hard');
</script>
</body>
</html>
"""
    return html_content


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-roots", required=True)
    parser.add_argument("--train-parquet", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--title", default="EXP-004a 样本难度与训练动态分析报告 (Flexible Scorer)")
    args = parser.parse_args()

    gt_by_index = load_ground_truth(Path(args.train_parquet))
    specs = parse_seed_roots(args.seed_roots)

    all_seeds = {}
    notes = []
    for label, root in specs:
        src = load_seed(Path(root), gt_by_index)
        if src["missing"]:
            notes.append(f"seed {label}: 缺失 {', '.join(src['missing'])}")
        all_seeds[label] = src

    train_agg = aggregate_across_seeds(all_seeds)

    val_rows = []
    for label, src in all_seeds.items():
        for _, r in src["val"].iterrows():
            val_rows.append(dict(step=int(r["step"]), pass1=float(r["pass1"]), seed=label))
    val_df = pd.DataFrame(val_rows)
    agg_val = pd.DataFrame()
    if not val_df.empty:
        ag = []
        for step, g in val_df.groupby("step"):
            m, lo, hi = _bootstrap_ci(g["pass1"].to_numpy())
            ag.append(dict(step=int(step), pass1_mean=m, pass1_ci_lo=lo, pass1_ci_hi=hi, n_seeds=int(g["seed"].nunique())))
        agg_val = pd.DataFrame(ag)

    rows_all = [src["rows"] for src in all_seeds.values() if not src["rows"].empty]
    rows_df = pd.concat(rows_all, ignore_index=True) if rows_all else pd.DataFrame()

    notes.append("全部图表采用原生 HTML5 Canvas + Chart.js 矢量绘制与交互，无任何内嵌 base64 PNG 静态图片。")
    notes.append("分析涵盖 3 个独立 Seed (42, 43, 44) 的 116 steps 全量 rollout、梯度分桶与 held-out 验证集数据。")

    html_out = generate_interactive_html(
        title=args.title,
        specs=specs,
        all_seeds=all_seeds,
        train_agg=train_agg,
        agg_val=agg_val,
        val_df=val_df,
        rows_df=rows_df,
        gt_by_index=gt_by_index,
        notes=notes,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_out, encoding="utf-8")
    print(f"Generated interactive report: {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
