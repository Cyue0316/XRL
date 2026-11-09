#!/usr/bin/env python3
"""EXP-004-math b64 (117-step, train_batch_size=64) HTML report generator.

读取 ``scripts/analyze_math_exp004_b64.py`` 的产物(reports/b64/*.csv),输出单个自包含
HTML(内联 CSS/JS/SVG,明暗双主题,hover 读数 + 表视图):

    <artifacts-root>/reports/b64/exp004_b64_report.html

与旧 run(batch=128, 58 步)报告的差异:本 run 的 dense 评测来自训练 loop 原生逐步
validation(test_freq=1, TP8 greedy),没有离线 TP1 重评与锚点叠加;新增分桶梯度面板
(gradient.every=1)和与旧 run 按 epoch 进度对齐的整体曲线对比。

调色板与 JS 运行时复用 report_math_exp004_dense(dataviz skill 参考实例,预验证值)。

Usage:
    python3 scripts/report_math_exp004_b64.py [--artifacts-root ROOT] [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_math_exp004_dense import SOURCES  # noqa: E402
from report_math_exp004_dense import CSS, JS, esc, pct, table  # noqa: E402

EXPECTED_STEPS = 117
NOISE_FLOOR = 0.06  # 旧 run TP8(train)↔TP1(离线)同权重逐样本翻转率,作噪声底参考

DEFAULT_ROOT = ("/mnt/amedelastic-et117-aidc/common/binzhou.cy/ckpt/XRL/"
                "EXP-004-math/seeds/seed42/analysis_artifacts")
DOC_PATH = "docs/experiments/math/2026-09-02-math-exp004-natural-baseline.md"


def smooth(vals: list, win: int = 5) -> list:
    """centered rolling mean, min_periods=1, None-preserving."""
    out = []
    for i, v in enumerate(vals):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            out.append(None)
            continue
        w = [x for x in vals[max(0, i - win // 2):i + win // 2 + 1]
             if x is not None and not (isinstance(x, float) and np.isnan(x))]
        out.append(float(np.mean(w)))
    return out


def build_data(report_dir: Path) -> dict:
    summ = pd.read_csv(report_dir / "validation_summary.csv")
    on = pd.read_csv(report_dir / "sample_onset.csv")
    tdf = pd.read_csv(report_dir / "train_layer_metrics.csv")
    gdf = pd.read_csv(report_dir / "gradient_buckets.csv")
    layer_onset = pd.read_csv(report_dir / "layer_onset.csv")

    srcs = [s for _, s in SOURCES]
    steps = [int(s) for s in summ["step"]]
    curves = {"overall": [float(x) for x in summ["overall"]]}
    for short in srcs:
        curves[short] = [float(x) for x in summ[short]]
    src_n = {}
    on_total = len(on)
    for full, short in SOURCES:
        src_n[short] = int((on["data_source"] == short).sum())

    # ---- onset categories (与 analyze 脚本同一套互斥定义) ----
    learned = on[(~on["correct_step0"]) & on["onset_step"].notna()]
    lost = on[on["correct_step0"] & ~on["correct_final"]]
    never = on[on["onset_step"].isna() & ~on["correct_step0"]]
    unstable = on[(on["onset_step"].notna()) & (on["mean_correct"] < 0.9) & (~on["correct_step0"])]
    always = on[on["correct_step0"] & (on["onset_step"] == 0) & on["correct_final"]]
    flaky = on[on["correct_step0"] & (on["onset_step"] != 0) & on["correct_final"]]

    max_step = steps[-1]
    onset_by_src = {}
    for short in srcs:
        vals = learned[learned["data_source"] == short]["onset_step"].to_numpy()
        onset_by_src[short] = [int((vals == st).sum()) for st in range(1, max_step + 1)]
    onset_src_stats = []
    for short in srcs:
        sub = learned[learned["data_source"] == short]["onset_step"]
        onset_src_stats.append({
            "src": short, "n": int(sub.size),
            "median": float(sub.median()) if sub.size else None,
            "mean": float(sub.mean()) if sub.size else None,
        })

    # ---- churn ----
    cm = pd.read_csv(report_dir / "correct_matrix.csv")
    step_cols = [c for c in cm.columns if c not in ("sample_id", "data_source", "index")]
    step_cols = sorted(step_cols, key=int)
    X = cm[step_cols].to_numpy(dtype=float)
    churn = np.nanmean(np.abs(np.diff(X, axis=1)), axis=0)

    # ---- train layer dynamics ----
    lay_steps = sorted(int(s) for s in tdf["step"].unique())
    layers = ["intractable", "hard", "frontier-hard", "frontier-easy", "easy"]
    layers = [l for l in layers if l in set(tdf["difficulty_layer"])]
    lay = {"steps": lay_steps, "layers": layers, "acc": {}, "nzadv": {}, "n": {}}
    for l in layers:
        sub = tdf[tdf["difficulty_layer"] == l].set_index("step")
        acc = [float(sub["acc"][s]) if s in sub.index else None for s in lay_steps]
        nz = [float(sub["nzadv"][s]) if s in sub.index else None for s in lay_steps]
        lay["acc"][l] = smooth(acc)
        lay["nzadv"][l] = smooth(nz)
        lay["n"][l] = round(float(sub["n"].mean()))

    # ---- gradient bucket dynamics ----
    g_steps = sorted(int(s) for s in gdf["step"].unique())
    grad = {"steps": g_steps, "buckets": layers, "task": {}, "share": {}, "all": []}
    piv = {}
    for b in layers + ["all"]:
        sub = gdf[gdf["bucket"] == b].set_index("step")
        ser = [float(sub["grad_norm_task"][s]) if s in sub.index
               and not pd.isna(sub["grad_norm_task"][s]) else None for s in g_steps]
        piv[b] = ser
        grad["task"][b] = smooth(ser)
    grad["all"] = smooth(piv["all"])
    # share: 5 层 task grad_norm 的占比(缺失层按 0;整步全缺则 None)
    share = {b: [] for b in layers}
    for i in range(len(g_steps)):
        tot = sum((piv[b][i] or 0.0) for b in layers)
        for b in layers:
            share[b].append((piv[b][i] or 0.0) / tot if tot > 0 else None)
    for b in layers:
        grad["share"][b] = smooth(share[b])

    # ---- 与旧 run(batch=128, 58 步,离线 TP1)按 epoch 进度对齐的整体曲线 ----
    compare = None
    old_csv = report_dir.parent / "dense_eval" / "dense_validation_summary.csv"
    if old_csv.exists():
        old = pd.read_csv(old_csv)
        old_x = old["step"].to_numpy(dtype=float) / 58.0
        new_x = np.array(steps, dtype=float) / EXPECTED_STEPS
        grid = np.linspace(0.0, 1.0, 59)
        compare = {
            "xs": [round(float(x) * 100, 1) for x in grid],
            "b64": [round(float(v), 4) for v in np.interp(grid, new_x, curves["overall"])],
            "b128": [round(float(v), 4) for v in np.interp(grid, old_x, old["overall"].to_numpy(dtype=float))],
        }

    return {
        "steps": steps, "curves": curves, "sources": srcs, "src_n": src_n,
        "n_total": int(on_total),
        "onset_steps": list(range(1, max_step + 1)),
        "onset_by_src": onset_by_src,
        "churn": {"steps": [int(c) for c in step_cols[1:]], "flip": [float(x) for x in churn]},
        "layers": lay, "grad": grad, "compare": compare,
        "layer_onset": layer_onset.to_dict("records"),
        "noise_floor": NOISE_FLOOR,
        "categories": {
            "always": int(len(always)), "learned": int(len(learned)),
            "unstable": int(len(unstable)), "lost": int(len(lost)),
            "never": int(len(never)), "flaky": int(len(flaky)),
            "learned_median_onset": (float(learned["onset_step"].median())
                                     if len(learned) else None),
        },
        "onset_src_stats": onset_src_stats,
        "final_step": steps[-1], "n_done": len(steps),
        "peak_step": int(steps[int(np.argmax(curves["overall"]))]),
        "peak_overall": float(max(curves["overall"])),
    }


# ---------------------------------------------------------------- chart wiring

JS_WIRE = r"""
"use strict";
(function(){
  const srcColor={},srcN=DATA.src_n;
  DATA.sources.forEach((s,i)=>{srcColor[s]="s"+(i+1);});
  function pts(arr){return DATA.steps.map((s,i)=>[s,arr[i]]);}

  const panels=[["overall","整体 (n="+DATA.n_total+")"]].concat(
    DATA.sources.map(s=>[s,s+" (n="+(srcN[s]||"?")+")"]));
  panels.forEach(kv=>{
    const key=kv[0],host=document.getElementById("cv-"+key.replace(/[^A-Za-z0-9]/g,""));
    if(!host)return;
    RENDER.push(()=>lineChart(host,{
      series:[{name:"训练内逐步 validation (TP8 greedy)",color:"s1",pts:pts(DATA.curves[key])}],
      xs:DATA.steps,height:205,endLabel:true,
    }));
  });

  if(DATA.compare){
    RENDER.push(()=>lineChart(document.getElementById("ch-compare"),{
      series:[
        {name:"本 run batch=64(117 步,训练内 TP8)",color:"s1",
         pts:DATA.compare.xs.map((x,i)=>[x,DATA.compare.b64[i]])},
        {name:"旧 run batch=128(58 步,离线 TP1)",color:"anchor",
         pts:DATA.compare.xs.map((x,i)=>[x,DATA.compare.b128[i]])},
      ],
      xs:DATA.compare.xs,height:230,endLabel:true,
      tipPrefix:"epoch 进度 ",tipSuffix:"%",
      legendItems:[
        {name:"本 run batch=64(117 步,训练内 TP8)",color:"s1",mark:"line"},
        {name:"旧 run batch=128(58 步,离线 TP1)",color:"anchor",mark:"line"}],
    }));
  }

  RENDER.push(()=>stackedBars(document.getElementById("ch-onset"),{
    cats:DATA.sources.map(s=>({name:s,color:srcColor[s]})),
    bars:DATA.onset_steps.map((st,i)=>({x:st,segs:DATA.sources.map(s=>DATA.onset_by_src[s][i])})),
    height:260,
  }));

  RENDER.push(()=>lineChart(document.getElementById("ch-churn"),{
    series:[{name:"逐步翻转率",color:"s1",pts:DATA.churn.steps.map((s,i)=>[s,DATA.churn.flip[i]])}],
    xs:DATA.churn.steps,height:200,endLabel:true,
    refY:DATA.noise_floor,refLabel:"噪声底参考 ≈"+DATA.noise_floor.toFixed(2)+"(旧 run 同权重 TP8↔TP1 跨解码校准)",
  }));

  const layerNames=DATA.layers.layers;
  const lColor={"easy":"l1","frontier-easy":"l2","frontier-hard":"l3","hard":"l4","intractable":"l5"};
  [["acc","ch-lacc","train rollout 准确率(5 步滑动平均)"],
   ["nzadv","ch-lnz","非零 advantage 比例(5 步滑动平均)"]].forEach(cfg=>{
    const host=document.getElementById(cfg[1]);if(!host)return;
    RENDER.push(()=>lineChart(host,{
      series:layerNames.map(l=>({name:l+" (n≈"+DATA.layers.n[l]+")",color:lColor[l],
        pts:DATA.layers.steps.map((s,i)=>[s,DATA.layers[cfg[0]][l][i]])})),
      xs:DATA.layers.steps,height:215,endLabel:false,
      legendItems:layerNames.map(l=>({name:l,color:lColor[l],mark:"line"})),
    }));
  });

  const g=DATA.grad;
  [["task","ch-gtask","分桶 task grad_norm(5 步滑动平均)"],
   ["share","ch-gshare","分桶 task grad_norm 占比(5 步滑动平均)"]].forEach(cfg=>{
    const host=document.getElementById(cfg[1]);if(!host)return;
    const series=g.buckets.map(b=>({name:b,color:lColor[b],
      pts:g.steps.map((s,i)=>[s,g[cfg[0]][b][i]])}));
    if(cfg[0]==="task")series.push({name:"all(整体)",color:"muted",
      pts:g.steps.map((s,i)=>[s,g.all[i]])});
    RENDER.push(()=>lineChart(host,{
      series:series,xs:g.steps,height:215,endLabel:false,
      legendItems:g.buckets.map(b=>({name:b,color:lColor[b],mark:"line"}))
        .concat(cfg[0]==="task"?[{name:"all(整体)",color:"muted",mark:"line"}]:[]),
    }));
  });
  renderAll();
})();
"""


def build_html(d: dict) -> str:
    complete = d["n_done"] >= EXPECTED_STEPS + 1 and d["final_step"] == EXPECTED_STEPS
    gen_time = time.strftime("%Y-%m-%d %H:%M %Z")
    final_step = d["final_step"]
    final_overall = d["curves"]["overall"][-1]
    base_overall = d["curves"]["overall"][0]
    delta = final_overall - base_overall
    c = d["categories"]
    n_total = d["n_total"]

    banner = "" if complete else (
        f'<div class="banner">⚠ <b>数据未完整</b>:本报告基于已完成的 '
        f'{d["n_done"] - 1}/{EXPECTED_STEPS} 步(生成于 {esc(gen_time)}),结论均为暂定。</div>')

    hero = f"""
<div class="hero">
  <div><div class="lab">step {final_step} 整体 greedy pass@1</div>
  <div class="num">{pct(final_overall)}</div></div>
  <div class="delta">{'+' if delta >= 0 else ''}{pct(delta)} vs step 0 (base {pct(base_overall)})</div>
  <div class="lab">峰值 {pct(d['peak_overall'])} @ step {d['peak_step']}。
    1,557 题固定评测集(MATH-500 / AIME24 / AMC / MinervaMath / OlympiadBench),greedy 解码,
    math_verify 打分;训练 loop 每步原生 dump(test_freq=1,vLLM TP8)。</div>
</div>"""

    tiles = f"""
<div class="tiles">
  <div class="tile"><div class="lab">学会样本(稳定 onset &gt; 0)</div>
    <div class="val">{c['learned']}</div>
    <div class="sub2">占 {c['learned']/max(n_total,1)*100:.1f}% · 中位 onset step {pct(c['learned_median_onset'],0)}</div></div>
  <div class="tile"><div class="lab">其中掌握不牢</div>
    <div class="val">{c['unstable']}</div>
    <div class="sub2">onset 后平均正确率 &lt; 0.9</div></div>
  <div class="tile"><div class="lab">遗忘样本</div>
    <div class="val">{c['lost']}</div>
    <div class="sub2">step 0 答对 → 末步答错</div></div>
  <div class="tile"><div class="lab">始终未稳定掌握</div>
    <div class="val">{c['never']}</div>
    <div class="sub2">占 {c['never']/max(n_total,1)*100:.1f}%(含 base 即不会且未学会)</div></div>
</div>"""

    panels = [("overall", "整体")] + [(s, s) for s in d["sources"]]
    cards = []
    for key, name in panels:
        cid = "cv-" + "".join(ch if ch.isalnum() else "" for ch in key)
        cards.append(f'<div class="card"><h3>{esc(name)}</h3>'
                     f'<p class="sub">greedy pass@1 · 训练 loop 逐步 validation(TP8)</p>'
                     f'<div class="chart" id="{cid}"></div></div>')
    curves_grid = f'<div class="grid2">{"".join(cards)}</div>'

    srcs = d["sources"]
    tbl_curves = table(
        ["step", "overall"] + srcs,
        [[st, pct(d["curves"]["overall"][i])] + [pct(d["curves"][s][i]) for s in srcs]
         for i, st in enumerate(d["steps"])],
        "训练内逐步 validation(TP8 greedy)pass@1;step 0 = base 模型")
    tbl_onset = table(
        ["step"] + srcs + ["合计"],
        [[st] + [d["onset_by_src"][s][i] for s in srcs]
         + [sum(d["onset_by_src"][s][i] for s in srcs)]
         for i, st in enumerate(d["onset_steps"])],
        "各 step 首次稳定答对的样本数(按评测集分层)")
    tbl_churn = table(
        ["step", "flip rate"],
        [[st, pct(f)] for st, f in zip(d["churn"]["steps"], d["churn"]["flip"])],
        "相邻 step 间逐样本正误翻转率(greedy)")
    lay = d["layers"]
    tbl_lacc = table(
        ["step"] + lay["layers"],
        [[st] + [pct(lay["acc"][l][i]) for l in lay["layers"]]
         for i, st in enumerate(lay["steps"])],
        "train rollout 各难度层准确率(5 步滑动平均)")
    tbl_lnz = table(
        ["step"] + lay["layers"],
        [[st] + [pct(lay["nzadv"][l][i]) for l in lay["layers"]]
         for i, st in enumerate(lay["steps"])],
        "train rollout 各难度层非零 advantage 比例(5 步滑动平均)")
    # ---- 训练侧难度层学习前沿 onset 表(口径同 gsm8k exp004 报告) ----
    # 需要给层名上颜色,table() 会转义 HTML,因此手工渲染该表。
    layer_color = {"easy": "var(--l1)", "frontier-easy": "var(--l2)", "frontier-hard": "var(--l3)",
                   "hard": "var(--l4)", "intractable": "var(--l5)"}
    th = "".join(f"<th>{h}</th>" for h in
                 ["难度层", "onset step", "初始 acc", "末步 acc", "含样本步数", "单步峰值 acc"])
    trs = []
    for r in d["layer_onset"]:
        o = r["onset_step"]
        o_str = "— (未持续达到 ≥0.5)" if (o is None or pd.isna(o)) else f"step {int(o)}"
        tds = (f'<td style="color:{layer_color.get(r["layer"], "inherit")};font-weight:600">'
               f'{esc(r["layer"])}</td>'
               f"<td>{esc(o_str)}</td><td>{pct(r['initial_acc'])}</td>"
               f"<td>{pct(r['final_acc'])}</td><td>{int(r['present_steps'])}</td>"
               f"<td>{pct(r['max_step_acc'])}</td>")
        trs.append(f"<tr>{tds}</tr>")
    tbl_layer_onset = (
        '<div class="tblwrap"><table>'
        "<caption>训练侧学习前沿 onset:rollout 准确率(5 步滑动平均)首次持续 5 步 ≥ 0.5 的 step;"
        "口径同 gsm8k exp004 报告 <code>learning_frontier_onset</code></caption>"
        f"<thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table></div>")

    g = d["grad"]
    tbl_gtask = table(
        ["step"] + g["buckets"] + ["all"],
        [[st] + [pct(g["task"][b][i], 4) for b in g["buckets"]] + [pct(g["all"][i], 4)]
         for i, st in enumerate(g["steps"])],
        "分桶 task grad_norm(5 步滑动平均;桶内 0 样本的步缺失)")
    tbl_gshare = table(
        ["step"] + g["buckets"],
        [[st] + [pct(g["share"][b][i]) for b in g["buckets"]]
         for i, st in enumerate(g["steps"])],
        "分桶 task grad_norm 占比(5 层归一;intractable 多数步为 0)")
    tbl_compare = ""
    if d["compare"]:
        tbl_compare = table(
            ["epoch 进度 %", "batch=64(本 run)", "batch=128(旧 run)"],
            [[x, pct(d["compare"]["b64"][i]), pct(d["compare"]["b128"][i])]
             for i, x in enumerate(d["compare"]["xs"])],
            "两条 run 的整体 pass@1 按 epoch 进度对齐(线性插值到同一网格)")

    cat_rows = [
        ["始终正确", c["always"], f"{c['always']/max(n_total,1)*100:.1f}%",
         "step 0 即答对、之后稳定正确、末步仍对(onset = 0)"],
        ["学会", c["learned"], f"{c['learned']/max(n_total,1)*100:.1f}%",
         "step 0 答错,之后达到稳定正确(onset 后 ≥80% 步骤保持正确)"],
        ["— 其中掌握不牢", c["unstable"], f"{c['unstable']/max(n_total,1)*100:.1f}%",
         "学会的样本中 onset 后平均正确率 < 0.9(子集)"],
        ["遗忘", c["lost"], f"{c['lost']/max(n_total,1)*100:.1f}%", "step 0 答对,末步答错"],
        ["base 正确但波动", c["flaky"], f"{c['flaky']/max(n_total,1)*100:.1f}%",
         "step 0 答对、末步仍对,但中间未达到稳定正确"],
        ["始终未稳定掌握", c["never"], f"{c['never']/max(n_total,1)*100:.1f}%",
         "step 0 答错且从未达到稳定正确"],
    ]
    tbl_cats = table(["类别", "样本数", "占比", "定义"], cat_rows,
                     f"逐样本 onset 分类(n={n_total},stay_frac=0.8;"
                     f"「掌握不牢」为「学会」的子集,其余四类互斥且穷尽)")
    tbl_onset_src = table(
        ["评测集", "学会样本数", "中位 onset step", "平均 onset step"],
        [[r["src"], r["n"], pct(r["median"], 1), pct(r["mean"], 1)]
         for r in d["onset_src_stats"]],
        "分评测集的学会样本 onset 统计")

    compare_section = ""
    if d["compare"]:
        compare_section = f"""
  <h2>2 · 与旧 run(batch=128)按 epoch 进度对齐对比</h2>
  <p class="sub">两次 run 数据顺序与 lr schedule 相同,仅 train_batch_size 不同(64 vs 128,
    每 step 有效批量不同,按 step 直接对比无效)。按 epoch 进度对齐后,两条整体曲线形状与终点接近——
    本 run 的后半段仍在缓慢上行(峰值在 114/117 步),旧 run 增益集中在前半段。</p>
  <div class="card"><div class="chart" id="ch-compare"></div></div>
  <details><summary>表视图:epoch 对齐数值</summary>{tbl_compare}</details>"""

    data_json = json.dumps(d, ensure_ascii=False, separators=(",", ":"))

    body = f"""
<div class="wrap">
  <h1>EXP-004-math · seed42 · batch=64 · 117 步逐步评测报告</h1>
  <p class="meta">Qwen2.5-Math-1.5B · GRPO natural 全量 7,500 题 1 epoch
    (train_batch_size=64 → 117 steps) · 生成于 {esc(gen_time)} · 已完成 {d['n_done'] - 1}/{EXPECTED_STEPS} 步</p>
  <p class="meta">实验文档:<code>{esc(DOC_PATH)}</code></p>
  {banner}
  {hero}
  {tiles}

  <h2>1 · 逐步 pass@1 曲线(小倍数图)</h2>
  <p class="sub">训练 loop 每步在固定评测集上的 validation(vLLM TP8 greedy,math_verify 打分),
    step 0 = base 模型;hover 或键盘 ←/→ 查看各 step 数值。</p>
  {curves_grid}
  <details><summary>表视图:逐步数值</summary>{tbl_curves}</details>

  {compare_section}

  <h2>3 · 逐样本 onset 分类</h2>
  <p class="sub">onset = 首次稳定答对的 step(之后 ≥80% 步骤保持正确)。</p>
  <div class="card">{tbl_cats}<div style="height:10px"></div>{tbl_onset_src}</div>

  <h2>4 · onset 步分布(按评测集堆叠)</h2>
  <p class="sub">每个 step 首次稳定答对的样本数;hover 查看分集计数。</p>
  <div class="card"><div class="chart" id="ch-onset"></div></div>
  <details><summary>表视图:onset 直方图数据</summary>{tbl_onset}</details>

  <h2>5 · 逐步 churn(噪声底对照)</h2>
  <p class="sub">相邻 step 间逐样本正误翻转率。参考线 ≈{NOISE_FLOOR:.2f} 为旧 run 同权重下
    TP8(训练)↔TP1(离线)跨解码栈的逐样本翻转率校准值;本 run 全链路 TP8,超出该水平的部分
    才是真实训练动态。</p>
  <div class="card"><div class="chart" id="ch-churn"></div></div>
  <details><summary>表视图:逐步翻转率</summary>{tbl_churn}</details>

  <h2>6 · 训练侧难度层动态与学习前沿 onset</h2>
  <p class="sub">训练 rollout(每 step 64 题 × 8 采样)按 <code>difficulty_layer</code> 分层:
    左=准确率,右=非零 advantage 比例(GRPO 有效梯度信号占比)。颜色按难度 ordinal 蓝阶:浅=easy → 深=intractable。
    下表为每层学习前沿 onset(滑动 acc 首次持续 ≥0.5 的 step),与 gsm8k exp004 报告同口径。</p>
  <div class="card">{tbl_layer_onset}</div>
  <div class="grid2">
    <div class="card"><h3>rollout 准确率</h3><div class="chart" id="ch-lacc"></div></div>
    <div class="card"><h3>非零 advantage 比例</h3><div class="chart" id="ch-lnz"></div></div>
  </div>
  <details><summary>表视图:各层准确率</summary>{tbl_lacc}</details>
  <details><summary>表视图:各层非零 advantage 比例</summary>{tbl_lnz}</details>

  <h2>7 · 分桶梯度动态(gradient.every=1)</h2>
  <p class="sub">逐步对 <code>difficulty_layer</code> 各桶单独 backward 的 task grad_norm
    (左,log 趋势看数值;右,五层占比看结构)。intractable 近全程零梯度(89 个含样本的步中仅
    step 13/63/111 有答对,出现梯度尖峰 0.19 / 0.09 / 0.73——base 零命中的样本训练中可被偶然解出);
    easy 桶掌握后梯度塌缩,信号向 frontier 层迁移。</p>
  <div class="grid2">
    <div class="card"><h3>分桶 task grad_norm</h3><div class="chart" id="ch-gtask"></div></div>
    <div class="card"><h3>分桶 task grad_norm 占比</h3><div class="chart" id="ch-gshare"></div></div>
  </div>
  <details><summary>表视图:分桶 task grad_norm</summary>{tbl_gtask}</details>
  <details><summary>表视图:分桶占比</summary>{tbl_gshare}</details>

  <h2>口径与校准</h2>
  <div class="card" style="font-size:13px">
    <ul>
      <li><b>训练配置</b>:GRPO / math / natural / base Qwen2.5-Math-1.5B;<code>train_batch_size=64</code>,
        rollout.n=8 / mini=32 / micro=4,lr=3e-6 cosine,KL 0.001 low_var,entropy 0;
        max_prompt_length=1024 / max_response_length=3072,total_epochs=1 → 117 步(尾批丢弃)。
        <code>test_freq=1</code> / <code>gradient.every=1</code> / seed42 save_freq=1,
        save_contents=['model']。</li>
      <li><b>评测数据</b>:5 个官方 test parquet(MATH-500 500 / AIME24 30 / AMC 83 / MinervaMath 272 /
        OlympiadBench 672,合计 1,557),同训练 <code>filter_overlong_prompts=True</code> 口径。</li>
      <li><b>解码与打分</b>:训练内 validation 为 greedy(T=0 / n=1)TP8 rollout,
        <code>math_verify.compute_score</code>;每步全量 1,557 题逐样本落盘
        (<code>rollouts/validation/&lt;step&gt;.jsonl</code>)。</li>
      <li><b>稳定 ID</b>:<code>sample_id</code> / <code>trajectory_id</code> 训练 loop 原生稳定,
        可回连逐样本矩阵(<code>correct_matrix.csv</code>)。</li>
      <li><b>与旧 run 的口径差异</b>:旧 run(2026-09-03)为 <code>train_batch_size=128</code>(58 步),
        本 run 为 64(117 步),与 gsm8k exp04 口径一致;按 step 直接对比无效,
        本报告仅提供按 epoch 进度对齐的整体曲线对比(§2)。</li>
      <li><b>交叉校验</b>:本报告 step 117 分集数值与训练日志 val-core 指标逐项一致
        (AMC 0.4458 / MinervaMath 0.2537 / OlympiadBench 0.3616)。</li>
      <li><b>噪声底</b>:本 run 无离线 TP1 重评;逐样本翻转噪声底沿用旧 run 校准(~6%,
        聚合无系统偏差)。onset 判据 stay_frac=0.8 对该噪声稳健(稳定掌握上限 ≈0.94)。</li>
    </ul>
  </div>

  <footer>
    产物根:<code>{esc(DEFAULT_ROOT)}/reports/b64/</code><br>
    复现:<code>python3 scripts/analyze_math_exp004_b64.py</code> ·
    <code>python3 scripts/report_math_exp004_b64.py</code><br>
    图表规范:dataviz skill 参考调色板(预验证值);悬停/键盘方向键查看数值,所有图表均有表视图。
  </footer>
</div>
<script>const DATA={data_json};</script>
<script>{JS_WIRE}</script>
"""

    return ("<!DOCTYPE html>\n<html lang=\"zh-CN\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
            f"<title>EXP-004-math seed42 b64 逐步评测报告</title>\n<style>{CSS}</style>\n"
            "</head>\n<body>\n"
            f"<script>{JS}</script>\n"
            f"{body}</body>\n</html>\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifacts-root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = Path(args.artifacts_root)
    report_dir = root / "reports" / "b64"
    out = Path(args.out) if args.out else report_dir / "exp004_b64_report.html"

    d = build_data(report_dir)
    html_text = build_html(d)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_text, encoding="utf-8")  # 单块写(Alluxio FUSE 安全)
    print(f"wrote {out} ({len(html_text)/1024:.0f} KiB, steps={d['n_done']}, final={d['final_step']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
