#!/usr/bin/env python3
"""EXP-004-math dense-eval HTML report generator.

Reads the same artifacts as ``scripts/analyze_math_exp004_dense.py`` and emits ONE
self-contained HTML file (inline CSS/JS/SVG, no external deps, light+dark):

    <artifacts-root>/reports/dense_eval/exp004_dense_report.html

Sections
--------
    hero + stat tiles; pass@1 small multiples (dense TP1 line + training-loop TP8
    anchors); sample onset categories; stacked onset histogram; per-step churn vs
    noise floor; train-side difficulty-layer dynamics. Every chart has a hover
    crosshair/tooltip, a legend when >=2 series, and a table-view twin.

Palette: dataviz reference instance (pre-validated values, see dataviz skill
references/palette.md). Categorical slots 1-5 = test sets (fixed order);
difficulty layers use the ordinal blue ramp (easy=light .. intractable=dark).

Usage:
    python3 scripts/report_math_exp004_dense.py [--artifacts-root ROOT] [--out PATH]
"""

from __future__ import annotations

import argparse
import html as html_mod
import json
import time
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_math_exp004_dense import (  # noqa: E402
    SOURCES, SRC_SHORT, LAYERS, build_correctness_matrix, stable_onsets,
)

EXPECTED_STEPS = 58
NOISE_FLOOR = 0.06  # TP8(train rollout) vs TP1(offline) per-sample flip rate, see exp doc

DEFAULT_ROOT = ("/mnt/amedelastic-et117-aidc/common/binzhou.cy/ckpt/XRL/"
                "EXP-004-math/seeds/seed42/analysis_artifacts")
DOC_PATH = "docs/experiments/math/2026-09-02-math-exp004-natural-baseline.md"


# ---------------------------------------------------------------- data loading

def load_jsonl_light(p: Path, fields: list[str]) -> list[dict]:
    out = []
    with open(p) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out.append({k: r.get(k) for k in fields})
    return out


def dense_summaries(dense_dir: Path) -> dict[int, dict]:
    out = {}
    for p in sorted(dense_dir.glob("*.summary.json"), key=lambda x: int(x.stem.split(".")[0])):
        s = json.loads(p.read_text())
        out[int(s["step"])] = s
    return out


def anchor_summaries(val_dir: Path) -> dict[int, dict]:
    out = {}
    for p in sorted(val_dir.glob("*.jsonl"), key=lambda x: int(x.stem)):
        rows = load_jsonl_light(p, ["data_source", "score"])
        per = {}
        for src, short in SOURCES:
            vals = [1.0 if r["score"] > 0 else 0.0 for r in rows if r["data_source"] == src]
            per[short] = float(np.mean(vals)) if vals else None
        allv = [1.0 if r["score"] > 0 else 0.0 for r in rows]
        out[int(p.stem)] = {"overall": float(np.mean(allv)), "per_source": per}
    return out


def layer_dynamics(train_dir: Path):
    """Per (step, layer): mean score / nonzero-advantage frac / n, then 5-step smoothing."""
    agg: dict[tuple[int, str], list] = {}
    for p in sorted(train_dir.glob("*.jsonl"), key=lambda x: int(x.stem)):
        step = int(p.stem)
        with open(p) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                layer = r.get("difficulty_layer")
                if layer is None:
                    continue
                a = agg.setdefault((step, layer), [0.0, 0.0, 0])
                a[0] += float(r["score"])
                adv = r.get("response_advantage_mean") or 0.0
                a[1] += 1.0 if abs(adv) > 1e-9 else 0.0
                a[2] += 1
    steps = sorted({s for s, _ in agg})
    layers = [l for l in LAYERS if any(l == la for _, la in agg)]

    def series(metric_idx):
        raw = {l: [(agg[(s, l)][metric_idx] / agg[(s, l)][2]) if (s, l) in agg else None
                   for s in steps] for l in layers}
        sm = {}
        for l, vals in raw.items():
            out = []
            for i, v in enumerate(vals):
                if v is None:
                    out.append(None)
                    continue
                win = [x for x in vals[max(0, i - 2):i + 3] if x is not None]
                out.append(float(np.mean(win)))
            sm[l] = out
        return sm

    n_by_layer = {l: round(float(np.mean([agg[(s, l)][2] for s in steps if (s, l) in agg])))
                  for l in layers}
    return {"steps": steps, "layers": layers, "acc": series(0), "nzadv": series(1),
            "n": n_by_layer}


# ---------------------------------------------------------------- data assembly

def build_data(root: Path) -> dict:
    dense_dir = root / "dense_validation"
    summ = dense_summaries(dense_dir)
    anchors = anchor_summaries(root / "rollouts" / "validation")
    correct, meta = build_correctness_matrix(dense_dir, root / "rollouts" / "validation" / "0.jsonl")

    dense_steps = sorted(summ)
    srcs = [s for _, s in SOURCES]
    curves = {"overall": [summ[s]["overall_pass1"] for s in dense_steps]}
    for short in srcs:
        full = [k for k, v in SOURCES if v == short][0]
        curves[short] = [summ[s]["per_source"][full]["pass1"] for s in dense_steps]
    # prepend step 0 (base) from anchor 0 so curves include the base point
    if 0 in anchors:
        steps = [0] + dense_steps
        for key in ["overall"] + srcs:
            vals = anchors[0]["overall"] if key == "overall" else anchors[0]["per_source"][key]
            curves[key] = [vals] + curves[key]
    else:
        steps = dense_steps

    a_steps = sorted(anchors)
    a_data = {"steps": a_steps,
              "overall": [anchors[s]["overall"] for s in a_steps]}
    for short in srcs:
        a_data[short] = [anchors[s]["per_source"][short] for s in a_steps]

    # ---- per-sample onset + churn ----
    on = stable_onsets(correct)
    on["data_source"] = meta["data_source"].map(SRC_SHORT)
    learned = on[(~on["correct_step0"]) & on["onset_step"].notna()]
    lost = on[on["correct_step0"] & ~on["correct_final"]]
    never = on[on["onset_step"].isna() & ~on["correct_step0"]]
    unstable = on[(on["onset_step"].notna()) & (on["mean_correct"] < 0.9) & (~on["correct_step0"])]
    # disjoint & exhaustive partition: always excludes those wrong at the final step
    # (they belong to "lost"); flaky = base-correct, unstable mid-run, correct at end.
    always = on[on["correct_step0"] & (on["onset_step"] == 0) & on["correct_final"]]
    flaky = on[on["correct_step0"] & (on["onset_step"] != 0) & on["correct_final"]]

    max_step = max(dense_steps) if dense_steps else 0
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

    step_cols = [c for c in correct.columns if c != "sample_id"]
    X = correct[step_cols].to_numpy(dtype=float)
    churn = np.nanmean(np.abs(np.diff(X, axis=1)), axis=0) if X.shape[1] > 1 else np.array([])

    layers = layer_dynamics(root / "rollouts" / "train")

    n_total = int(len(on))
    return {
        "steps": steps, "curves": curves, "anchors": a_data, "sources": srcs,
        "src_n": {short: summ[dense_steps[-1]]["per_source"][k]["n"]
                  for k, short in SOURCES} if dense_steps else {},
        "n_total": n_total,
        "onset_steps": list(range(1, max_step + 1)),
        "onset_by_src": onset_by_src,
        "churn": {"steps": step_cols[1:], "flip": [float(x) for x in churn]},
        "layers": layers,
        "noise_floor": NOISE_FLOOR,
        "categories": {
            "always": int(len(always)), "learned": int(len(learned)),
            "unstable": int(len(unstable)), "lost": int(len(lost)), "never": int(len(never)),
            "flaky": int(len(flaky)),
            "learned_median_onset": (float(learned["onset_step"].median())
                                     if len(learned) else None),
        },
        "onset_src_stats": onset_src_stats,
        "final_step": dense_steps[-1] if dense_steps else None,
        "n_done": len(dense_steps),
    }


# ---------------------------------------------------------------- html helpers

def esc(x) -> str:
    return html_mod.escape(str(x))


def pct(x, nd=3) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def table(headers: list[str], rows: list[list], caption: str = "") -> str:
    th = "".join(f"<th>{esc(h)}</th>" for h in headers)
    trs = []
    for r in rows:
        tds = "".join(f"<td>{esc(c)}</td>" for c in r)
        trs.append(f"<tr>{tds}</tr>")
    cap = f"<caption>{esc(caption)}</caption>" if caption else ""
    return (f'<div class="tblwrap"><table>{cap}<thead><tr>{th}</tr></thead>'
            f'<tbody>{"".join(trs)}</tbody></table></div>')


CSS = r"""
:root{
  --surface-1:#fcfcfb; --page:#f9f9f7; --ink:#0b0b0b; --ink2:#52514e; --muted:#898781;
  --grid:#e1e0d9; --base:#c3c2b7; --good:#006300; --warn:#fab219;
  --border:rgba(11,11,11,.10);
  --s1:#2a78d6; --s2:#1baf7a; --s3:#eda100; --s4:#008300; --s5:#4a3aa7;
  --anchor:#e34948;
  --l1:#86b6ef; --l2:#5598e7; --l3:#2a78d6; --l4:#1c5cab; --l5:#104281;
}
@media (prefers-color-scheme: dark){
  :root{
    --surface-1:#1a1a19; --page:#0d0d0d; --ink:#ffffff; --ink2:#c3c2b7; --muted:#898781;
    --grid:#2c2c2a; --base:#383835; --good:#0ca30c; --warn:#fab219;
    --border:rgba(255,255,255,.10);
    --s1:#3987e5; --s2:#199e70; --s3:#c98500; --s4:#008300; --s5:#9085e9;
    --anchor:#e66767;
    --l1:#184f95; --l2:#256abf; --l3:#3987e5; --l4:#6da7ec; --l5:#86b6ef;
  }
}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);
  font-family:system-ui,-apple-system,"Segoe UI",sans-serif;line-height:1.5}
.wrap{max-width:1180px;margin:0 auto;padding:28px 20px 64px}
h1{font-size:22px;margin:0 0 4px}
h2{font-size:16px;margin:34px 0 4px}
h3{font-size:13.5px;margin:0 0 2px;font-weight:600}
.sub{color:var(--ink2);font-size:12.5px;margin:0 0 14px}
.meta{color:var(--ink2);font-size:13px;margin:2px 0}
.banner{display:flex;gap:8px;align-items:center;background:var(--surface-1);
  border:1px solid var(--border);border-left:4px solid var(--warn);
  border-radius:8px;padding:10px 14px;margin:16px 0;font-size:13px}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;
  padding:14px 16px;margin:12px 0}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
@media (max-width:920px){.grid2,.grid3{grid-template-columns:1fr}}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:14px 0}
@media (max-width:920px){.tiles{grid-template-columns:1fr 1fr}}
.tile{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;
  padding:12px 14px}
.tile .lab{font-size:12px;color:var(--ink2)}
.tile .val{font-size:26px;font-weight:600;margin:2px 0}
.tile .sub2{font-size:12px;color:var(--muted)}
.hero{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;
  padding:18px 20px;margin:14px 0;display:flex;align-items:baseline;gap:18px;flex-wrap:wrap}
.hero .num{font-size:48px;font-weight:600}
.hero .delta{font-size:14px;font-weight:600;color:var(--good)}
.hero .lab{font-size:13px;color:var(--ink2);max-width:420px}
.legend{display:flex;flex-wrap:wrap;gap:14px;margin:6px 0 2px;font-size:12px;color:var(--ink2)}
.legend .it{display:inline-flex;align-items:center;gap:6px}
.legend .ln{width:16px;height:0;border-top:2px solid;border-radius:1px}
.legend .dt{width:8px;height:8px;border-radius:50%}
.legend .rc{width:10px;height:10px;border-radius:2px}
.chart{width:100%}
.tip{position:absolute;display:none;background:var(--surface-1);border:1px solid var(--border);
  border-radius:6px;padding:6px 9px;font-size:12px;pointer-events:none;z-index:6;
  box-shadow:0 2px 10px rgba(0,0,0,.12);min-width:120px}
.tip .th{font-weight:600;margin-bottom:3px}
.tip .row{display:flex;align-items:center;gap:6px;white-space:nowrap}
.tip .row .k{width:14px;height:0;border-top:2px solid;border-radius:1px;flex:none}
.tip .row .kd{width:8px;height:8px;border-radius:50%;flex:none}
.tip .row .nm{color:var(--ink2);margin-right:auto;padding-right:10px}
.tip .row .vv{font-weight:600;font-variant-numeric:tabular-nums}
details{margin:8px 0 2px}
summary{cursor:pointer;font-size:12.5px;color:var(--ink2)}
.tblwrap{overflow-x:auto;margin-top:8px}
table{border-collapse:collapse;font-size:12px}
th,td{border-bottom:1px solid var(--grid);padding:4px 10px 4px 0;text-align:right;
  font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}
caption{text-align:left;color:var(--muted);font-size:11.5px;padding-bottom:4px}
.note{font-size:12px;color:var(--muted);margin-top:6px}
code{font-size:12px;background:var(--page);border:1px solid var(--border);
  border-radius:4px;padding:1px 5px}
footer{margin-top:36px;color:var(--muted);font-size:12px;border-top:1px solid var(--grid);
  padding-top:12px}
"""

# JS runtime: svg helpers, line chart w/ crosshair, stacked bars, legends.
JS = r"""
"use strict";
const NS="http://www.w3.org/2000/svg";
function sv(t,a,p){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e;}
function txn(s){return document.createTextNode(s);}
function cv(r){return getComputedStyle(document.documentElement).getPropertyValue("--"+r).trim();}
function niceTicks(lo,hi,n){
  if(!(hi>lo)){hi=lo+1;}
  const raw=(hi-lo)/Math.max(1,n),mag=Math.pow(10,Math.floor(Math.log10(raw))),e=raw/mag;
  let st; if(e>=7.5)st=10*mag; else if(e>=3.5)st=5*mag; else if(e>=1.5)st=2*mag; else st=mag;
  const out=[]; for(let x=Math.ceil(lo/st)*st; x<=hi+st*1e-6; x+=st)out.push(+x.toFixed(9));
  return out;
}
function fmt3(v){return (typeof v==="number")?v.toFixed(3):String(v);}
function legend(host,items){
  const d=document.createElement("div");d.className="legend";
  items.forEach(it=>{
    const s=document.createElement("span");s.className="it";
    const m=document.createElement("span");
    if(it.mark==="dot"){m.className="dt";m.style.background=cv(it.color);}
    else if(it.mark==="rect"){m.className="rc";m.style.background=cv(it.color);}
    else{m.className="ln";m.style.borderTopColor=cv(it.color);}
    s.appendChild(m);s.appendChild(txn(it.name));d.appendChild(s);
  });
  host.appendChild(d);
}
function makeTip(host){
  const t=document.createElement("div");t.className="tip";host.appendChild(t);return t;
}
function tipRow(tip,mark,color,name,val){
  const r=document.createElement("div");r.className="row";
  const k=document.createElement("span");k.className=mark==="dot"?"kd":"k";
  if(mark==="dot")k.style.background=cv(color);else k.style.borderTopColor=cv(color);
  const n=document.createElement("span");n.className="nm";n.appendChild(txn(name));
  const v=document.createElement("span");v.className="vv";v.appendChild(txn(val));
  r.appendChild(k);r.appendChild(n);r.appendChild(v);tip.appendChild(r);
}

/* line chart: cfg={series:[{name,color,pts}],dots:[{name,color,pts}],xs,refY,refLabel,
   endLabel,height,yInt,legendItems} */
function lineChart(host,cfg){
  host.textContent="";host.style.position="relative";
  const W=Math.max(300,host.clientWidth||520),H=cfg.height||210;
  const m={l:46,r:16,t:10,b:28};
  if(cfg.legendItems)legend(host,cfg.legendItems);
  const svg=sv("svg",{width:W,height:H,viewBox:"0 0 "+W+" "+H,role:"img"},host);
  const tip=makeTip(host);
  const allS=(cfg.series||[]).concat(cfg.dots||[]);
  let x0=Math.min.apply(null,cfg.xs),x1=Math.max.apply(null,cfg.xs);
  let y0=Infinity,y1=-Infinity;
  allS.forEach(s=>s.pts.forEach(p=>{if(p[1]!=null){y0=Math.min(y0,p[1]);y1=Math.max(y1,p[1]);}}));
  if(cfg.refY!=null){y0=Math.min(y0,cfg.refY);y1=Math.max(y1,cfg.refY);}
  if(!isFinite(y0)){y0=0;y1=1;}
  const pad=(y1-y0)*0.12||0.02; y0=Math.max(0,y0-pad); y1=y1+pad;
  const X=v=>m.l+(v-x0)/(x1-x0)*(W-m.l-m.r);
  const Y=v=>m.t+(y1-v)/(y1-y0)*(H-m.t-m.b);
  niceTicks(y0,y1,4).forEach(t=>{
    sv("line",{x1:m.l,x2:W-m.r,y1:Y(t),y2:Y(t),stroke:cv("grid"),"stroke-width":1},svg);
    const lb=sv("text",{x:m.l-6,y:Y(t)+3.5,"text-anchor":"end","font-size":10.5,fill:cv("muted")},svg);
    lb.appendChild(txn(y1<=1.001?(+t).toFixed(2):String(Math.round(t))));
  });
  let xt=niceTicks(x0,x1,6).filter(v=>Number.isInteger(v));
  if(xt.length&&xt[xt.length-1]<x1)xt.push(x1);
  xt.forEach(t=>{
    const lb=sv("text",{x:X(t),y:H-8,"text-anchor":"middle","font-size":10.5,fill:cv("muted")},svg);
    lb.appendChild(txn(String(t)));
  });
  sv("line",{x1:m.l,x2:W-m.r,y1:H-m.b,y2:H-m.b,stroke:cv("base"),"stroke-width":1},svg);
  if(cfg.refY!=null){
    sv("line",{x1:m.l,x2:W-m.r,y1:Y(cfg.refY),y2:Y(cfg.refY),stroke:cv("muted"),"stroke-width":1},svg);
    const rl=sv("text",{x:W-m.r-2,y:Y(cfg.refY)-4,"text-anchor":"end","font-size":10,fill:cv("ink2")},svg);
    rl.appendChild(txn(cfg.refLabel||""));
  }
  (cfg.series||[]).forEach(s=>{
    let d="",started=false;
    s.pts.forEach(p=>{if(p[1]==null)return;d+=(started?"L":"M")+X(p[0]).toFixed(1)+" "+Y(p[1]).toFixed(1);started=true;});
    sv("path",{d:d,fill:"none",stroke:cv(s.color),"stroke-width":2,"stroke-linejoin":"round","stroke-linecap":"round"},svg);
  });
  (cfg.dots||[]).forEach(s=>{
    s.pts.forEach(p=>{
      if(p[1]==null)return;
      sv("circle",{cx:X(p[0]),cy:Y(p[1]),r:4,fill:cv(s.color),stroke:cv("surface-1"),"stroke-width":2},svg);
    });
  });
  if(cfg.endLabel)(cfg.series||[]).forEach(s=>{
    const last=s.pts.filter(p=>p[1]!=null).slice(-1)[0];
    if(!last)return;
    const lx=X(last[0]),anchor=lx+44>W?"end":"start",tx2=anchor==="end"?lx-7:lx+7;
    const lb=sv("text",{x:tx2,y:Y(last[1])+3.5,"text-anchor":anchor,"font-size":11,fill:cv("ink2")},svg);
    lb.appendChild(txn(fmt3(last[1])));
  });
  // crosshair layer
  const cross=sv("line",{y1:m.t,y2:H-m.b,stroke:cv("base"),"stroke-width":1,visibility:"hidden"},svg);
  const hd=allS.map(s=>sv("circle",{r:4.5,fill:cv(s.color),stroke:cv("surface-1"),"stroke-width":2,visibility:"hidden"},svg));
  const ov=sv("rect",{x:m.l,y:m.t,width:W-m.l-m.r,height:H-m.t-m.b,fill:"transparent",tabindex:0},svg);
  function nearest(clientX){
    const r=ov.getBoundingClientRect();
    const xv=x0+(clientX-r.left)/(r.width)*(x1-x0);
    let bi=0,bd=1e18;
    cfg.xs.forEach((x,i)=>{const d=Math.abs(x-xv);if(d<bd){bd=d;bi=i;}});
    return bi;
  }
  function show(i,clientX){
    const x=cfg.xs[i];
    cross.setAttribute("x1",X(x));cross.setAttribute("x2",X(x));cross.setAttribute("visibility","visible");
    tip.textContent="";
    const th=document.createElement("div");th.className="th";th.appendChild(txn((cfg.tipPrefix||"step ")+x+(cfg.tipSuffix||"")));tip.appendChild(th);
    allS.forEach((s,j)=>{
      const p=s.pts.find(q=>q[0]===x);
      if(!p||p[1]==null){hd[j].setAttribute("visibility","hidden");return;}
      hd[j].setAttribute("cx",X(x));hd[j].setAttribute("cy",Y(p[1]));hd[j].setAttribute("visibility","visible");
      tipRow(tip,(cfg.dots||[]).includes(s)?"dot":"line",s.color,s.name,fmt3(p[1]));
    });
    tip.style.display="block";
    const flip=X(x)>W*0.62;
    tip.style.left=flip?"auto":(X(x)+12)+"px";
    tip.style.right=flip?(W-X(x)+12)+"px":"auto";
    tip.style.top=(m.t+4)+"px";
    return i;
  }
  function hide(){cross.setAttribute("visibility","hidden");hd.forEach(h=>h.setAttribute("visibility","hidden"));tip.style.display="none";}
  let sel=-1;
  ov.addEventListener("pointermove",e=>{sel=show(nearest(e.clientX),e.clientX);});
  ov.addEventListener("pointerleave",()=>{hide();sel=-1;});
  ov.addEventListener("focus",()=>{sel=cfg.xs.length-1;show(sel,0);});
  ov.addEventListener("blur",hide);
  ov.addEventListener("keydown",e=>{
    if(e.key!=="ArrowLeft"&&e.key!=="ArrowRight")return;
    e.preventDefault();
    if(sel<0)sel=cfg.xs.length-1;
    sel=Math.max(0,Math.min(cfg.xs.length-1,sel+(e.key==="ArrowRight"?1:-1)));
    show(sel,0);
  });
}

/* stacked bars: cfg={cats:[{name,color}],bars:[{x,segs:[..]}],height} */
function stackedBars(host,cfg){
  host.textContent="";host.style.position="relative";
  legend(host,cfg.cats.map(c=>({name:c.name,color:c.color,mark:"rect"})));
  const W=Math.max(300,host.clientWidth||520),H=cfg.height||250;
  const m={l:40,r:12,t:10,b:28};
  const svg=sv("svg",{width:W,height:H,viewBox:"0 0 "+W+" "+H,role:"img"},host);
  const tip=makeTip(host);
  const xs=cfg.bars.map(b=>b.x),x0=Math.min.apply(null,xs),x1=Math.max.apply(null,xs);
  const totals=cfg.bars.map(b=>b.segs.reduce((a,c)=>a+c,0));
  const y1=Math.max.apply(null,totals.concat([1]))*1.08;
  const X=v=>m.l+(v-x0)/(x1-x0+1)*(W-m.l-m.r);
  const Y=v=>m.t+(y1-v)/y1*(H-m.t-m.b);
  niceTicks(0,y1,4).forEach(t=>{
    sv("line",{x1:m.l,x2:W-m.r,y1:Y(t),y2:Y(t),stroke:cv("grid"),"stroke-width":1},svg);
    const lb=sv("text",{x:m.l-6,y:Y(t)+3.5,"text-anchor":"end","font-size":10.5,fill:cv("muted")},svg);
    lb.appendChild(txn(String(Math.round(t))));
  });
  let xt=niceTicks(x0,x1,6).filter(v=>Number.isInteger(v));
  if(xt.length&&xt[xt.length-1]<x1)xt.push(x1);
  xt.forEach(t=>{
    const lb=sv("text",{x:X(t)+ (X(x0+1)-X(x0))/2,y:H-8,"text-anchor":"middle","font-size":10.5,fill:cv("muted")},svg);
    lb.appendChild(txn(String(t)));
  });
  sv("line",{x1:m.l,x2:W-m.r,y1:H-m.b,y2:H-m.b,stroke:cv("base"),"stroke-width":1},svg);
  const slot=(X(x0+1)-X(x0)),bw=Math.min(24,slot*0.72);
  const allRects=[];
  function segPath(x,y,w,h,r){
    r=Math.max(0,Math.min(r,w/2,h/2));
    if(r<=0)return "M"+x+" "+y+"h"+w+"v"+h+"h"+(-w)+"z";
    return "M"+x+" "+(y+h)+"v"+(-(h-r))+"q0 "+(-r)+" "+r+" "+(-r)+"h"+(w-2*r)+"q"+r+" 0 "+r+" "+r+"v"+(h-r)+"z";
  }
  cfg.bars.forEach(b=>{
    let cy=H-m.b;const bx=X(b.x)+(slot-bw)/2;
    const topIdx=b.segs.map((v,i)=>v>0?i:-1).filter(i=>i>=0).pop();
    b.segs.forEach((v,i)=>{
      const h=(v/y1)*(H-m.t-m.b);
      if(v<=0)return;
      const isTop=i===topIdx;
      let y=cy-h,h2=h;
      if(cy<H-m.b-0.01){y+=1;h2=Math.max(0,h-2);} // 2px surface gap between segments
      const p=sv("path",{d:segPath(bx,y,bw,h2,isTop?Math.min(4,h2/2):0),fill:cv(cfg.cats[i].color)},svg);
      p.addEventListener("pointerenter",()=>{
        allRects.forEach(q=>q.setAttribute("opacity","0.35"));p.setAttribute("opacity","1");
        tip.textContent="";
        const th=document.createElement("div");th.className="th";th.appendChild(txn("step "+b.x));tip.appendChild(th);
        tipRow(tip,"line",cfg.cats[i].color,cfg.cats[i].name,String(v));
        const tr=document.createElement("div");tr.className="row";
        const nm=document.createElement("span");nm.className="nm";nm.appendChild(txn("该步合计"));
        const vv=document.createElement("span");vv.className="vv";
        vv.appendChild(txn(String(b.segs.reduce((a,c)=>a+c,0))));
        tr.appendChild(nm);tr.appendChild(vv);tip.appendChild(tr);
        tip.style.display="block";
        const cx=bx+bw/2,flip=cx>W*0.62;
        tip.style.left=flip?"auto":(cx+12)+"px";
        tip.style.right=flip?(W-cx+12)+"px":"auto";
        tip.style.top=(m.t+4)+"px";
      });
      p.addEventListener("pointerleave",()=>{allRects.forEach(q=>q.setAttribute("opacity","1"));tip.style.display="none";});
      allRects.push(p);
      cy-=h;
    });
  });
}

const RENDER=[];
function renderAll(){RENDER.forEach(f=>f());}
window.addEventListener("resize",()=>{clearTimeout(window.__rz);window.__rz=setTimeout(renderAll,150);});
if(window.matchMedia)window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change",renderAll);
"""

# chart wiring built from DATA (kept separate so DATA stays pure JSON)
JS_WIRE = r"""
"use strict";
(function(){
  const srcColor={},srcN=DATA.src_n;
  DATA.sources.forEach((s,i)=>{srcColor[s]="s"+(i+1);});
  function pts(arr){return DATA.steps.map((s,i)=>[s,arr[i]]);}
  function aPts(key){return DATA.anchors.steps.map((s,i)=>[s,DATA.anchors[key][i]]);}

  const panels=[["overall","整体 (n="+DATA.n_total+")"]].concat(
    DATA.sources.map(s=>[s,s+" (n="+(srcN[s]||"?")+")"]));
  panels.forEach(kv=>{
    const key=kv[0],host=document.getElementById("cv-"+key.replace(/[^A-Za-z0-9]/g,""));
    if(!host)return;
    RENDER.push(()=>lineChart(host,{
      series:[{name:"密集离线评测 (TP1)",color:"s1",pts:pts(DATA.curves[key])}],
      dots:[{name:"训练内锚点 (TP8)",color:"anchor",pts:aPts(key)}],
      xs:DATA.steps,height:205,endLabel:true,
      legendItems:[{name:"密集离线评测 (TP1)",color:"s1",mark:"line"},
                   {name:"训练内锚点 (TP8)",color:"anchor",mark:"dot"}],
    }));
  });

  RENDER.push(()=>stackedBars(document.getElementById("ch-onset"),{
    cats:DATA.sources.map(s=>({name:s,color:srcColor[s]})),
    bars:DATA.onset_steps.map((st,i)=>({x:st,segs:DATA.sources.map(s=>DATA.onset_by_src[s][i])})),
    height:260,
  }));

  RENDER.push(()=>lineChart(document.getElementById("ch-churn"),{
    series:[{name:"逐步翻转率",color:"s1",pts:DATA.churn.steps.map((s,i)=>[s,DATA.churn.flip[i]])}],
    xs:DATA.churn.steps,height:200,endLabel:true,
    refY:DATA.noise_floor,refLabel:"评测噪声底 ≈"+DATA.noise_floor.toFixed(2)+"（训练 TP8 vs 离线 TP1）",
  }));

  const layerNames=DATA.layers.layers;
  const lColor={};layerNames.forEach((l,i)=>{lColor[l]="l"+(i+1);});
  [["acc","ch-lacc","train rollout 准确率（5 步滑动平均）"],
   ["nzadv","ch-lnz","非零 advantage 比例（5 步滑动平均）"]].forEach(cfg=>{
    const host=document.getElementById(cfg[1]);if(!host)return;
    RENDER.push(()=>lineChart(host,{
      series:layerNames.map(l=>({name:l+" (n≈"+DATA.layers.n[l]+")",color:lColor[l],
        pts:DATA.layers.steps.map((s,i)=>[s,DATA.layers[cfg[0]][l][i]])})),
      xs:DATA.layers.steps,height:215,endLabel:false,
      legendItems:layerNames.map(l=>({name:l,color:lColor[l],mark:"line"})),
    }));
  });
  renderAll();
})();
"""


def build_html(d: dict) -> str:
    complete = d["n_done"] >= EXPECTED_STEPS and d["final_step"] == EXPECTED_STEPS
    gen_time = time.strftime("%Y-%m-%d %H:%M %Z")
    final_step = d["final_step"]
    final_overall = d["curves"]["overall"][-1] if d["curves"]["overall"] else None
    base_overall = d["curves"]["overall"][0] if d["curves"]["overall"] else None
    delta = (final_overall - base_overall) if (final_overall is not None and base_overall is not None) else None
    c = d["categories"]
    n_total = d["n_total"]

    banner = "" if complete else (
        f'<div class="banner">⚠ <b>数据未完整</b>：本报告基于已完成的 '
        f'{d["n_done"]}/{EXPECTED_STEPS} 步（评测仍在进行，生成于 {esc(gen_time)}），'
        f'结论均为暂定。</div>')

    hero = f"""
<div class="hero">
  <div><div class="lab">step {final_step} 整体 greedy pass@1</div>
  <div class="num">{pct(final_overall)}</div></div>
  <div class="delta">{'+' if (delta or 0) >= 0 else ''}{pct(delta)} vs step 0 (base {pct(base_overall)})</div>
  <div class="lab">1,557 题固定评测集（MATH-500 / AIME24 / AMC / MinervaMath / OlympiadBench），
  greedy 解码，math_verify 打分；逐 checkpoint 离线重评（vLLM TP1）。</div>
</div>"""

    tiles = f"""
<div class="tiles">
  <div class="tile"><div class="lab">学会样本（稳定 onset &gt; 0）</div>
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
    <div class="sub2">占 {c['never']/max(n_total,1)*100:.1f}%（含 base 即不会且未学会）</div></div>
</div>"""

    # curve panels
    panels = [("overall", "整体")] + [(s, s) for s in d["sources"]]
    cards = []
    for key, name in panels:
        cid = "cv-" + "".join(ch if ch.isalnum() else "" for ch in key)
        cards.append(f'<div class="card"><h3>{esc(name)}</h3>'
                     f'<p class="sub">greedy pass@1 · 蓝线=离线密集评测 · 红点=训练内锚点（ground truth）</p>'
                     f'<div class="chart" id="{cid}"></div></div>')
    curves_grid = f'<div class="grid2">{"".join(cards)}</div>'

    # tables
    srcs = d["sources"]
    tbl_curves = table(
        ["step", "overall"] + srcs,
        [[st, pct(d["curves"]["overall"][i])] + [pct(d["curves"][s][i]) for s in srcs]
         for i, st in enumerate(d["steps"])],
        "密集离线评测（TP1）逐步 pass@1；step 0 取自训练内 anchor 0")
    tbl_anchors = table(
        ["step", "overall"] + srcs,
        [[st, pct(d["anchors"]["overall"][i])] +
         [pct(d["anchors"][s][i]) for s in srcs]
         for i, st in enumerate(d["anchors"]["steps"])],
        "训练 loop 内 validation（TP8 rollout，ground truth 锚点）")
    tbl_onset = table(
        ["step"] + srcs + ["合计"],
        [[st] + [d["onset_by_src"][s][i] for s in srcs]
         + [sum(d["onset_by_src"][s][i] for s in srcs)]
         for i, st in enumerate(d["onset_steps"])],
        "各 step 首次稳定答对的样本数（按评测集分层）")
    tbl_churn = table(
        ["step", "flip rate"],
        [[st, pct(f)] for st, f in zip(d["churn"]["steps"], d["churn"]["flip"])],
        "相邻 step 间逐样本正误翻转率（greedy）")
    lay = d["layers"]
    tbl_lacc = table(
        ["step"] + lay["layers"],
        [[st] + [pct(lay["acc"][l][i]) for l in lay["layers"]]
         for i, st in enumerate(lay["steps"])],
        "train rollout 各难度层准确率（5 步滑动平均）")
    tbl_lnz = table(
        ["step"] + lay["layers"],
        [[st] + [pct(lay["nzadv"][l][i]) for l in lay["layers"]]
         for i, st in enumerate(lay["steps"])],
        "train rollout 各难度层非零 advantage 比例（5 步滑动平均）")

    cat_rows = [
        ["始终正确", c["always"], f"{c['always']/max(n_total,1)*100:.1f}%",
         "step 0 即答对、之后稳定正确、末步仍对（onset = 0）"],
        ["学会", c["learned"], f"{c['learned']/max(n_total,1)*100:.1f}%",
         "step 0 答错，之后达到稳定正确（onset 后 ≥80% 步骤保持正确）"],
        ["— 其中掌握不牢", c["unstable"], f"{c['unstable']/max(n_total,1)*100:.1f}%",
         "学会的样本中 onset 后平均正确率 < 0.9（子集）"],
        ["遗忘", c["lost"], f"{c['lost']/max(n_total,1)*100:.1f}%", "step 0 答对，末步答错"],
        ["base 正确但波动", c["flaky"], f"{c['flaky']/max(n_total,1)*100:.1f}%",
         "step 0 答对、末步仍对，但中间未达到稳定正确"],
        ["始终未稳定掌握", c["never"], f"{c['never']/max(n_total,1)*100:.1f}%",
         "step 0 答错且从未达到稳定正确"],
    ]
    tbl_cats = table(["类别", "样本数", "占比", "定义"], cat_rows,
                     f"逐样本 onset 分类（n={n_total}，stay_frac=0.8；"
                     f"「掌握不牢」为「学会」的子集，其余四类互斥且穷尽）")
    tbl_onset_src = table(
        ["评测集", "学会样本数", "中位 onset step", "平均 onset step"],
        [[r["src"], r["n"], pct(r["median"], 1), pct(r["mean"], 1)]
         for r in d["onset_src_stats"]],
        "分评测集的学会样本 onset 统计")

    data_json = json.dumps(d, ensure_ascii=False, separators=(",", ":"))

    body = f"""
<div class="wrap">
  <h1>EXP-004-math · seed42 · 逐步 checkpoint 密集离线评测</h1>
  <p class="meta">Qwen2.5-Math-1.5B · GRPO natural 全量 7,500 题 1 epoch（58 steps） ·
    生成于 {esc(gen_time)} · 已完成 {d['n_done']}/{EXPECTED_STEPS} 步</p>
  <p class="meta">实验文档：<code>{esc(DOC_PATH)}</code></p>
  {banner}
  {hero}
  {tiles}

  <h2>1 · 逐步 pass@1 曲线（小倍数图）</h2>
  <p class="sub">蓝线为 58 个逐步 checkpoint 的离线重评（vLLM TP1 greedy）；红点为训练 loop 内
    validation 锚点（TP8，视为 ground truth）。两者系统性一致即口径可信；hover 或键盘 ←/→ 查看各 step 数值。</p>
  {curves_grid}
  <details><summary>表视图：密集评测逐步数值</summary>{tbl_curves}</details>
  <details><summary>表视图：训练内锚点</summary>{tbl_anchors}</details>

  <h2>2 · 逐样本 onset 分类</h2>
  <p class="sub">onset = 首次稳定答对的 step（之后 ≥80% 步骤保持正确）。</p>
  <div class="card">{tbl_cats}<div style="height:10px"></div>{tbl_onset_src}</div>

  <h2>3 · onset 步分布（按评测集堆叠）</h2>
  <p class="sub">每个 step 首次稳定答对的样本数；hover 查看分集计数。</p>
  <div class="card"><div class="chart" id="ch-onset"></div></div>
  <details><summary>表视图：onset 直方图数据</summary>{tbl_onset}</details>

  <h2>4 · 逐步 churn（噪声底对照）</h2>
  <p class="sub">相邻 checkpoint 间逐样本正误翻转率。参考线为评测噪声底 ≈{NOISE_FLOOR:.2f}
    （greedy 下训练 TP8 与离线 TP1 的 kernel 归约差异导致，见实验文档 §口径校准）；超出部分才是真实动态。</p>
  <div class="card"><div class="chart" id="ch-churn"></div></div>
  <details><summary>表视图：逐步翻转率</summary>{tbl_churn}</details>

  <h2>5 · 训练侧难度层动态</h2>
  <p class="sub">训练 rollout（每 step 128 题 × 8 采样）按 <code>difficulty_layer</code> 分层：
    左=准确率，右=非零 advantage 比例（GRPO 有效梯度信号占比）。颜色按难度 ordinal 蓝阶：浅=easy → 深=intractable。</p>
  <div class="grid2">
    <div class="card"><h3>rollout 准确率</h3><div class="chart" id="ch-lacc"></div></div>
    <div class="card"><h3>非零 advantage 比例</h3><div class="chart" id="ch-lnz"></div></div>
  </div>
  <details><summary>表视图：各层准确率</summary>{tbl_lacc}</details>
  <details><summary>表视图：各层非零 advantage 比例</summary>{tbl_lnz}</details>

  <h2>口径与校准</h2>
  <div class="card" style="font-size:13px">
    <ul>
      <li><b>数据</b>：5 个官方 test parquet（MATH-500 500 / AIME24 30 / AMC 83 / MinervaMath 272 /
        OlympiadBench 672，合计 1,557），同训练 <code>filter_overlong_prompts=True</code> 口径
        （olympiadbench 674→672）。</li>
      <li><b>解码</b>：greedy（T=0 / top_p=1 / top_k=-1 / min_p=0 / n=1），max_response_length=3072，
        chat template 后 token id 直送 vLLM；stop = <code>&lt;|endoftext|&gt;</code> /
        <code>&lt;|im_end|&gt;</code>。</li>
      <li><b>打分</b>：<code>verl.utils.reward_score.math_verify.compute_score</code>（与训练同路由）。</li>
      <li><b>稳定 ID</b>：<code>sample_id</code> 由训练 dump 的 (data_source, index) 回连；
        <code>trajectory_id = make_trajectory_id(sample_id, step, 0)</code>。</li>
      <li><b>校准（step 58 对照训练 dump）</b>：逐样本 score 一致率 94.2%（1,466/1,557）；
        91 个翻转样本 45 降 46 升，无方向性偏差；整体 pass@1 0.4650 vs 训练 0.463（+0.002）；
        各集最大 |Δ|≤0.033（AIME n=30，±1 题）。文本逐字一致率仅 24.9%——TP8→TP1 kernel 归约
        顺序差异在长生成中级联，构成 ~6% 逐步翻转的噪声底；聚合指标无系统偏差。</li>
    </ul>
  </div>

  <footer>
    产物根：<code>{esc(DEFAULT_ROOT)}</code><br>
    复现：<code>python3 scripts/analyze_math_exp004_dense.py</code> ·
    <code>python3 scripts/report_math_exp004_dense.py</code><br>
    图表规范：dataviz skill 参考调色板（预验证值）；悬停/键盘方向键查看数值，所有图表均有表视图。
  </footer>
</div>
<script>const DATA={data_json};</script>
<script>{JS_WIRE}</script>
"""

    return ("<!DOCTYPE html>\n<html lang=\"zh-CN\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
            f"<title>EXP-004-math seed42 密集评测报告</title>\n<style>{CSS}</style>\n"
            "</head>\n<body>\n"
            f"<script>{JS}</script>\n"
            f"{body}</body>\n</html>\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifacts-root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = Path(args.artifacts_root)
    out = Path(args.out) if args.out else root / "reports" / "dense_eval" / "exp004_dense_report.html"

    d = build_data(root)
    html_text = build_html(d)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_text, encoding="utf-8")  # single bulk write (Alluxio FUSE safe)
    print(f"wrote {out} ({len(html_text)/1024:.0f} KiB, steps={d['n_done']}, final={d['final_step']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
