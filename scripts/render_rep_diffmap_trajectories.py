#!/usr/bin/env python3
"""Render EXP-006-rep-diffmap P0c: feature training-dynamics figure (self-contained HTML).

Panels: (A) feature 1614 firing, (B) difficulty-positive block, (C) difficulty-negative
block, (D) 1614 hard-pool minus easy-pool gap. Six EXP-005a seed42 arms; matched-control
arms dashed. natural_size_matched_hard truncated at step 37 (readout run interrupted) —
annotated, not hidden.
"""
import json
import sys

TR = json.load(open(sys.argv[1]))
OUT = sys.argv[2]

ARMS = [  # (key, label, hue, focal?)
    ("easy_only", "easy_only", "#2a78d6", True),
    ("frontier_only", "frontier_only", "#1baf7a", True),
    ("hard_only", "hard_only", "#eda100", True),
    ("natural_size_matched_easy", "matched·easy", "#008300", False),
    ("natural_size_matched_frontier", "matched·frontier", "#4a3aa7", False),
    ("natural_size_matched_hard", "matched·hard", "#e34948", False),
]
DARK = {"#2a78d6": "#3987e5", "#1baf7a": "#199e70", "#eda100": "#c98500",
        "#008300": "#008300", "#4a3aa7": "#9085e9", "#e34948": "#e66767"}

series = []
for key, label, hue, focal in ARMS:
    rows = TR[key]
    s = key.replace("natural_size_matched_", "nsm_")
    series.append({
        "key": key, "label": label, "hueLight": hue, "hueDark": DARK[hue], "focal": focal,
        "steps": [r["step"] for r in rows],
        "f1614": [r["f1614"] for r in rows],
        "up": [r["up_block"] for r in rows],
        "down": [r["down_block"] for r in rows],
        "d1614": [r["f1614_hard_pool"] - r["f1614_easy_pool"] for r in rows],
        "trunc": rows[-1]["step"] if rows[-1]["step"] < 116 else None,
    })
base = TR["base"][0]
BASE = {"f1614": base["f1614"], "up": base["up_block"], "down": base["down_block"],
        "d1614": base["f1614_hard_pool"] - base["f1614_easy_pool"]}

html = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>EXP-006 · 难度特征训练动态（feature 1614 与难度块）</title>
<style>
:root {
  --surface:#fcfcfb; --page:#f9f9f7; --text1:#0b0b0b; --text2:#52514e; --muted:#898781;
  --grid:#e1e0d9; --baseline:#c3c2b7; --border:rgba(11,11,11,.10);
}
@media (prefers-color-scheme: dark) {
  :root { --surface:#1a1a19; --page:#0d0d0d; --text1:#fff; --text2:#c3c2b7;
          --grid:#2c2c2a; --baseline:#383835; --border:rgba(255,255,255,.10); }
}
body { margin:0; background:var(--page); color:var(--text1);
       font:14px/1.6 system-ui,-apple-system,"Segoe UI","PingFang SC",sans-serif; }
.wrap { max-width:980px; margin:0 auto; padding:28px 22px 70px; }
h1 { font-size:21px; margin:0 0 4px; }
.sub { color:var(--text2); font-size:13.5px; margin:0 0 6px; }
.cov { color:var(--muted); font-size:12.5px; margin:0 0 14px; }
.card { background:var(--surface); border:1px solid var(--border); border-radius:10px;
        padding:16px 18px 10px; margin-top:16px; }
.card h2 { font-size:14.5px; margin:0; font-weight:650; }
.card .cap { color:var(--muted); font-size:12px; margin:2px 0 6px; }
.legend { display:flex; flex-wrap:wrap; gap:14px; margin:8px 0 2px; font-size:12.5px; color:var(--text2);}
.legend .k { display:inline-flex; align-items:center; gap:6px; }
.legend svg { width:22px; height:8px; }
svg text { font:11px system-ui,sans-serif; fill:var(--muted); }
#tooltip { position:fixed; pointer-events:none; z-index:9; display:none; background:var(--surface);
  color:var(--text1); border:1px solid var(--border); border-radius:8px; padding:7px 10px;
  box-shadow:0 4px 14px rgba(0,0,0,.14); font-size:12px; }
#tooltip .tv { font-weight:650; font-size:14px; }
#tooltip .tr { display:flex; align-items:center; gap:6px; margin-top:2px; }
#tooltip .tr .sw { width:14px; height:2px; border-radius:1px; }
#tooltip .tr .v { margin-left:auto; font-variant-numeric:tabular-nums; font-weight:600; color:var(--text1);}
.note { color:var(--text2); font-size:12.5px; margin-top:14px; }
details summary { cursor:pointer; color:var(--text2); font-size:13px; }
table { border-collapse:collapse; font-size:12px; margin-top:8px; width:100%; background:var(--surface); }
th,td { border-bottom:1px solid var(--grid); padding:4px 8px; text-align:right; font-variant-numeric:tabular-nums;}
th:first-child,td:first-child { text-align:left; }
</style>
</head>
<body><div class="wrap">
<h1>EXP-006 · 难度特征训练动态</h1>
<p class="sub">feature 1614 与难度两特征块在 EXP-005a 六臂 seed42 RL 训练轨迹上的 firing（逐 checkpoint，bank 语料 readout，241 状态网格的已完成部分）</p>
<p class="cov">覆盖：5 臂全轨迹（step 1→116，步长 3）；natural_size_matched_hard 截尾于 step 37（readout run 中断，图中如实断线不外推）；base 参考为灰色虚线。</p>
<div class="legend" id="legend"></div>
<div id="charts"></div>
<details><summary>表视图 · 终点值与全程均值（readout 边界内）</summary><div id="tbl"></div></details>
<p class="note">口径：readout 为 bank 5,570 响应中 discovery split（514 题 × 2 响应，128-token 窗）的逐题 firing；难度快 = 9 特征均值（1614/1719/1460/2235/1349/1482/1027/1424/775），难度慢 = 7 特征均值（603/266/985/278/1666/535/1208）。SAE 精度边界 delta_nmse≈5：方向与排序可信，精细数值受限。</p>
</div>
<div id="tooltip"></div>
<script>
var BASE = __BASE__, SERIES = __SERIES__;
var XPAD = {l:44, r:118, t:12, b:30};
function cssv(n){ return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }
function panel(host, title, cap, metric, fmt) {
  var card = document.createElement('div'); card.className='card';
  var h=document.createElement('h2'); h.textContent=title; card.appendChild(h);
  var c=document.createElement('p'); c.className='cap'; c.textContent=cap; card.appendChild(c);
  var W=920,H=260,innerW=W-XPAD.l-XPAD.r,innerH=H-XPAD.t-XPAD.b;
  var svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
  svg.setAttribute('viewBox','0 0 '+W+' '+H); svg.style.width='100%'; svg.style.display='block';
  card.appendChild(svg);
  var xs=function(s){ return XPAD.l + (s/116)*innerW; };
  var vals=[]; SERIES.forEach(function(s){ s[metric].forEach(function(v){ vals.push(v); }); });
  vals.push(BASE[metric]);
  var lo=Math.min.apply(null,vals), hi=Math.max.apply(null,vals);
  var pad=(hi-lo)*0.12||0.05; lo-=pad; hi+=pad;
  var stepY=mkstep(hi-lo);
  lo=Math.floor(lo/stepY)*stepY; hi=Math.ceil(hi/stepY)*stepY;
  var ys=function(v){ return XPAD.t + innerH - (v-lo)/(hi-lo)*innerH; };
  for(var v=lo; v<=hi+1e-9; v+=stepY){
    var g=line(svg,XPAD.l,ys(v),XPAD.l+innerW,ys(v),cssv('--grid'),1);
    var t=txt(svg,XPAD.l-6,ys(v)+3.5,String(fmt(v)),'end'); }
  line(svg,XPAD.l,ys(BASE[metric]),XPAD.l+innerW,ys(BASE[metric]),cssv('--baseline'),1,'4 3');
  var bt=txt(svg,XPAD.l+4,ys(BASE[metric])-4,'base '+fmt(BASE[metric]),null); bt.setAttribute('fill',cssv('--text2'));
  [0,25,50,75,100,116].forEach(function(s){ var t=txt(svg,xs(s),XPAD.t+innerH+15,String(s),'middle'); });
  var xt=txt(svg,XPAD.l+innerW,XPAD.t+innerH+15- 14 ,'','');
  var stepsX=txt(svg,XPAD.l+innerW, XPAD.t+innerH+28,'trainer step','end'); stepsX.setAttribute('fill',cssv('--muted'));
  var dark=matchMedia('(prefers-color-scheme: dark)').matches;
  SERIES.forEach(function(s,i){
    var col= dark? s.hueDark : s.hueLight;
    var d=''; for(var j=0;j<s.steps.length;j++) d+=(j?'L':'M')+xs(s.steps[j]).toFixed(1)+' '+ys(s[metric][j]).toFixed(1)+' ';
    var p=document.createElementNS('http://www.w3.org/2000/svg','path');
    p.setAttribute('d',d); p.setAttribute('fill','none'); p.setAttribute('stroke',col);
    p.setAttribute('stroke-width',2); p.setAttribute('stroke-linejoin','round'); p.setAttribute('stroke-linecap','round');
    if(!s.focal) p.setAttribute('stroke-dasharray','5 3');
    svg.appendChild(p);
  });
  // endpoint direct labels（relief：黄/碧浅色对比），防重叠简单错位
  var ends=SERIES.map(function(s){ var dark=matchMedia('(prefers-color-scheme: dark)').matches;
    return {s:s, v:s[metric][s[metric].length-1], col: dark? s.hueDark: s.hueLight}; });
  ends.sort(function(a,b){ return a.v-b.v; });
  var lastY=-99;
  ends.forEach(function(e){
    var y=ys(e.v); if(y-lastY<11) y=lastY-11+0; lastY=y;
    var t=txt(svg,xs(116)+6,y+3.5,e.s.label,null); t.setAttribute('fill',cssv('--text2'));
  });
  host.appendChild(card);
  svg._cfg={metric:metric, xs:xs, ys:ys, fmt:fmt, lo:lo, hi:hi, title:title};
  svg.addEventListener('pointermove', hover); svg.addEventListener('pointerleave', hideTip);
}
function line(svg,x1,y1,x2,y2,stroke,w,dash){ var l=document.createElementNS('http://www.w3.org/2000/svg','line');
  l.setAttribute('x1',x1);l.setAttribute('y1',y1);l.setAttribute('x2',x2);l.setAttribute('y2',y2);
  l.setAttribute('stroke',stroke);l.setAttribute('stroke-width',w); if(dash)l.setAttribute('stroke-dasharray',dash);
  svg.appendChild(l); return l; }
function txt(svg,x,y,s,anchor){ var t=document.createElementNS('http://www.w3.org/2000/svg','text');
  t.setAttribute('x',x);t.setAttribute('y',y); if(anchor)t.setAttribute('text-anchor',anchor);
  t.textContent=s; svg.appendChild(t); return t; }
function mkstep(range){ var raw=range/4; var mag=Math.pow(10,Math.floor(Math.log10(raw)));
  for(var k=1;k<=10;k++){ if(raw<=k*mag) return k*mag; } return mag; }
var tip=document.getElementById('tooltip');
function nearest(stepList, s){ var best=0,bd=1e9; stepList.forEach(function(v,i){ var d=Math.abs(v-s); if(d<bd){bd=d;best=i;} }); return best; }
function hover(ev){
  var svg=this, cfg=svg._cfg, rect=svg.getBoundingClientRect();
  var scale=920/rect.width;
  var sx=(ev.clientX-rect.left)*scale, x=(sx-XPAD.l)/(920-XPAD.l-XPAD.r)*116;
  x=Math.max(1,Math.min(116,x));
  var dark=matchMedia('(prefers-color-scheme: dark)').matches;
  var rows=SERIES.map(function(s){
    var i=(cfg.metric==='d1614')? nearest(s.steps,x) : nearest(s.steps,x);
    return {s:s, v:s[cfg.metric][i], st:s.steps[i]}; });
  tip.innerHTML='';
  var t0=document.createElement('div'); t0.className='tv'; 
  tip.appendChild(t0);
  rows.sort(function(a,b){ return b.v-a.v; });
  rows.forEach(function(r){
    var tr=document.createElement('div'); tr.className='tr';
    var sw=document.createElement('span'); sw.className='sw';
    sw.style.background= dark? r.s.hueDark : r.s.hueLight;
    var nm=document.createTextNode(r.s.label+' @'+r.st);
    var vv=document.createElement('span'); vv.className='v'; vv.textContent=cfg.fmt(r.v);
    tr.appendChild(sw); tr.appendChild(nm); tr.appendChild(vv); tip.appendChild(tr); });
  tip.style.display='block';
  var x2=ev.clientX+14, y2=ev.clientY+14, r2=tip.getBoundingClientRect();
  if(x2+r2.width>innerWidth-10) x2=ev.clientX-r2.width-14;
  if(y2+r2.height>innerHeight-10) y2=ev.clientY-r2.height-14;
  tip.style.left=x2+'px'; tip.style.top=y2+'px';
  t0.textContent=cfg.title;
}
function hideTip(){ tip.style.display='none'; }
(function(){ // legend（color follows entity；matched 对照臂以虚线区分）
  var dark=matchMedia('(prefers-color-scheme: dark)').matches;
  var lg=document.getElementById('legend');
  SERIES.forEach(function(s){
    var k=document.createElement('span'); k.className='k';
    var svgk=document.createElementNS('http://www.w3.org/2000/svg','svg');
    svgk.setAttribute('viewBox','0 0 22 8');
    var ln=document.createElementNS('http://www.w3.org/2000/svg','line');
    ln.setAttribute('x1',1); ln.setAttribute('y1',4); ln.setAttribute('x2',21); ln.setAttribute('y2',4);
    ln.setAttribute('stroke', dark? s.hueDark : s.hueLight); ln.setAttribute('stroke-width',2.5);
    if(!s.focal) ln.setAttribute('stroke-dasharray','5 3');
    svgk.appendChild(ln); k.appendChild(svgk);
    k.appendChild(document.createTextNode(s.label));
    lg.appendChild(k);
  });
})();
var f4=function(v){ return v.toFixed(4); }, f3=function(v){ return v.toFixed(3); };
var host=document.getElementById('charts');
panel(host,'A · feature 1614 firing（全题池均值）','机制链 target：base 0.4835，随各臂训练如何移动','f1614',f4);
panel(host,'B · 难度正极块均值（firing，9 特征）','1614/1719/1460/2235/1349/1482/1027/1424/775——base 层 firing 随难度升','up',f4);
panel(host,'C · 难度负极块均值（firing，7 特征）','603/266/985/278/1666/535/1208——base 层 firing 随难度降','down',f4);
panel(host,'D · 难度差 Δ1614（hard 池 − easy 池）','1614 的难度轴斜率是否被训练改变：正=难度判别性增强','d1614',f4);
// 表视图
(function(){ var h=document.getElementById('tbl');
  var t=document.createElement('table'), thead='<tr><th>臂</th><th>111/116 覆盖</th><th>1614 终值</th><th>1614 全程均值</th><th>正极块终值</th><th>负极块终值</th><th>Δ1614 终值</th></tr>';
  t.innerHTML=thead+SERIES.map(function(s){
    var n=s.f1614.length, last=n-1;
    return '<tr><td>'+s.label+'</td><td>'+(s.trunc?('截尾@'+s.trunc):'40/40')+'</td><td>'+f4(s.f1614[last])+'</td><td>'+f4(s.f1614.reduce(function(a,b){return a+b;},0)/n)+'</td><td>'+f4(s.up[last])+'</td><td>'+f4(s.down[last])+'</td><td>'+f4(s.d1614[last])+'</td></tr>';
  }).join('');
  h.appendChild(t); })();
</script>
</body></html>
"""
html = html.replace("__SERIES__", json.dumps(series, ensure_ascii=False))
html = html.replace("__BASE__", json.dumps(BASE))
open(OUT, "w", encoding="utf-8").write(html)
print("written", OUT)
