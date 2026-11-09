#!/usr/bin/env python3
"""EXP-006-rep-diffmap P0c-2: per-feature x per-difficulty-layer dynamics figure.

Small multiples: one mini panel per union feature (each layer's literal top-10);
each panel has 4 lines = difficulty layers, y = firing on that layer's discovery
questions, x = trainer step, value = pooled mean over the three focal arms
(easy_only/frontier_only/hard_only; arm spread <1% per P0c). natural_size_matched
arms excluded from lines, available via the P0c data file.
"""
import json
import sys

D = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
LAYERS = ["easy", "frontier-easy", "frontier-hard", "hard"]
HUES = {"easy": "#2a78d6", "frontier-easy": "#1baf7a", "frontier-hard": "#eda100", "hard": "#008300"}
HUES_DARK = {"easy": "#3987e5", "frontier-easy": "#199e70", "frontier-hard": "#c98500", "hard": "#008300"}
ARM_POOL = ["easy_only", "frontier_only", "hard_only"]

# 面板排序：base 层（全池）firing 降序
traj = D["traj"]
base0 = traj["base"]["0"]
union = sorted(D["union"], key=lambda f: -sum(base0[l][D["union"].index(f)] for l in LAYERS) / 4)
panels = []
for f in union:
    i = D["union"].index(f)
    series = []
    for l in LAYERS:
        steps = sorted(int(s) for s in traj["easy_only"] if s != "0")
        vals = []
        for s in steps:
            per_arm = [traj[a][str(s)][l][i] for a in ARM_POOL if str(s) in traj[a]]
            vals.append(sum(per_arm) / len(per_arm))
        series.append({"layer": l, "steps": steps, "vals": vals,
                       "base": base0[l][i]})
    panels.append({"feature": f, "series": series})

html = """<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="UTF-8">
<title>EXP-006 · 不同难度题目激活特征的训练动态</title>
<style>
:root { --surface:#fcfcfb; --page:#f9f9f7; --text1:#0b0b0b; --text2:#52514e; --muted:#898781;
  --grid:#e1e0d9; --baseline:#c3c2b7; --border:rgba(11,11,11,.10); }
@media (prefers-color-scheme: dark) {
  :root { --surface:#1a1a19; --page:#0d0d0d; --text1:#fff; --text2:#c3c2b7; --muted:#898781;
    --grid:#2c2c2a; --baseline:#383835; --border:rgba(255,255,255,.10); } }
body { margin:0; background:var(--page); color:var(--text1);
  font:14px/1.6 system-ui,-apple-system,"Segoe UI","PingFang SC",sans-serif; }
.wrap { max-width:1100px; margin:0 auto; padding:28px 22px 70px; }
h1 { font-size:21px; margin:0 0 4px; }
.sub { color:var(--text2); font-size:13.5px; }
.legend { display:flex; flex-wrap:wrap; gap:16px; margin:12px 0 4px; font-size:12.5px; color:var(--text2); }
.legend .k { display:inline-flex; align-items:center; gap:6px; }
.grid { display:grid; grid-template-columns:repeat(3, 1fr); gap:14px; margin-top:14px; }
@media (max-width:820px){ .grid { grid-template-columns:1fr; } }
.card { background:var(--surface); border:1px solid var(--border); border-radius:10px; padding:10px 10px 6px; }
.card h2 { font-size:13px; margin:0 0 2px; font-weight:650; font-variant-numeric:tabular-nums; }
.card .cap { color:var(--muted); font-size:11px; margin:0 0 4px; min-height:26px; }
svg text { font:10px system-ui,sans-serif; fill:var(--muted); }
#tooltip { position:fixed; pointer-events:none; z-index:9; display:none; background:var(--surface);
  color:var(--text1); border:1px solid var(--border); border-radius:8px; padding:7px 10px;
  box-shadow:0 4px 14px rgba(0,0,0,.14); font-size:12px; }
#tooltip .tv { font-weight:650; font-size:14px; }
#tooltip .tr { display:flex; align-items:center; gap:6px; margin-top:2px; }
#tooltip .tr .sw { width:14px; height:2px; border-radius:1px; }
#tooltip .tr .v { margin-left:auto; font-variant-numeric:tabular-nums; font-weight:600; }
.note { color:var(--text2); font-size:12.5px; margin-top:16px; }
</style></head>
<body><div class="wrap">
<h1>不同难度题目激活特征的训练动态</h1>
<p class="sub">每个小面板 = 一个特征（四难度层字面激活 top-10 的并集，11 个）；四条线 = 题目按难度取样后的 firing；x = RL 训练步（步长 3 抽样至 116）。线值为 easy_only / frontier_only / hard_only 三 focal 臂的均值（臂间差 &lt;1%，见 P0c）。base 步虚线为该层起点。</p>
<div class="legend" id="legend"></div>
<div class="grid" id="grid"></div>
<p class="note">读法：1614 面板中 hard 线（绿）全程高于 easy 线（蓝）约 0.4，且训练不改变这个层间结构——这就是"难度签名是 prompt 驱动"的动态视图。SAE 精度边界 delta_nmse≈5：层间差与排序可信，精细数值受限。natural_size_matched 对照臂（含截尾的 matched·hard@37）在 P0c 数据文件中， omitted 以保持面板可读。</p>
</div><div id="tooltip"></div>
<script>
var PANELS = __PANELS__, LAYERS = __LAYERS__, HUES = __HUES__, HUES_DARK = __HUES_DARK__;
function cssv(n){ return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }
function isDark(){ return matchMedia('(prefers-color-scheme: dark)').matches; }
var tip=document.getElementById('tooltip');
// legend
(function(){ var lg=document.getElementById('legend'), dark=isDark();
  LAYERS.forEach(function(l){
    var k=document.createElement('span'); k.className='k';
    var sv=document.createElementNS('http://www.w3.org/2000/svg','svg'); sv.setAttribute('viewBox','0 0 22 8');
    var ln=document.createElementNS('http://www.w3.org/2000/svg','line');
    ln.setAttribute('x1',1);ln.setAttribute('y1',4);ln.setAttribute('x2',21);ln.setAttribute('y2',4);
    ln.setAttribute('stroke', dark? HUES_DARK[l] : HUES[l]); ln.setAttribute('stroke-width',2.5);
    var dk=document.createElementNS('http://www.w3.org/2000/svg','circle');
    dk.setAttribute('cx',19);dk.setAttribute('cy',4);dk.setAttribute('r',3);
    dk.setAttribute('fill', dark? HUES_DARK[l] : HUES[l]);
    dk.setAttribute('stroke', cssv('--surface')); dk.setAttribute('stroke-width',1.5);
    sv.appendChild(ln); sv.appendChild(dk); k.appendChild(sv);
    k.appendChild(document.createTextNode(l)); lg.appendChild(k);
  });
})();
var CAPS = __CAPS__;
PANELS.forEach(function(p, pi){
  var host=document.getElementById('grid');
  var card=document.createElement('div'); card.className='card';
  var h=document.createElement('h2'); h.textContent='feature '+p.feature; card.appendChild(h);
  var c=document.createElement('p'); c.className='cap'; c.textContent=CAPS[p.feature]||''; card.appendChild(c);
  var W=330,H=170,XP={l:36,r:74,t:8,b:22}, iw=W-XP.l-XP.r, ih=H-XP.t-XP.b;
  var svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
  svg.setAttribute('viewBox','0 0 '+W+' '+H); svg.style.width='100%'; svg.style.display='block';
  var dark=isDark();
  var vals=[]; p.series.forEach(function(s){ vals=vals.concat(s.vals, [s.base]); });
  var lo=Math.min.apply(null,vals), hi=Math.max.apply(null,vals);
  lo=Math.max(0, lo-(hi-lo)*0.08||0); hi+= (hi-lo)*0.08 || 0.02;
  var rowstep=(function(){ var raw=(hi-lo)/4, mag=Math.pow(10,Math.floor(Math.log10(raw)));
    for(var k2=1;k2*mag<raw;k2++){} return Math.max(1,k2)*mag; })();
  var nsteps=Math.max(1, Math.round((hi-lo)/rowstep)); lo=hi-rowstep*nsteps;
  var xs=function(s){ return XP.l + (s/116)*iw; },
      ys=function(v){ return XP.t + ih - (v-lo)/(hi-lo||1)*ih; };
  for(var i2=0;i2<=nsteps;i2++){ var v2=lo+rowstep*i2;
    var g=document.createElementNS('http://www.w3.org/2000/svg','line');
    g.setAttribute('x1',XP.l);g.setAttribute('y1',ys(v2));g.setAttribute('x2',XP.l+iw);g.setAttribute('y2',ys(v2));
    g.setAttribute('stroke',cssv('--grid'));svg.appendChild(g);
    var t2=document.createElementNS('http://www.w3.org/2000/svg','text');
    t2.setAttribute('x',XP.l-5);t2.setAttribute('y',ys(v2)+3);t2.setAttribute('text-anchor','end');
    t2.textContent=v2.toFixed(2);svg.appendChild(t2);
  }
  [0,58,116].forEach(function(s){ var t3=document.createElementNS('http://www.w3.org/2000/svg','text');
    t3.setAttribute('x',xs(s));t3.setAttribute('y',XP.t+ih+14);t3.setAttribute('text-anchor','middle');
    t3.textContent=s;svg.appendChild(t3); });
  p.series.forEach(function(s,si){
    var col= dark? HUES_DARK[s.layer] : HUES[s.layer];
    var d=''; s.steps.forEach(function(st,j){ d+=(j?'L':'M')+xs(st).toFixed(1)+' '+ys(s.vals[j]).toFixed(1)+' '; });
    var path=document.createElementNS('http://www.w3.org/2000/svg','path');
    path.setAttribute('d',d);path.setAttribute('fill','none');path.setAttribute('stroke',col);
    path.setAttribute('stroke-width',2);path.setAttribute('stroke-linecap','round');svg.appendChild(path);
    // base 起点参考（该层）水平短线
    var bl=document.createElementNS('http://www.w3.org/2000/svg','line');
    bl.setAttribute('x1',xs(1));bl.setAttribute('x2',xs(20));bl.setAttribute('y1',ys(s.base));
    bl.setAttribute('y2',ys(s.base));bl.setAttribute('stroke',col);bl.setAttribute('stroke-dasharray','2 2');
    bl.setAttribute('stroke-width',1); svg.appendChild(bl);
    // endpoint dot + 直接标注（relief：aqua/yellow 浅色对比 + 端点即身份）
    var cx=xs(s.steps[s.steps.length-1]), cy=ys(s.vals[s.vals.length-1]);
    var end=document.createElementNS('http://www.w3.org/2000/svg','circle');
    end.setAttribute('cx',cx);end.setAttribute('cy',cy);end.setAttribute('r',3);
    end.setAttribute('fill',col);end.setAttribute('stroke',cssv('--surface'));end.setAttribute('stroke-width',1.5);
    svg.appendChild(end);
  });
  // 直接标注：终点值排布防叠（层名放图例，端点只标数值+短横）；4 系列端点接近时错位
  var ends=p.series.map(function(s){ return {s:s, y:ys(s.vals[s.vals.length-1]), v:s.vals[s.vals.length-1]};
  }).sort(function(a,b){ return a.y-b.y; });
  var lastY=-99, named=0;
  ends.forEach(function(e){
    var y=e.y; if(y-lastY<9) y=lastY+9; lastY=y;
    var tx=document.createElementNS('http://www.w3.org/2000/svg','text');
    var dark2=isDark(); var col2= dark2? HUES_DARK[e.s.layer] : HUES[e.s.layer];
    tx.setAttribute('x',xs(116)+6);tx.setAttribute('y',y+3);
    tx.textContent=e.v.toFixed(3); svg.appendChild(tx);
    // 第一次端点旁附带层短名
    if(named<4){ var lx=document.createElementNS('http://www.w3.org/2000/svg','text');
      lx.setAttribute('x',xs(116)+6);lx.setAttribute('y',y-7);
      lx.textContent=e.s.layer.replace('frontier-','f.')+' ';
      lx.setAttribute('fill',col2); svg.appendChild(lx); named++; }
  });
  card.appendChild(svg); host.appendChild(card);
  svg._p={f:p.feature, series:p.series, xs:xs, ys:ys, lo:lo, hi:hi};
  svg.addEventListener('pointermove', hover); svg.addEventListener('pointerleave', function(){ tip.style.display='none'; });
});
function nearestStep(steps, s){ var b=0, bd=1e9; steps.forEach(function(v,i){ var dd=Math.abs(v-s); if(dd<bd){bd=dd;b=i;} }); return b; }
function hover(ev){
  var svg=this, info=svg._p, rect=svg.getBoundingClientRect(), scale=330/rect.width;
  var x=( (ev.clientX-rect.left)*scale - 36 )/(330-36-74)*116;
  x=Math.max(1,Math.min(116,x));
  tip.innerHTML='';
  var t0=document.createElement('div'); t0.className='tv'; tip.appendChild(t0);
  var dark=isDark();
  info.series.forEach(function(s){
    var i=nearestStep(s.steps, x);
    var tr=document.createElement('div'); tr.className='tr';
    var sw=document.createElement('span'); sw.className='sw';
    sw.style.background= dark? HUES_DARK[s.layer] : HUES[s.layer];
    var nm=document.createTextNode(s.layer+' @'+s.steps[i]);
    var vv=document.createElement('span'); vv.className='v';
    vv.textContent=s.vals[i].toFixed(4);
    tr.appendChild(sw); tr.appendChild(nm); tr.appendChild(vv); tip.appendChild(tr);
  });
  t0.textContent='feature '+info.f;
  tip.style.display='block';
  var px=ev.clientX+14, py=ev.clientY+14, r=tip.getBoundingClientRect();
  if(px+r.width>innerWidth-10) px=ev.clientX-r.width-14;
  if(py+r.height>innerHeight-10) py=ev.clientY-r.height-14;
  tip.style.left=px+'px'; tip.style.top=py+'px';
}
</script></body></html>
"""
CAPS = {1614: "机制链 target：难度锚点，firing 随层单调 easy 0.30 → hard 0.70，训练全程保持层间结构",
        603: "easy 层最强通用核心（easy 0.53），随难度降低",
        419: "仅进入 easy 层 top-10 的特征",
        1719: "进入 3/4 层 top-10",
        }
caps_map = {int(k): v for k, v in CAPS.items()}
html = (html.replace("__PANELS__", json.dumps(panels))
            .replace("__LAYERS__", json.dumps(LAYERS))
            .replace("__HUES__", json.dumps(HUES))
            .replace("__HUES_DARK__", json.dumps(HUES_DARK))
            .replace("__CAPS__", json.dumps(caps_map)))
open(OUT, "w", encoding="utf-8").write(html)
print("written", OUT)
