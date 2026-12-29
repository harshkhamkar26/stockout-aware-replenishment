"""Custom interactive HTML/SVG/JS widgets for ShelfPulse — enlarged fonts & zero clipping."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st


def render_chrono_dial(hourly_oos: list[float], hourly_sale: list[float], height: int = 395) -> None:
    """Interactive 24-hour Sell-Out Clock with generous padding and crisp readable type."""
    payload = json.dumps({"oos": hourly_oos, "sale": hourly_sale})
    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@500;600;700&family=JetBrains+Mono:wght@600;700&family=Sora:wght@600;700&display=swap');
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: transparent; font-family: 'DM Sans', sans-serif; color: #F1F7F4; padding: 4px 2px; overflow: hidden; }}
  .card {{
    width: 100%;
    background: rgba(17, 29, 24, 0.90);
    border: 1px solid rgba(184, 224, 204, 0.18);
    border-radius: 18px;
    padding: 15px 18px 14px 18px;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.06);
  }}
  .hdr {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 6px; gap: 8px; }}
  .kicker {{ font-family: 'JetBrains Mono', monospace; font-size: 10.8px; letter-spacing: 0.1em; text-transform: uppercase; color: #4AF0B3; }}
  .title {{ font-family: 'Sora', sans-serif; font-size: 15.5px; font-weight: 700; color: #F1F7F4; margin-top: 2px; }}
  .hint {{ font-size: 12px; color: #AEC2B8; white-space: nowrap; }}
  .wrap {{ display: flex; justify-content: center; align-items: center; padding: 4px 0; }}
  svg {{ width: 100%; max-width: 274px; height: auto; overflow: visible; }}
  .wedge {{ cursor: pointer; transition: transform 0.2s cubic-bezier(.22,1,.36,1), filter 0.2s ease; transform-origin: 150px 150px; }}
  .wedge:hover {{ filter: brightness(1.3); transform: scale(1.04); }}
  .legend {{ display: flex; justify-content: center; gap: 14px; margin-top: 6px; font-size: 12px; color: #AEC2B8; flex-wrap: wrap; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }}
  @keyframes slowSweep {{ from {{ transform: rotate(0deg); }} to {{ transform: rotate(360deg); }} }}
  .sweep {{ transform-origin: 150px 150px; animation: slowSweep 30s linear infinite; pointer-events: none; }}
</style>
</head>
<body>
<div class="card">
  <div class="hdr">
    <div>
      <div class="kicker">24-Hour Shelf Pattern</div>
      <div class="title">When Shelves Run Empty</div>
    </div>
    <div class="hint">Hover any hour</div>
  </div>
  <div class="wrap"><svg id="dial" viewBox="-8 -8 316 316"></svg></div>
  <div class="legend">
    <span><span class="dot" style="background:#4AF0B3"></span>Customer demand</span>
    <span><span class="dot" style="background:#F7BC58"></span>Getting low</span>
    <span><span class="dot" style="background:#FF7666"></span>Often empty</span>
  </div>
</div>
<script>
const data = {payload};
const svg = document.getElementById('dial');
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs) {{
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs || {{}})) n.setAttribute(k, v);
  return n;
}}
const cx = 150, cy = 150;
const maxSale = Math.max(...data.sale, 0.001);
const maxOos = Math.max(...data.oos, 0.001);

[56, 86, 114, 134].forEach((r, i) => {{
  svg.appendChild(el('circle', {{
    cx, cy, r, fill: 'none', stroke: 'rgba(184,224,204,0.11)',
    'stroke-dasharray': i % 2 ? '2 4' : 'none', 'stroke-width': 1
  }}));
}});

const sweepG = el('g', {{ class: 'sweep' }});
sweepG.appendChild(el('line', {{ x1: cx, y1: cy - 56, x2: cx, y2: cy - 134, stroke: 'rgba(74,240,179,0.24)', 'stroke-width': 1.6 }}));
svg.appendChild(sweepG);

function arcPath(rIn, rOut, a0, a1) {{
  const x0 = cx + rOut * Math.cos(a0), y0 = cy + rOut * Math.sin(a0);
  const x1 = cx + rOut * Math.cos(a1), y1 = cy + rOut * Math.sin(a1);
  const x2 = cx + rIn * Math.cos(a1), y2 = cy + rIn * Math.sin(a1);
  const x3 = cx + rIn * Math.cos(a0), y3 = cy + rIn * Math.sin(a0);
  return `M ${{x0}} ${{y0}} A ${{rOut}} ${{rOut}} 0 0 1 ${{x1}} ${{y1}} L ${{x2}} ${{y2}} A ${{rIn}} ${{rIn}} 0 0 0 ${{x3}} ${{y3}} Z`;
}}

for (let h = 0; h < 24; h++) {{
  const a0 = (h / 24) * Math.PI * 2 - Math.PI / 2 + 0.025;
  const a1 = ((h + 1) / 24) * Math.PI * 2 - Math.PI / 2 - 0.025;
  const saleR = 59 + (data.sale[h] / maxSale) * 38;
  const oosR = 102 + (data.oos[h] / maxOos) * 30;
  const oosColor = data.oos[h] > 0.30 ? '#FF7666' : (data.oos[h] > 0.16 ? '#F7BC58' : 'rgba(144,168,176,0.48)');

  const g = el('g', {{ class: 'wedge' }});
  g.appendChild(el('path', {{ d: arcPath(58, saleR, a0, a1), fill: '#4AF0B3', opacity: (0.28 + 0.72 * (data.sale[h] / maxSale)).toFixed(2) }}));
  g.appendChild(el('path', {{ d: arcPath(101, oosR, a0, a1), fill: oosColor, opacity: '0.90' }}));
  g.addEventListener('mouseenter', () => selectHour(h));
  svg.appendChild(g);

  if (h % 3 === 0) {{
    const am = (a0 + a1) / 2;
    const t = el('text', {{ x: cx + 146 * Math.cos(am), y: cy + 146 * Math.sin(am) + 4, 'text-anchor': 'middle', fill: '#AEC2B8', 'font-family': 'JetBrains Mono', 'font-size': 10.5, 'font-weight': 600 }});
    t.textContent = h === 0 ? '12a' : h < 12 ? `${{h}}a` : h === 12 ? '12p' : `${{h-12}}p`;
    svg.appendChild(t);
  }}
}}

svg.appendChild(el('circle', {{ cx, cy, r: 53, fill: '#0C1512', stroke: 'rgba(74,240,179,0.34)', 'stroke-width': 1.4 }}));
const cHour = el('text', {{ x: cx, y: cy - 17, 'text-anchor': 'middle', fill: '#4AF0B3', 'font-family': 'JetBrains Mono', 'font-size': 12.2, 'font-weight': 700 }});
const cOos = el('text', {{ x: cx, y: cy + 7, 'text-anchor': 'middle', fill: '#F1F7F4', 'font-family': 'JetBrains Mono', 'font-size': 22.5, 'font-weight': 700 }});
const cSub = el('text', {{ x: cx, y: cy + 23, 'text-anchor': 'middle', fill: '#AEC2B8', 'font-family': 'DM Sans', 'font-size': 10.5 }});
const cRisk = el('text', {{ x: cx, y: cy + 39, 'text-anchor': 'middle', fill: '#F7BC58', 'font-family': 'DM Sans', 'font-size': 9.8, 'font-weight': 700, 'letter-spacing': '0.06em' }});
[cHour, cOos, cSub, cRisk].forEach(n => svg.appendChild(n));

function selectHour(h) {{
  const pct = data.oos[h] * 100;
  cHour.textContent = h === 0 ? '12 AM' : h < 12 ? `${{h}} AM` : h === 12 ? '12 PM' : `${{h-12}} PM`;
  cOos.textContent = `${{pct.toFixed(0)}}%`;
  cSub.textContent = 'chance empty';
  if (pct > 30) {{ cRisk.textContent = 'OFTEN EMPTY'; cRisk.setAttribute('fill', '#FF7666'); }}
  else if (pct > 16) {{ cRisk.textContent = 'GETTING LOW'; cRisk.setAttribute('fill', '#F7BC58'); }}
  else if (data.sale[h] > 0.08) {{ cRisk.textContent = 'BUSY RUSH'; cRisk.setAttribute('fill', '#4AF0B3'); }}
  else {{ cRisk.textContent = 'QUIET HOUR'; cRisk.setAttribute('fill', '#90A8B0'); }}
}}
selectHour(17);
</script>
</body>
</html>"""
    st.iframe(html, width="stretch", height=height)


def render_mc_instrument(
    q_vals: list[float],
    lt_vals: list[int],
    lt_probs: list[float],
    target_q: float,
    inv_position: float,
    shelf_life: int,
    apply_cap: bool,
    cap_mult: float,
    height: int = 368,
) -> None:
    """Interactive 400 What-If Futures simulator with clear readable labels & zero clipping."""
    payload = json.dumps({
        "qVals": [round(float(x), 4) for x in q_vals],
        "ltVals": [int(x) for x in lt_vals],
        "ltProbs": [float(x) for x in lt_probs],
        "targetQ": float(target_q),
        "invPos": float(inv_position),
        "shelfLife": int(shelf_life),
        "applyCap": bool(apply_cap),
        "capMult": float(cap_mult),
    })
    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@500;600;700&family=JetBrains+Mono:wght@600;700&family=Sora:wght@600;700&display=swap');
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: transparent; font-family: 'DM Sans', sans-serif; color: #F1F7F4; padding: 4px 2px; overflow: hidden; }}
  .shell {{
    background: rgba(17, 29, 24, 0.90);
    border: 1px solid rgba(184, 224, 204, 0.18);
    border-radius: 18px;
    padding: 16px 18px 15px 18px;
  }}
  .top {{ display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 10px; flex-wrap: wrap; gap: 8px; }}
  .kicker {{ font-family: 'JetBrains Mono', monospace; font-size: 10.8px; letter-spacing: 0.1em; text-transform: uppercase; color: #4AF0B3; }}
  .title {{ font-family: 'Sora', sans-serif; font-size: 15.5px; font-weight: 700; margin-top: 2px; }}
  .sub {{ font-size: 12.2px; color: #AEC2B8; margin-top: 3px; }}
  .btn {{
    background: rgba(74,240,179,0.16); color: #4AF0B3;
    border: 1px solid rgba(74,240,179,0.42); border-radius: 999px;
    padding: 6px 14px; font-family: 'DM Sans', sans-serif; font-size: 12px; font-weight: 700;
    cursor: pointer; transition: all 0.16s ease; white-space: nowrap;
  }}
  .btn:hover {{ background: #4AF0B3; color: #052017; }}
  .bars {{
    position: relative; height: 112px; display: flex; align-items: flex-end; gap: 3px;
    padding: 0 4px; border-bottom: 1px solid rgba(184,224,204,0.24); margin-top: 28px;
  }}
  .bar {{ flex: 1; border-radius: 4px 4px 0 0; min-height: 2px; transition: height 0.4s cubic-bezier(.22,1,.36,1), background 0.28s ease; }}
  .marker {{ position: absolute; top: -4px; bottom: 0; width: 2.5px; pointer-events: none; transition: left 0.4s cubic-bezier(.22,1,.36,1); }}
  .marker-lbl {{
    position: absolute; top: -23px; left: 50%; transform: translateX(-50%);
    font-family: 'JetBrains Mono', monospace; font-size: 10.6px; font-weight: 700; white-space: nowrap;
    padding: 2px 7px; border-radius: 5px;
  }}
  .stats {{
    display: flex; justify-content: space-between; align-items: center;
    margin-top: 12px; font-size: 13px; color: #AEC2B8; flex-wrap: wrap; gap: 10px;
  }}
  .stats strong {{ color: #F1F7F4; font-family: 'JetBrains Mono', monospace; font-size: 13.5px; }}
  .tray-wrap {{ margin-top: 14px; padding-top: 12px; border-top: 1px dashed rgba(184,224,204,0.18); }}
  .tray-lbl {{ font-size: 12px; color: #AEC2B8; margin-bottom: 7px; font-weight: 600; }}
  .tray {{ display: flex; gap: 6px; flex-wrap: wrap; }}
  .slot {{
    flex: 1; min-width: 82px; height: 32px; border-radius: 9px; border: 1px solid rgba(184,224,204,0.16);
    display: flex; align-items: center; justify-content: center;
    font-family: 'DM Sans', sans-serif; font-size: 11.4px; font-weight: 700;
    padding: 0 6px; white-space: nowrap;
  }}
</style>
</head>
<body>
<div class="shell">
  <div class="top">
    <div>
      <div class="kicker">Stress-Test Preview</div>
      <div class="title">400 Possible Futures Before Next Delivery</div>
      <div class="sub">Green bars show the gap between what you have and what you likely need.</div>
    </div>
    <button class="btn" id="reroll">↻ Test 400 new scenarios</button>
  </div>
  <div class="bars" id="bars">
    <div class="marker" id="invPin" style="background:#F7BC58;">
      <div class="marker-lbl" id="invLbl" style="background:rgba(247,188,88,0.22);color:#F7BC58;">HAVE</div>
    </div>
    <div class="marker" id="tgtPin" style="background:#4AF0B3;">
      <div class="marker-lbl" id="tgtLbl" style="background:rgba(74,240,179,0.22);color:#4AF0B3;">GOAL</div>
    </div>
  </div>
  <div class="stats" id="stats"></div>
  <div class="tray-wrap">
    <div class="tray-lbl">Shelf Freshness Timeline — oldest items always sell first</div>
    <div class="tray" id="tray"></div>
  </div>
</div>
<script>
const cfg = {payload};
const probs = [0, 0.10, 0.25, 0.50, 0.75, 0.90, 1];
const qv = cfg.qVals;
const loS = (qv[1] - qv[0]) / 0.15;
const v0 = Math.max(0, qv[0] - loS * 0.10);
const hiS = (qv[4] - qv[3]) / 0.15;
const v1 = qv[4] + Math.max(0, hiS) * 0.10;
const knots = [v0, ...qv, v1];
for (let i = 1; i < knots.length; i++) if (knots[i] < knots[i-1]) knots[i] = knots[i-1];

function sampleD() {{
  const u = Math.random();
  for (let i = 0; i < probs.length - 1; i++) {{
    if (u <= probs[i+1]) return knots[i] + ((u - probs[i]) / (probs[i+1] - probs[i])) * (knots[i+1] - knots[i]);
  }}
  return knots[knots.length - 1];
}}
function sampleL() {{
  let r = Math.random(), acc = 0;
  for (let i = 0; i < cfg.ltVals.length; i++) {{ acc += cfg.ltProbs[i]; if (r <= acc) return cfg.ltVals[i]; }}
  return cfg.ltVals[cfg.ltVals.length - 1];
}}

const barsEl = document.getElementById('bars');
const N_BINS = 26;
const barNodes = [];
for (let i = 0; i < N_BINS; i++) {{
  const b = document.createElement('div'); b.className = 'bar';
  barsEl.insertBefore(b, document.getElementById('invPin')); barNodes.push(b);
}}

function runSim() {{
  const sims = [];
  for (let s = 0; s < 400; s++) {{
    const h = sampleL() + 1;
    let tot = 0;
    for (let j = 0; j < h; j++) tot += sampleD();
    sims.push(tot);
  }}
  sims.sort((a, b) => a - b);
  const tgt = sims[Math.min(399, Math.floor(cfg.targetQ * 400))];
  const p50 = sims[200];
  const maxX = Math.max(sims[395] * 1.08, cfg.invPos * 1.25, 1.0);
  const counts = new Array(N_BINS).fill(0);
  sims.forEach(v => {{ counts[Math.min(N_BINS - 1, Math.max(0, Math.floor((v / maxX) * N_BINS)))]++; }});
  const maxC = Math.max(...counts, 1);

  barNodes.forEach((b, i) => {{
    const mid = ((i + 0.5) / N_BINS) * maxX;
    b.style.height = `${{Math.max(4, (counts[i] / maxC) * 100)}}%`;
    if (mid > tgt) b.style.background = 'rgba(144,168,176,0.34)';
    else if (mid > cfg.invPos) b.style.background = 'linear-gradient(180deg, #4AF0B3, #1F9D73)';
    else b.style.background = 'rgba(247,188,88,0.56)';
  }});

  document.getElementById('invPin').style.left = `${{Math.min(92, Math.max(8, (cfg.invPos / maxX) * 100))}}%`;
  document.getElementById('invLbl').textContent = `HAVE ${{cfg.invPos.toFixed(1)}}`;
  document.getElementById('tgtPin').style.left = `${{Math.min(92, Math.max(8, (tgt / maxX) * 100))}}%`;
  document.getElementById('tgtLbl').textContent = `GOAL ${{tgt.toFixed(1)}}`;

  const rawOrd = Math.max(0, tgt - cfg.invPos);
  const cap = cfg.capMult * cfg.shelfLife * cfg.qVals[2];
  const ord = cfg.applyCap ? Math.min(rawOrd, cap) : rawOrd;
  document.getElementById('stats').innerHTML =
    `<span>Typical need: <strong>${{p50.toFixed(2)}}</strong></span>` +
    `<span>Gap to fill: <strong>${{rawOrd.toFixed(2)}}</strong></span>` +
    `<span>Safe order: <strong style="color:#4AF0B3;">${{ord.toFixed(2)}}</strong></span>`;

  const tray = document.getElementById('tray'); tray.innerHTML = '';
  for (let age = 0; age < cfg.shelfLife; age++) {{
    const s = document.createElement('div'); s.className = 'slot';
    if (age === 0) {{
      s.style.background = 'rgba(74,240,179,0.20)'; s.style.color = '#4AF0B3'; s.style.borderColor = 'rgba(74,240,179,0.45)';
      s.textContent = `Day 1 · +${{ord.toFixed(1)}}`;
    }} else if (age === cfg.shelfLife - 1) {{
      s.style.background = 'rgba(255,118,102,0.18)'; s.style.color = '#FF7666'; s.style.borderColor = 'rgba(255,118,102,0.45)';
      s.textContent = `Day ${{age+1}} · Spoils`;
    }} else {{
      s.style.background = 'rgba(247,188,88,0.14)'; s.style.color = '#F7BC58';
      s.textContent = `Day ${{age+1}} · Soon`;
    }}
    tray.appendChild(s);
  }}
}}
document.getElementById('reroll').addEventListener('click', runSim);
runSim();
</script>
</body>
</html>"""
    st.iframe(html, width="stretch", height=height)


def render_allocation_mosaic(comp_df: pd.DataFrame, height: int = 385) -> None:
    """Interactive 400-Product Budget Map using a compact 32-column layout so ALL tiles fit cleanly."""
    records = [
        {"s": int(r.store_id), "p": int(r.product_id), "d": round(float(r.desired_qty), 2), "m": round(float(r.milp_qty), 2), "g": round(float(r.greedy_qty), 2)}
        for r in comp_df.itertuples()
    ]
    payload = json.dumps(records)
    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@500;600;700&family=JetBrains+Mono:wght@600;700&family=Sora:wght@600;700&display=swap');
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: transparent; font-family: 'DM Sans', sans-serif; color: #F1F7F4; padding: 2px; overflow: hidden; }}
  .card {{
    background: rgba(17, 29, 24, 0.90);
    border: 1px solid rgba(184, 224, 204, 0.18);
    border-radius: 18px;
    padding: 16px 18px 14px 18px;
  }}
  .top {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 12px; flex-wrap: wrap; }}
  .kicker {{ font-family: 'JetBrains Mono', monospace; font-size: 10.8px; letter-spacing: 0.1em; text-transform: uppercase; color: #4AF0B3; }}
  .title {{ font-family: 'Sora', sans-serif; font-size: 14.5px; font-weight: 600; margin-top: 2px; color: #F1F7F4; }}
  .toggle {{ display: inline-flex; background: rgba(10,18,15,0.85); border: 1px solid rgba(184,224,204,0.22); border-radius: 999px; padding: 3px; }}
  .tbtn {{
    border: none; background: transparent; color: #AEC2B8; padding: 6px 15px; border-radius: 999px;
    font-family: 'Sora', sans-serif; font-size: 12px; font-weight: 600; cursor: pointer; transition: all 0.2s ease;
  }}
  .tbtn.active {{ background: #4AF0B3; color: #052017; }}
  .tbtn.active.simple {{ background: #90A8B0; color: #071012; }}
  .grid {{ display: grid; grid-template-columns: repeat(32, 1fr); gap: 4px; margin-bottom: 12px; }}
  .cell {{ height: 17px; border-radius: 4px; cursor: crosshair; transition: background 0.3s ease, transform 0.14s ease; }}
  .cell:hover {{ transform: scale(1.4); z-index: 5; box-shadow: 0 0 0 1.5px #F1F7F4; }}
  .tip {{ font-size: 12.8px; color: #AEC2B8; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 10px; min-height: 22px; }}
  .tip strong {{ color: #F1F7F4; font-family: 'JetBrains Mono', monospace; }}
</style>
</head>
<body>
<div class="card">
  <div class="top">
    <div>
      <div class="kicker">Every Tile = 1 Store Product (400 Total)</div>
      <div class="title" id="modeTitle">Smart Splitter — Green: funded · Gold: saved · Red: skipped</div>
    </div>
    <div class="toggle">
      <button class="tbtn active" id="btnSmart">Smart Splitter</button>
      <button class="tbtn" id="btnSimple">Simple Ranking</button>
    </div>
  </div>
  <div class="grid" id="grid"></div>
  <div class="tip">
    <span id="hoverInfo">Hover any tile to see how much that product receives</span>
    <span id="summaryInfo"></span>
  </div>
</div>
<script>
const rows = {payload};
rows.sort((a, b) => b.d - a.d);
const grid = document.getElementById('grid');
const nodes = [];
let mode = 'smart';

rows.forEach(r => {{
  const d = document.createElement('div'); d.className = 'cell';
  d.addEventListener('mouseenter', () => {{
    document.getElementById('hoverInfo').innerHTML =
      `Store <strong>${{r.s}}</strong> · Item <strong>${{r.p}}</strong> — Wanted <strong>${{r.d.toFixed(2)}}</strong> · Smart <strong style="color:#4AF0B3;">${{r.m.toFixed(2)}}</strong> · Simple <strong style="color:#90A8B0;">${{r.g.toFixed(2)}}</strong>`;
  }});
  grid.appendChild(d); nodes.push(d);
}});

function paint() {{
  let funded = 0, saved = 0;
  rows.forEach((r, i) => {{
    const val = mode === 'smart' ? r.m : r.g;
    const share = r.d > 0.001 ? Math.min(1, val / r.d) : 0;
    const n = nodes[i];
    if (r.d <= 0.001) n.style.background = 'rgba(184,224,204,0.08)';
    else if (val > 0.001) {{
      funded++;
      if (mode === 'smart' && r.g <= 0.001) {{ saved++; n.style.background = `rgba(247, 188, 88, ${{(0.52 + 0.48 * share).toFixed(2)}})`; }}
      else if (mode === 'smart') n.style.background = `rgba(74, 240, 179, ${{(0.34 + 0.66 * share).toFixed(2)}})`;
      else n.style.background = `rgba(144, 168, 176, ${{(0.38 + 0.62 * share).toFixed(2)}})`;
    }} else n.style.background = 'rgba(255, 118, 102, 0.28)';
  }});
  document.getElementById('modeTitle').textContent =
    mode === 'smart'
      ? 'Smart Splitter — Green: funded · Gold: saved from being skipped · Red: skipped'
      : 'Simple Ranking — Gray: funded · Red: skipped (starved of cash)';
  document.getElementById('summaryInfo').innerHTML =
    `Items stocked: <strong>${{funded}} / 400</strong>` + (mode === 'smart' ? ` · Extra saved: <strong style="color:#F7BC58;">+${{saved}}</strong>` : '');
}}
document.getElementById('btnSmart').addEventListener('click', () => {{
  mode = 'smart'; document.getElementById('btnSmart').className = 'tbtn active'; document.getElementById('btnSimple').className = 'tbtn'; paint();
}});
document.getElementById('btnSimple').addEventListener('click', () => {{
  mode = 'simple'; document.getElementById('btnSimple').className = 'tbtn active simple'; document.getElementById('btnSmart').className = 'tbtn'; paint();
}});
paint();
</script>
</body>
</html>"""
    st.iframe(html, width="stretch", height=height)


def render_shock_replay(spike_df: pd.DataFrame, height: int = 355) -> None:
    """Interactive Play/Pause replay with enlarged labels and zero clipping."""
    payload = json.dumps(spike_df[["day", "y_true", "raw_lo", "raw_hi", "cal_lo", "cal_hi", "raw_covered", "cal_covered", "drift_flagged"]].to_dict(orient="records"))
    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@500;600;700&family=JetBrains+Mono:wght@600;700&family=Sora:wght@600;700&display=swap');
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: transparent; font-family: 'DM Sans', sans-serif; color: #F1F7F4; padding: 2px; overflow: hidden; }}
  .card {{
    background: rgba(17, 29, 24, 0.90);
    border: 1px solid rgba(184, 224, 204, 0.18);
    border-radius: 18px;
    padding: 16px 18px 14px 18px;
  }}
  .top {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 10px; flex-wrap: wrap; }}
  .kicker {{ font-family: 'JetBrains Mono', monospace; font-size: 10.8px; letter-spacing: 0.1em; text-transform: uppercase; color: #4AF0B3; }}
  .title {{ font-family: 'Sora', sans-serif; font-size: 15.2px; font-weight: 700; margin-top: 2px; }}
  .ctrl {{ display: flex; align-items: center; gap: 10px; }}
  .btn {{
    background: linear-gradient(135deg, #4AF0B3, #1F9D73); color: #052017;
    border: none; border-radius: 999px; padding: 6px 16px;
    font-family: 'Sora', sans-serif; font-size: 12px; font-weight: 700; cursor: pointer;
  }}
  input[type=range] {{ accent-color: #4AF0B3; width: 180px; cursor: pointer; }}
  svg {{ width: 100%; height: 215px; display: block; }}
  .readout {{ display: flex; justify-content: space-between; align-items: center; margin-top: 8px; font-size: 12.8px; color: #AEC2B8; flex-wrap: wrap; gap: 10px; }}
  .readout strong {{ font-family: 'JetBrains Mono', monospace; color: #F1F7F4; }}
  .alarm {{ padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 11px; background: rgba(255,118,102,0.2); color: #FF7666; border: 1px solid rgba(255,118,102,0.48); }}
  .ok {{ padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 11px; background: rgba(74,240,179,0.16); color: #4AF0B3; border: 1px solid rgba(74,240,179,0.38); }}
</style>
</head>
<body>
<div class="card">
  <div class="top">
    <div>
      <div class="kicker">Live Stress-Test Movie</div>
      <div class="title">Sudden +80% Shopping Rush on Day 30 — Watch the Safety Range Adjust</div>
    </div>
    <div class="ctrl">
      <button class="btn" id="play">▶ Play</button>
      <input type="range" id="scrubber" min="4" max="59" value="59"/>
    </div>
  </div>
  <svg id="chart" viewBox="0 0 820 215" preserveAspectRatio="none"></svg>
  <div class="readout" id="readout"></div>
</div>
<script>
const rows = {payload};
const svg = document.getElementById('chart');
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs) {{
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs || {{}})) n.setAttribute(k, v);
  return n;
}}
const W = 820, H = 215, PL = 38, PR = 14, PT = 18, PB = 26;
const xOf = d => PL + (d / 59) * (W - PL - PR);
const maxY = Math.max(...rows.map(r => Math.max(r.cal_hi, r.y_true))) * 1.07;
const yOf = v => PT + (1 - v / maxY) * (H - PT - PB);
let cur = 59, timer = null;

function draw(endDay) {{
  svg.innerHTML = '';
  [1, 2, 3, 4, 5].forEach(yv => {{
    if (yv > maxY) return;
    svg.appendChild(el('line', {{ x1: PL, x2: W - PR, y1: yOf(yv), y2: yOf(yv), stroke: 'rgba(184,224,204,0.10)', 'stroke-dasharray': '3 4' }}));
    const t = el('text', {{ x: PL - 8, y: yOf(yv) + 4, 'text-anchor': 'end', fill: '#AEC2B8', 'font-family': 'JetBrains Mono', 'font-size': 11 }});
    t.textContent = yv; svg.appendChild(t);
  }});
  [0, 15, 30, 45, 59].forEach(dv => {{
    const tx = el('text', {{ x: xOf(dv), y: H - 6, 'text-anchor': 'middle', fill: '#859E92', 'font-family': 'JetBrains Mono', 'font-size': 10.5 }});
    tx.textContent = `D${{dv}}`; svg.appendChild(tx);
  }});
  svg.appendChild(el('line', {{ x1: xOf(30), x2: xOf(30), y1: PT, y2: H - PB, stroke: '#FF7666', 'stroke-dasharray': '5 4', 'stroke-width': 1.8 }}));
  const st = el('text', {{ x: xOf(30) + 6, y: PT + 12, fill: '#FF7666', 'font-family': 'DM Sans', 'font-size': 12, 'font-weight': 700 }});
  st.textContent = 'Rush starts (+80%)'; svg.appendChild(st);

  const sub = rows.slice(0, endDay + 1);
  const topPts = sub.map(r => `${{xOf(r.day)}},${{yOf(r.cal_hi)}}`).join(' ');
  const botPts = [...sub].reverse().map(r => `${{xOf(r.day)}},${{yOf(r.cal_lo)}}`).join(' ');
  svg.appendChild(el('polygon', {{ points: `${{topPts}} ${{botPts}}`, fill: 'rgba(74,240,179,0.20)' }}));
  svg.appendChild(el('polyline', {{ points: sub.map(r => `${{xOf(r.day)}},${{yOf(r.raw_hi)}}`).join(' '), fill: 'none', stroke: '#90A8B0', 'stroke-dasharray': '4 3', 'stroke-width': 1.8 }}));
  svg.appendChild(el('polyline', {{ points: topPts, fill: 'none', stroke: '#4AF0B3', 'stroke-width': 2.5 }}));
  sub.forEach(r => {{
    svg.appendChild(el('circle', {{
      cx: xOf(r.day), cy: yOf(r.y_true), r: r.day === endDay ? 5.5 : 3.5,
      fill: r.cal_covered ? '#F1F7F4' : '#FF7666', stroke: r.day === endDay ? '#4AF0B3' : 'none', 'stroke-width': 1.8
    }}));
  }});

  const last = sub[sub.length - 1];
  const recent = sub.slice(Math.max(0, sub.length - 10));
  const rawC = (recent.reduce((a, b) => a + b.raw_covered, 0) / recent.length * 100).toFixed(0);
  const aciC = (recent.reduce((a, b) => a + b.cal_covered, 0) / recent.length * 100).toFixed(0);
  document.getElementById('readout').innerHTML =
    `<span>Day <strong>${{endDay}}</strong> / 59 · Real demand <strong>${{last.y_true.toFixed(2)}}</strong></span>` +
    `<span>Fixed range caught: <strong>${{rawC}}%</strong> · Smart range caught: <strong style="color:#4AF0B3;">${{aciC}}%</strong></span>` +
    `<span class="${{last.drift_flagged ? 'alarm' : 'ok'}}">${{last.drift_flagged ? 'ALERT: DEMAND JUMP' : 'ON TRACK'}}</span>`;
}}

const scrub = document.getElementById('scrubber');
scrub.addEventListener('input', () => {{ cur = parseInt(scrub.value, 10); draw(cur); }});
document.getElementById('play').addEventListener('click', () => {{
  const b = document.getElementById('play');
  if (timer) {{ clearInterval(timer); timer = null; b.textContent = '▶ Play'; return; }}
  if (cur >= 59) cur = 4;
  b.textContent = '❚❚ Pause';
  timer = setInterval(() => {{
    cur++; scrub.value = cur; draw(cur);
    if (cur >= 59) {{ clearInterval(timer); timer = null; b.textContent = '↻ Replay'; }}
  }}, 120);
}});
draw(cur);
</script>
</body>
</html>"""
    st.iframe(html, width="stretch", height=height)
