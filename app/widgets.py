"""Custom interactive HTML/SVG/JS instrument widgets for Project 03.

Four signature bespoke instruments — zero generic template energy:
  1. render_chrono_dial       : Interactive 24-hour radial Stockout Chrono-Dial
  2. render_mc_instrument     : Live animated Monte Carlo (D, L) distribution + FIFO shelf tray
  3. render_allocation_mosaic : Interactive 400-SKU HiGHS MILP vs Greedy heat-mosaic
  4. render_shock_replay      : Animated Play/Pause + scrubber ACI shock-wave replay
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st


def render_chrono_dial(hourly_oos: list[float], hourly_sale: list[float], height: int = 355) -> None:
    """Interactive 24-hour radial SVG sundial: hover any wedge for exact hour telemetry."""
    payload = json.dumps({"oos": hourly_oos, "sale": hourly_sale})
    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Space+Grotesk:wght@500;600;700&display=swap');
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: transparent;
    font-family: 'Space Grotesk', sans-serif;
    color: #EAF3EE;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 8px 6px;
  }}
  .card {{
    width: 100%;
    background: rgba(17, 29, 24, 0.85);
    border: 1px solid rgba(184, 224, 204, 0.16);
    border-radius: 18px;
    padding: 14px 16px 10px 16px;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.06);
  }}
  .hdr {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 4px;
  }}
  .kicker {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    color: #4AF0B3;
  }}
  .title {{ font-size: 14px; font-weight: 600; color: #EAF3EE; }}
  .hint {{ font-size: 11px; color: #7C9389; }}
  .wrap {{ display: flex; justify-content: center; align-items: center; }}
  svg {{ width: 100%; max-width: 292px; height: auto; overflow: visible; }}
  .wedge {{
    cursor: pointer;
    transition: transform 0.2s cubic-bezier(.22,1,.36,1), opacity 0.2s ease, filter 0.2s ease;
    transform-origin: 150px 150px;
  }}
  .wedge:hover {{ filter: brightness(1.28); transform: scale(1.03); }}
  .legend {{
    display: flex; justify-content: center; gap: 14px;
    margin-top: 2px; font-size: 10.5px; color: #92A89D;
  }}
  .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }}
  @keyframes slowSweep {{
    from {{ transform: rotate(0deg); }}
    to {{ transform: rotate(360deg); }}
  }}
  .sweep {{ transform-origin: 150px 150px; animation: slowSweep 28s linear infinite; pointer-events: none; }}
</style>
</head>
<body>
<div class="card">
  <div class="hdr">
    <div>
      <div class="kicker">Empirical 0–23h Telemetry</div>
      <div class="title">Stockout Chrono-Dial</div>
    </div>
    <div class="hint">Hover any hour</div>
  </div>
  <div class="wrap">
    <svg id="dial" viewBox="0 0 300 300"></svg>
  </div>
  <div class="legend">
    <span><span class="dot" style="background:#4AF0B3"></span>In-stock demand</span>
    <span><span class="dot" style="background:#FF6B5B"></span>Stockout %</span>
    <span><span class="dot" style="background:#F5B54B"></span>Squeeze zone</span>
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

// Subtle concentric rings
[56, 86, 114, 134].forEach((r, i) => {{
  svg.appendChild(el('circle', {{
    cx, cy, r, fill: 'none',
    stroke: 'rgba(184,224,204,0.09)',
    'stroke-dasharray': i % 2 ? '2 4' : 'none',
    'stroke-width': 1
  }}));
}});

// Radar sweep hand
const sweepG = el('g', {{ class: 'sweep' }});
sweepG.appendChild(el('line', {{
  x1: cx, y1: cy - 56, x2: cx, y2: cy - 134,
  stroke: 'rgba(74,240,179,0.22)', 'stroke-width': 1.5
}}));
svg.appendChild(sweepG);

function arcPath(rIn, rOut, a0, a1) {{
  const x0 = cx + rOut * Math.cos(a0), y0 = cy + rOut * Math.sin(a0);
  const x1 = cx + rOut * Math.cos(a1), y1 = cy + rOut * Math.sin(a1);
  const x2 = cx + rIn * Math.cos(a1), y2 = cy + rIn * Math.sin(a1);
  const x3 = cx + rIn * Math.cos(a0), y3 = cy + rIn * Math.sin(a0);
  return `M ${{x0}} ${{y0}} A ${{rOut}} ${{rOut}} 0 0 1 ${{x1}} ${{y1}} L ${{x2}} ${{y2}} A ${{rIn}} ${{rIn}} 0 0 0 ${{x3}} ${{y3}} Z`;
}}

// Hour wedges
const wedges = [];
for (let h = 0; h < 24; h++) {{
  const a0 = (h / 24) * Math.PI * 2 - Math.PI / 2 + 0.025;
  const a1 = ((h + 1) / 24) * Math.PI * 2 - Math.PI / 2 - 0.025;

  const saleR = 59 + (data.sale[h] / maxSale) * 38;
  const oosR = 102 + (data.oos[h] / maxOos) * 30;
  const oosColor = data.oos[h] > 0.30 ? '#FF6B5B' : (data.oos[h] > 0.16 ? '#F5B54B' : 'rgba(124,147,154,0.45)');

  const g = el('g', {{ class: 'wedge' }});
  g.appendChild(el('path', {{
    d: arcPath(58, saleR, a0, a1),
    fill: '#4AF0B3',
    opacity: (0.28 + 0.72 * (data.sale[h] / maxSale)).toFixed(2)
  }}));
  g.appendChild(el('path', {{
    d: arcPath(101, oosR, a0, a1),
    fill: oosColor,
    opacity: '0.88'
  }}));

  g.addEventListener('mouseenter', () => selectHour(h));
  svg.appendChild(g);
  wedges.push(g);

  if (h % 3 === 0) {{
    const am = (a0 + a1) / 2;
    const lx = cx + 142 * Math.cos(am), ly = cy + 142 * Math.sin(am);
    const t = el('text', {{
      x: lx, y: ly + 3, 'text-anchor': 'middle',
      fill: '#7C9389', 'font-family': 'JetBrains Mono', 'font-size': 8.8
    }});
    t.textContent = String(h).padStart(2, '0');
    svg.appendChild(t);
  }}
}}

// Center lens
svg.appendChild(el('circle', {{
  cx, cy, r: 53, fill: '#0C1512', stroke: 'rgba(74,240,179,0.28)', 'stroke-width': 1.2
}}));
const cHour = el('text', {{ x: cx, y: cy - 16, 'text-anchor': 'middle', fill: '#4AF0B3', 'font-family': 'JetBrains Mono', 'font-size': 11, 'font-weight': 700 }});
const cOos = el('text', {{ x: cx, y: cy + 7, 'text-anchor': 'middle', fill: '#EAF3EE', 'font-family': 'JetBrains Mono', 'font-size': 21, 'font-weight': 700 }});
const cSale = el('text', {{ x: cx, y: cy + 24, 'text-anchor': 'middle', fill: '#92A89D', 'font-family': 'JetBrains Mono', 'font-size': 9.2 }});
const cRisk = el('text', {{ x: cx, y: cy + 38, 'text-anchor': 'middle', fill: '#F5B54B', 'font-family': 'JetBrains Mono', 'font-size': 8.3, 'font-weight': 700, 'letter-spacing': '0.1em' }});
[cHour, cOos, cSale, cRisk].forEach(n => svg.appendChild(n));

function selectHour(h) {{
  const oosPct = data.oos[h] * 100;
  cHour.textContent = `${{String(h).padStart(2, '0')}}:00`;
  cOos.textContent = `${{oosPct.toFixed(1)}}%`;
  cSale.textContent = `sale ${{data.sale[h].toFixed(3)}}/h`;
  if (oosPct > 30) {{ cRisk.textContent = 'CRITICAL OOS'; cRisk.setAttribute('fill', '#FF6B5B'); }}
  else if (oosPct > 16) {{ cRisk.textContent = 'SQUEEZE'; cRisk.setAttribute('fill', '#F5B54B'); }}
  else if (data.sale[h] > 0.08) {{ cRisk.textContent = 'PEAK DEMAND'; cRisk.setAttribute('fill', '#4AF0B3'); }}
  else {{ cRisk.textContent = 'CALM HOUR'; cRisk.setAttribute('fill', '#7C9389'); }}
}}
// Default highlight at 17:00 (afternoon stockout surge)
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
    height: int = 285,
) -> None:
    """Live animated JS Monte Carlo (D, L) cumulative distribution + FIFO aging tray."""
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
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Space+Grotesk:wght@500;600;700&display=swap');
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: transparent; font-family: 'Space Grotesk', sans-serif; color: #EAF3EE; padding: 4px 2px; }}
  .shell {{
    background: rgba(17, 29, 24, 0.85);
    border: 1px solid rgba(184, 224, 204, 0.16);
    border-radius: 18px;
    padding: 14px 18px 12px 18px;
  }}
  .top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; flex-wrap: wrap; gap: 8px; }}
  .kicker {{ font-family: 'JetBrains Mono', monospace; font-size: 10px; letter-spacing: 0.13em; text-transform: uppercase; color: #4AF0B3; }}
  .title {{ font-size: 14px; font-weight: 600; }}
  .btn {{
    background: rgba(74,240,179,0.14); color: #4AF0B3;
    border: 1px solid rgba(74,240,179,0.38);
    border-radius: 999px; padding: 5px 12px;
    font-family: 'JetBrains Mono', monospace; font-size: 10.5px; font-weight: 600;
    cursor: pointer; transition: all 0.16s ease;
  }}
  .btn:hover {{ background: #4AF0B3; color: #052017; }}
  .bars {{
    position: relative; height: 112px; display: flex; align-items: flex-end; gap: 3px;
    padding: 0 2px; border-bottom: 1px solid rgba(184,224,204,0.22);
  }}
  .bar {{
    flex: 1; border-radius: 4px 4px 0 0; min-height: 2px;
    transition: height 0.42s cubic-bezier(.22,1,.36,1), background 0.28s ease;
  }}
  .marker {{
    position: absolute; top: -4px; bottom: 0; width: 2px; pointer-events: none;
    transition: left 0.42s cubic-bezier(.22,1,.36,1);
  }}
  .marker-lbl {{
    position: absolute; top: -18px; left: 50%; transform: translateX(-50%);
    font-family: 'JetBrains Mono', monospace; font-size: 9.2px; font-weight: 700; white-space: nowrap;
    padding: 1px 5px; border-radius: 4px;
  }}
  .stats {{
    display: flex; justify-content: space-between; align-items: center;
    margin-top: 10px; font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #92A89D; flex-wrap: wrap; gap: 8px;
  }}
  .stats strong {{ color: #EAF3EE; }}
  .tray-wrap {{ margin-top: 12px; padding-top: 10px; border-top: 1px dashed rgba(184,224,204,0.14); }}
  .tray-lbl {{ font-family: 'JetBrains Mono', monospace; font-size: 9.5px; letter-spacing: 0.1em; color: #7C9389; text-transform: uppercase; margin-bottom: 6px; }}
  .tray {{ display: flex; gap: 5px; }}
  .slot {{
    flex: 1; height: 24px; border-radius: 7px; border: 1px solid rgba(184,224,204,0.14);
    display: flex; align-items: center; justify-content: center;
    font-family: 'JetBrains Mono', monospace; font-size: 9.5px; font-weight: 600;
    transition: all 0.25s ease;
  }}
</style>
</head>
<body>
<div class="shell">
  <div class="top">
    <div>
      <div class="kicker">Live Joint (Demand × Lead-Time) Simulation</div>
      <div class="title">400 Cumulative Cover Paths (L + R)</div>
    </div>
    <button class="btn" id="reroll">↻ Re-roll 400 paths</button>
  </div>
  <div class="bars" id="bars" style="margin-top:20px;">
    <div class="marker" id="invPin" style="background:#F5B54B;">
      <div class="marker-lbl" id="invLbl" style="background:rgba(245,181,75,0.2);color:#F5B54B;">INV</div>
    </div>
    <div class="marker" id="tgtPin" style="background:#4AF0B3;">
      <div class="marker-lbl" id="tgtLbl" style="background:rgba(74,240,179,0.22);color:#4AF0B3;">TARGET S</div>
    </div>
  </div>
  <div class="stats" id="stats"></div>
  <div class="tray-wrap">
    <div class="tray-lbl">FIFO Perishable Shelf-Life Tray (oldest sold first → expires after Day {shelf_life - 1})</div>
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
    if (u <= probs[i+1]) {{
      const t = (u - probs[i]) / (probs[i+1] - probs[i]);
      return knots[i] + t * (knots[i+1] - knots[i]);
    }}
  }}
  return knots[knots.length - 1];
}}
function sampleL() {{
  let r = Math.random(), acc = 0;
  for (let i = 0; i < cfg.ltVals.length; i++) {{
    acc += cfg.ltProbs[i];
    if (r <= acc) return cfg.ltVals[i];
  }}
  return cfg.ltVals[cfg.ltVals.length - 1];
}}

const barsEl = document.getElementById('bars');
const N_BINS = 26;
const barNodes = [];
for (let i = 0; i < N_BINS; i++) {{
  const b = document.createElement('div');
  b.className = 'bar';
  barsEl.insertBefore(b, document.getElementById('invPin'));
  barNodes.push(b);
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
  const minX = 0, maxX = Math.max(sims[395] * 1.08, cfg.invPos * 1.25, 1.0);
  const counts = new Array(N_BINS).fill(0);
  sims.forEach(v => {{
    const idx = Math.min(N_BINS - 1, Math.max(0, Math.floor(((v - minX) / (maxX - minX)) * N_BINS)));
    counts[idx]++;
  }});
  const maxC = Math.max(...counts, 1);

  barNodes.forEach((b, i) => {{
    const binMid = minX + ((i + 0.5) / N_BINS) * (maxX - minX);
    b.style.height = `${{Math.max(4, (counts[i] / maxC) * 100)}}%`;
    if (binMid > tgt) b.style.background = 'rgba(124,147,154,0.34)';
    else if (binMid > cfg.invPos) b.style.background = 'linear-gradient(180deg, #4AF0B3, #1F9D73)';
    else b.style.background = 'rgba(245,181,75,0.52)';
  }});

  const invPct = Math.min(98, Math.max(2, (cfg.invPos / maxX) * 100));
  const tgtPct = Math.min(98, Math.max(2, (tgt / maxX) * 100));
  document.getElementById('invPin').style.left = `${{invPct}}%`;
  document.getElementById('invLbl').textContent = `INV ${{cfg.invPos.toFixed(2)}}`;
  document.getElementById('tgtPin').style.left = `${{tgtPct}}%`;
  document.getElementById('tgtLbl').textContent = `S ${{tgt.toFixed(2)}}`;

  const rawOrd = Math.max(0, tgt - cfg.invPos);
  const cap = cfg.capMult * cfg.shelfLife * cfg.qVals[2];
  const ord = cfg.applyCap ? Math.min(rawOrd, cap) : rawOrd;
  document.getElementById('stats').innerHTML =
    `<span>Median L+R: <strong>${{p50.toFixed(2)}}</strong></span>` +
    `<span>Raw Gap: <strong>${{rawOrd.toFixed(2)}}</strong></span>` +
    `<span>${{cfg.applyCap ? 'Capped Batch' : 'Uncapped Order'}}: <strong style="color:#4AF0B3;">${{ord.toFixed(2)}}</strong></span>` +
    `<span>Target q: <strong>${{(cfg.targetQ*100).toFixed(0)}}%</strong></span>`;

  // FIFO Aging Tray visualization
  const tray = document.getElementById('tray');
  tray.innerHTML = '';
  for (let age = 0; age < cfg.shelfLife; age++) {{
    const s = document.createElement('div');
    s.className = 'slot';
    if (age === 0) {{
      s.style.background = 'rgba(74,240,179,0.20)'; s.style.color = '#4AF0B3'; s.style.borderColor = 'rgba(74,240,179,0.45)';
      s.textContent = `D0 Fresh (+${{ord.toFixed(1)}})`;
    }} else if (age === cfg.shelfLife - 1) {{
      s.style.background = 'rgba(255,107,91,0.18)'; s.style.color = '#FF6B5B'; s.style.borderColor = 'rgba(255,107,91,0.45)';
      s.textContent = `D${{age}} Expires!`;
    }} else {{
      s.style.background = 'rgba(245,181,75,0.14)'; s.style.color = '#F5B54B';
      s.textContent = `D${{age}} Aging`;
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


def render_allocation_mosaic(comp_df: pd.DataFrame, height: int = 330) -> None:
    """Interactive 400-SKU mosaic toggling smoothly between Greedy Priority and HiGHS MILP."""
    records = [
        {
            "s": int(r.store_id),
            "p": int(r.product_id),
            "d": round(float(r.desired_qty), 2),
            "m": round(float(r.milp_qty), 2),
            "g": round(float(r.greedy_qty), 2),
            "c": round(float(r.unit_cost), 2),
        }
        for r in comp_df.itertuples()
    ]
    payload = json.dumps(records)
    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Space+Grotesk:wght@500;600;700&display=swap');
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: transparent; font-family: 'Space Grotesk', sans-serif; color: #EAF3EE; padding: 2px; }}
  .card {{
    background: rgba(17, 29, 24, 0.86);
    border: 1px solid rgba(184, 224, 204, 0.16);
    border-radius: 18px;
    padding: 14px 16px 12px 16px;
  }}
  .top {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 10px; flex-wrap: wrap; }}
  .kicker {{ font-family: 'JetBrains Mono', monospace; font-size: 10px; letter-spacing: 0.12em; text-transform: uppercase; color: #4AF0B3; }}
  .title {{ font-size: 14px; font-weight: 600; }}
  .toggle {{ display: inline-flex; background: rgba(10,18,15,0.8); border: 1px solid rgba(184,224,204,0.18); border-radius: 999px; padding: 2px; }}
  .tbtn {{
    border: none; background: transparent; color: #92A89D; padding: 5px 12px; border-radius: 999px;
    font-family: 'JetBrains Mono', monospace; font-size: 10.5px; font-weight: 600; cursor: pointer; transition: all 0.2s ease;
  }}
  .tbtn.active {{ background: #4AF0B3; color: #062118; }}
  .tbtn.active.greedy {{ background: #7C939A; color: #071012; }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(25, 1fr);
    gap: 3px;
    margin-bottom: 10px;
  }}
  .cell {{
    aspect-ratio: 1;
    border-radius: 3px;
    cursor: crosshair;
    transition: background 0.35s ease, transform 0.14s ease, box-shadow 0.2s ease;
  }}
  .cell:hover {{ transform: scale(1.45); z-index: 5; box-shadow: 0 0 0 1.5px #EAF3EE; }}
  .tip {{
    font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #92A89D;
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
    min-height: 20px;
  }}
  .tip strong {{ color: #EAF3EE; }}
</style>
</head>
<body>
<div class="card">
  <div class="top">
    <div>
      <div class="kicker">400-SKU Resource Allocation Mosaic</div>
      <div class="title" id="modeTitle">HiGHS MILP — Funded SKUs &amp; Fill Depth</div>
    </div>
    <div class="toggle">
      <button class="tbtn active" id="btnMilp">HiGHS MILP</button>
      <button class="tbtn" id="btnGreedy">Greedy Rule</button>
    </div>
  </div>
  <div class="grid" id="grid"></div>
  <div class="tip">
    <span id="hoverInfo">Hover any tile to inspect Store · SKU allocation</span>
    <span id="summaryInfo"></span>
  </div>
</div>
<script>
const rows = {payload};
// Sort by desired qty descending so structure reads crisply
rows.sort((a, b) => b.d - a.d);
const grid = document.getElementById('grid');
const nodes = [];
let mode = 'milp';

rows.forEach(r => {{
  const d = document.createElement('div');
  d.className = 'cell';
  d.addEventListener('mouseenter', () => {{
    document.getElementById('hoverInfo').innerHTML =
      `Store <strong>${{r.s}}</strong> · SKU <strong>${{r.p}}</strong> | Desired <strong>${{r.d.toFixed(2)}}</strong> · MILP <strong style="color:#4AF0B3;">${{r.m.toFixed(2)}}</strong> · Greedy <strong style="color:#92A89D;">${{r.g.toFixed(2)}}</strong>`;
  }});
  grid.appendChild(d);
  nodes.push(d);
}});

function paint() {{
  let funded = 0, rescued = 0;
  rows.forEach((r, i) => {{
    const val = mode === 'milp' ? r.m : r.g;
    const share = r.d > 0.001 ? Math.min(1, val / r.d) : 0;
    const n = nodes[i];
    if (r.d <= 0.001) {{
      n.style.background = 'rgba(184,224,204,0.06)';
    }} else if (val > 0.001) {{
      funded++;
      if (mode === 'milp' && r.g <= 0.001) {{
        rescued++;
        n.style.background = `rgba(245, 181, 75, ${{(0.45 + 0.55 * share).toFixed(2)}})`; // Gold = rescued by MILP!
      }} else if (mode === 'milp') {{
        n.style.background = `rgba(74, 240, 179, ${{(0.30 + 0.70 * share).toFixed(2)}})`;
      }} else {{
        n.style.background = `rgba(124, 147, 154, ${{(0.35 + 0.65 * share).toFixed(2)}})`;
      }}
    }} else {{
      n.style.background = 'rgba(255, 107, 91, 0.22)'; // Starved SKU
    }}
  }});
  document.getElementById('modeTitle').textContent =
    mode === 'milp' ? 'HiGHS MILP — Mint: funded · Gold: RESCUED from Greedy · Coral: starved' : 'Greedy Priority — Slate: funded · Coral: starved';
  document.getElementById('summaryInfo').innerHTML =
    `Funded: <strong>${{funded}} / 400</strong>` + (mode === 'milp' ? ` · Rescued: <strong style="color:#F5B54B;">+${{rescued}}</strong>` : '');
}}

document.getElementById('btnMilp').addEventListener('click', () => {{
  mode = 'milp';
  document.getElementById('btnMilp').className = 'tbtn active';
  document.getElementById('btnGreedy').className = 'tbtn';
  paint();
}});
document.getElementById('btnGreedy').addEventListener('click', () => {{
  mode = 'greedy';
  document.getElementById('btnGreedy').className = 'tbtn active greedy';
  document.getElementById('btnMilp').className = 'tbtn';
  paint();
}});
paint();
</script>
</body>
</html>"""
    st.iframe(html, width="stretch", height=height)


def render_shock_replay(spike_df: pd.DataFrame, height: int = 315) -> None:
    """Interactive Play/Pause + Day Scrubber replaying the +80% shock & ACI recovery."""
    payload = json.dumps(spike_df[["day", "y_true", "raw_lo", "raw_hi", "cal_lo", "cal_hi", "raw_covered", "cal_covered", "drift_flagged"]].to_dict(orient="records"))
    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Space+Grotesk:wght@500;600;700&display=swap');
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: transparent; font-family: 'Space Grotesk', sans-serif; color: #EAF3EE; padding: 2px; }}
  .card {{
    background: rgba(17, 29, 24, 0.86);
    border: 1px solid rgba(184, 224, 204, 0.16);
    border-radius: 18px;
    padding: 14px 18px 12px 18px;
  }}
  .top {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 8px; flex-wrap: wrap; }}
  .kicker {{ font-family: 'JetBrains Mono', monospace; font-size: 10px; letter-spacing: 0.12em; text-transform: uppercase; color: #4AF0B3; }}
  .title {{ font-size: 14px; font-weight: 600; }}
  .ctrl {{ display: flex; align-items: center; gap: 10px; }}
  .btn {{
    background: linear-gradient(135deg, #4AF0B3, #1F9D73); color: #052017;
    border: none; border-radius: 999px; padding: 5px 14px;
    font-family: 'JetBrains Mono', monospace; font-size: 10.5px; font-weight: 700; cursor: pointer;
  }}
  input[type=range] {{ accent-color: #4AF0B3; width: 170px; cursor: pointer; }}
  svg {{ width: 100%; height: 195px; display: block; }}
  .readout {{
    display: flex; justify-content: space-between; align-items: center; margin-top: 6px;
    font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #92A89D; flex-wrap: wrap; gap: 8px;
  }}
  .alarm {{
    padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 10px;
    background: rgba(255,107,91,0.2); color: #FF6B5B; border: 1px solid rgba(255,107,91,0.45);
  }}
  .ok {{
    padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 10px;
    background: rgba(74,240,179,0.16); color: #4AF0B3; border: 1px solid rgba(74,240,179,0.35);
  }}
</style>
</head>
<body>
<div class="card">
  <div class="top">
    <div>
      <div class="kicker">Animated Stress-Test Replay</div>
      <div class="title">+80% Demand Spike at Day 30 — Online ACI Adaptation</div>
    </div>
    <div class="ctrl">
      <button class="btn" id="play">▶ Play</button>
      <input type="range" id="scrubber" min="4" max="59" value="59"/>
    </div>
  </div>
  <svg id="chart" viewBox="0 0 820 200" preserveAspectRatio="none"></svg>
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
const W = 820, H = 200, PL = 34, PR = 12, PT = 14, PB = 22;
const xOf = d => PL + (d / 59) * (W - PL - PR);
const maxY = Math.max(...rows.map(r => Math.max(r.cal_hi, r.y_true))) * 1.06;
const yOf = v => PT + (1 - v / maxY) * (H - PT - PB);

let cur = 59, timer = null;
function draw(endDay) {{
  svg.innerHTML = '';
  // Grid
  [1, 2, 3, 4, 5].forEach(yv => {{
    if (yv > maxY) return;
    svg.appendChild(el('line', {{ x1: PL, x2: W - PR, y1: yOf(yv), y2: yOf(yv), stroke: 'rgba(184,224,204,0.08)', 'stroke-dasharray': '3 4' }}));
    const t = el('text', {{ x: PL - 6, y: yOf(yv) + 3, 'text-anchor': 'end', fill: '#637A6F', 'font-family': 'JetBrains Mono', 'font-size': 9 }});
    t.textContent = yv;
    svg.appendChild(t);
  }});
  // Shock rule
  svg.appendChild(el('line', {{ x1: xOf(30), x2: xOf(30), y1: PT, y2: H - PB, stroke: '#FF6B5B', 'stroke-dasharray': '5 4', 'stroke-width': 1.6 }}));
  const st = el('text', {{ x: xOf(30) + 5, y: PT + 10, fill: '#FF6B5B', 'font-family': 'JetBrains Mono', 'font-size': 9, 'font-weight': 700 }});
  st.textContent = 'SHOCK +80%';
  svg.appendChild(st);

  const sub = rows.slice(0, endDay + 1);
  // ACI ribbon
  const topPts = sub.map(r => `${{xOf(r.day)}},${{yOf(r.cal_hi)}}`).join(' ');
  const botPts = [...sub].reverse().map(r => `${{xOf(r.day)}},${{yOf(r.cal_lo)}}`).join(' ');
  svg.appendChild(el('polygon', {{ points: `${{topPts}} ${{botPts}}`, fill: 'rgba(74,240,179,0.18)', stroke: 'none' }}));
  // Raw upper dashed
  svg.appendChild(el('polyline', {{ points: sub.map(r => `${{xOf(r.day)}},${{yOf(r.raw_hi)}}`).join(' '), fill: 'none', stroke: '#7C939A', 'stroke-dasharray': '4 3', 'stroke-width': 1.6 }}));
  // ACI upper solid
  svg.appendChild(el('polyline', {{ points: topPts, fill: 'none', stroke: '#4AF0B3', 'stroke-width': 2.2 }}));
  // Actual points
  sub.forEach(r => {{
    svg.appendChild(el('circle', {{
      cx: xOf(r.day), cy: yOf(r.y_true), r: r.day === endDay ? 5 : 3.1,
      fill: r.cal_covered ? '#EAF3EE' : '#FF6B5B',
      stroke: r.day === endDay ? '#4AF0B3' : 'none', 'stroke-width': 1.5
    }}));
  }});

  const last = sub[sub.length - 1];
  const recent = sub.slice(Math.max(0, sub.length - 10));
  const rawC = (recent.reduce((a, b) => a + b.raw_covered, 0) / recent.length * 100).toFixed(0);
  const aciC = (recent.reduce((a, b) => a + b.cal_covered, 0) / recent.length * 100).toFixed(0);
  document.getElementById('readout').innerHTML =
    `<span>Day <strong>${{endDay}}</strong> / 59 · Actual <strong>${{last.y_true.toFixed(2)}}</strong> · ACI Top <strong>${{last.cal_hi.toFixed(2)}}</strong></span>` +
    `<span>10d Raw Cov: <strong>${{rawC}}%</strong> · 10d ACI Cov: <strong style="color:#4AF0B3;">${{aciC}}%</strong></span>` +
    `<span class="${{last.drift_flagged ? 'alarm' : 'ok'}}">${{last.drift_flagged ? 'DRIFT ALARM ACTIVE' : 'CALIBRATED'}}</span>`;
}}

const scrub = document.getElementById('scrubber');
scrub.addEventListener('input', () => {{ cur = parseInt(scrub.value, 10); draw(cur); }});
document.getElementById('play').addEventListener('click', () => {{
  const b = document.getElementById('play');
  if (timer) {{ clearInterval(timer); timer = null; b.textContent = '▶ Play'; return; }}
  if (cur >= 59) cur = 4;
  b.textContent = '❚❚ Pause';
  timer = setInterval(() => {{
    cur++;
    scrub.value = cur;
    draw(cur);
    if (cur >= 59) {{ clearInterval(timer); timer = null; b.textContent = '↻ Replay'; }}
  }}, 120);
}});
draw(cur);
</script>
</body>
</html>"""
    st.iframe(html, width="stretch", height=height)
