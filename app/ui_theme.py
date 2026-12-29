"""ShelfPulse Design System — Sora + Fraunces + DM Sans + JetBrains Mono on deep moss-obsidian."""

from __future__ import annotations

import altair as alt
import streamlit as st

PALETTE = {
    "bg": "#0B1210",
    "bg_elev": "#111C18",
    "surface": "rgba(18, 30, 25, 0.82)",
    "surface_solid": "#13201B",
    "surface_hi": "rgba(25, 43, 36, 0.92)",
    "border": "rgba(184, 224, 204, 0.16)",
    "border_strong": "rgba(184, 224, 204, 0.30)",
    "ink": "#F1F7F4",
    "ink_muted": "#AEC2B8",       # Lifted for crisp WCAG AA+ readability on dark bg
    "ink_dim": "#859E92",
    "mint": "#4AF0B3",
    "mint_soft": "rgba(74, 240, 179, 0.14)",
    "emerald": "#1F9D73",
    "saffron": "#F7BC58",
    "saffron_soft": "rgba(247, 188, 88, 0.15)",
    "coral": "#FF7666",
    "coral_soft": "rgba(255, 118, 102, 0.15)",
    "slate": "#90A8B0",
    "slate_soft": "rgba(144, 168, 176, 0.16)",
    "sand_soft": "rgba(245, 222, 168, 0.14)",
    "sand_ink": "#F2DFB2",
}


def register_altair_theme() -> None:
    """Register legible high-contrast Altair theme matching DM Sans + JetBrains Mono."""
    def _theme() -> dict:
        return {
            "config": {
                "background": "transparent",
                "view": {"stroke": "transparent", "fill": "transparent"},
                "title": {
                    "font": "Sora, DM Sans, sans-serif",
                    "fontSize": 15.5,
                    "fontWeight": 600,
                    "color": PALETTE["ink"],
                    "anchor": "start",
                    "offset": 14,
                },
                "axis": {
                    "domainColor": "rgba(184, 224, 204, 0.28)",
                    "gridColor": "rgba(184, 224, 204, 0.10)",
                    "gridDash": [3, 4],
                    "tickColor": "rgba(184, 224, 204, 0.28)",
                    "labelColor": PALETTE["ink_muted"],
                    "titleColor": PALETTE["ink"],
                    "labelFont": "DM Sans, sans-serif",
                    "labelFontSize": 12.2,
                    "labelLimit": 240,
                    "titleFont": "DM Sans, sans-serif",
                    "titleFontSize": 12.8,
                    "titleFontWeight": 600,
                    "titlePadding": 10,
                },
                "legend": {
                    "labelColor": PALETTE["ink"],
                    "titleColor": PALETTE["ink"],
                    "labelFont": "DM Sans, sans-serif",
                    "labelFontSize": 12.5,
                    "labelLimit": 260,
                    "titleFont": "DM Sans, sans-serif",
                    "titleFontSize": 12,
                    "orient": "top",
                    "symbolType": "circle",
                    "symbolSize": 110,
                    "padding": 6,
                },
                "range": {
                    "category": [
                        PALETTE["mint"],
                        PALETTE["saffron"],
                        PALETTE["coral"],
                        PALETTE["slate"],
                        PALETTE["emerald"],
                    ]
                },
            }
        }

    alt.themes.register("botanical_instrument", _theme)
    alt.themes.enable("botanical_instrument")


def inject_css() -> None:
    """Inject cohesive Sora / Fraunces / DM Sans / JetBrains Mono typography & high-contrast styles."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=Fraunces:ital,opsz,wght@0,9..144,600;1,9..144,500;1,9..144,700&family=JetBrains+Mono:wght@500;600;700&family=Sora:wght@500;600;700;800&display=swap');

        /* Global body typography */
        html, body, .stApp, [class*="css"] {{
            font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
            font-size: 15px;
            color: {PALETTE["ink"]};
        }}

        /* Deep moss-obsidian canvas with soft ambient glow */
        .stApp {{
            background-color: {PALETTE["bg"]};
            background-image:
                radial-gradient(ellipse 68% 45% at 12% -5%, rgba(31, 157, 115, 0.22), transparent 62%),
                radial-gradient(ellipse 52% 40% at 92% 8%, rgba(247, 188, 88, 0.12), transparent 58%),
                radial-gradient(ellipse 55% 45% at 50% 105%, rgba(74, 240, 179, 0.08), transparent 65%),
                linear-gradient(rgba(184, 224, 204, 0.025) 1px, transparent 1px),
                linear-gradient(90deg, rgba(184, 224, 204, 0.025) 1px, transparent 1px);
            background-size: 100% 100%, 100% 100%, 100% 100%, 44px 44px, 44px 44px;
            background-attachment: fixed;
        }}

        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 3.2rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 1440px;
        }}

        /* Headings scale (Sora geometric display) */
        h1 {{ font-family: 'Sora', sans-serif !important; font-weight: 800 !important; letter-spacing: -0.03em !important; color: {PALETTE["ink"]} !important; }}
        h2 {{ font-family: 'Sora', sans-serif !important; font-size: 1.55rem !important; font-weight: 700 !important; color: {PALETTE["ink"]} !important; margin-top: 0.4rem !important; }}
        h3 {{ font-family: 'Sora', sans-serif !important; font-size: 1.32rem !important; font-weight: 700 !important; color: {PALETTE["ink"]} !important; margin-top: 0.35rem !important; }}
        h4 {{ font-family: 'Sora', sans-serif !important; font-size: 1.12rem !important; font-weight: 600 !important; color: {PALETTE["ink"]} !important; }}

        /* Crisp readable labels, body copy, captions */
        [data-testid="stWidgetLabel"] label,
        [data-testid="stWidgetLabel"] p {{
            font-family: 'DM Sans', sans-serif !important;
            font-size: 0.92rem !important;
            font-weight: 600 !important;
            color: {PALETTE["ink"]} !important;
            line-height: 1.35 !important;
        }}
        .stMarkdown p, .stMarkdown li {{
            font-size: 0.96rem !important;
            line-height: 1.55 !important;
            color: {PALETTE["ink_muted"]};
        }}
        .stCaption, .stCaption p, [data-testid="stCaptionContainer"] p {{
            font-size: 0.88rem !important;
            line-height: 1.5 !important;
            color: {PALETTE["ink_muted"]} !important;
        }}

        /* Sidebar frosted glass & high contrast */
        section[data-testid="stSidebar"] {{
            background: rgba(11, 19, 16, 0.95) !important;
            border-right: 1px solid {PALETTE["border"]};
            backdrop-filter: blur(18px);
        }}
        section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{
            font-size: 0.92rem !important;
            font-weight: 600 !important;
            color: {PALETTE["ink"]} !important;
        }}

        /* Native dark-mode control legibility (inputs, selects, radios, sliders, expanders) */
        div[data-baseweb="select"] > div {{
            background-color: #13211C !important;
            border: 1px solid {PALETTE["border_strong"]} !important;
            border-radius: 10px !important;
            color: {PALETTE["ink"]} !important;
            font-size: 0.94rem !important;
        }}
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] div {{
            color: {PALETTE["ink"]} !important;
            font-family: 'DM Sans', sans-serif !important;
        }}
        input[type="text"], input[type="number"] {{
            background-color: #13211C !important;
            color: {PALETTE["ink"]} !important;
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.94rem !important;
            border-radius: 9px !important;
        }}
        div[data-baseweb="input"] {{
            background-color: #13211C !important;
            border: 1px solid {PALETTE["border_strong"]} !important;
            border-radius: 10px !important;
        }}
        [data-testid="stRadio"] label span,
        [data-testid="stRadio"] label p {{
            font-size: 0.92rem !important;
            font-weight: 600 !important;
            color: {PALETTE["ink"]} !important;
        }}
        [data-testid="stToggle"] label p {{
            font-size: 0.92rem !important;
            font-weight: 600 !important;
            color: {PALETTE["ink"]} !important;
        }}
        [data-testid="stSlider"] [data-testid="stTickBarMin"],
        [data-testid="stSlider"] [data-testid="stTickBarMax"],
        [data-testid="stThumbValue"] {{
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.86rem !important;
            font-weight: 600 !important;
            color: {PALETTE["mint"]} !important;
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary:hover,
        [data-testid="stExpander"] summary[aria-expanded="true"],
        [data-testid="stExpander"] summary p {{
            font-family: 'Sora', sans-serif !important;
            font-size: 0.96rem !important;
            font-weight: 600 !important;
            color: {PALETTE["ink"]} !important;
            background-color: transparent !important;
        }}
        [data-testid="stExpander"] {{
            background: rgba(18, 30, 25, 0.82) !important;
            border: 1px solid {PALETTE["border_strong"]} !important;
            border-radius: 14px !important;
            overflow: hidden !important;
        }}
        [data-testid="stExpander"] details {{
            background: transparent !important;
        }}
        [data-testid="stExpanderDetails"] {{
            background: rgba(12, 20, 17, 0.78) !important;
            border-top: 1px solid {PALETTE["border"]} !important;
        }}
        [data-testid="stTooltipHoverTarget"] svg,
        [data-testid="stWidgetLabel"] svg {{
            color: {PALETTE["ink_muted"]} !important;
            fill: {PALETTE["ink_muted"]} !important;
            opacity: 0.9 !important;
        }}
        input::placeholder {{
            color: {PALETTE["ink_dim"]} !important;
            opacity: 1 !important;
        }}
        /* Make code blocks seamlessly dark */
        [data-testid="stCode"] pre,
        [data-testid="stCodeBlock"] pre {{
            background-color: #0D1714 !important;
            border: 1px solid {PALETTE["border"]} !important;
            border-radius: 10px !important;
            color: {PALETTE["ink"]} !important;
        }}

        /* Dropdown menu popup */
        ul[role="listbox"] {{
            background-color: #12201B !important;
            border: 1px solid {PALETTE["border_strong"]} !important;
        }}
        ul[role="listbox"] li {{
            color: {PALETTE["ink"]} !important;
            font-family: 'DM Sans', sans-serif !important;
            font-size: 0.92rem !important;
        }}
        ul[role="listbox"] li:hover {{
            background-color: rgba(74, 240, 179, 0.16) !important;
        }}

        /* Animations */
        @keyframes deskFloatIn {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes pulseDot {{
            0%, 100% {{ box-shadow: 0 0 0 0 rgba(74, 240, 179, 0.55); }}
            50% {{ box-shadow: 0 0 0 8px rgba(74, 240, 179, 0.0); }}
        }}
        @keyframes sheenSweep {{
            0% {{ transform: translateX(-120%) skewX(-18deg); }}
            100% {{ transform: translateX(260%) skewX(-18deg); }}
        }}

        /* Hero masthead */
        .hero-shell {{
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, rgba(19, 34, 28, 0.90), rgba(13, 22, 19, 0.94));
            border: 1px solid {PALETTE["border_strong"]};
            border-radius: 22px;
            padding: 1.7rem 2rem;
            margin-bottom: 1.15rem;
            backdrop-filter: blur(20px);
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(234, 243, 238, 0.12);
            animation: deskFloatIn 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
        }}
        .hero-shell::after {{
            content: "";
            position: absolute;
            top: 0; left: 0; width: 26%; height: 100%;
            background: linear-gradient(90deg, transparent, rgba(74, 240, 179, 0.06), transparent);
            animation: sheenSweep 10s ease-in-out infinite;
            pointer-events: none;
        }}
        .hero-top {{
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            gap: 1.3rem;
            flex-wrap: wrap;
        }}
        .hero-kicker {{
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.14em;
            color: {PALETTE["mint"]};
            margin-bottom: 0.42rem;
        }}
        .live-dot {{
            width: 8px; height: 8px; border-radius: 50%;
            background: {PALETTE["mint"]};
            animation: pulseDot 2.2s infinite;
        }}
        .hero-title {{
            font-family: 'Sora', sans-serif !important;
            font-size: 2.75rem !important;
            font-weight: 800 !important;
            line-height: 1.06 !important;
            margin: 0 !important;
            letter-spacing: -0.04em !important;
            color: {PALETTE["ink"]} !important;
        }}
        .hero-title em {{
            font-family: 'Fraunces', Georgia, serif !important;
            font-style: italic !important;
            font-weight: 600 !important;
            font-size: 2.95rem !important;
            color: {PALETTE["mint"]} !important;
            letter-spacing: -0.02em !important;
        }}
        .hero-sub {{
            font-family: 'DM Sans', sans-serif;
            font-size: 1.02rem;
            color: {PALETTE["ink_muted"]};
            margin: 0.55rem 0 0 0;
            max-width: 760px;
            line-height: 1.55;
        }}
        .hero-sub strong {{ color: {PALETTE["ink"]}; }}

        .pill-row {{ display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center; }}
        .pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.34rem 0.82rem;
            border-radius: 999px;
            font-family: 'DM Sans', sans-serif;
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.01em;
            white-space: nowrap;
        }}
        .pill-mint {{ background: {PALETTE["mint_soft"]}; color: {PALETTE["mint"]}; border: 1px solid rgba(74, 240, 179, 0.38); }}
        .pill-saffron {{ background: {PALETTE["saffron_soft"]}; color: {PALETTE["saffron"]}; border: 1px solid rgba(247, 188, 88, 0.38); }}
        .pill-coral {{ background: {PALETTE["coral_soft"]}; color: {PALETTE["coral"]}; border: 1px solid rgba(255, 118, 102, 0.40); }}
        .pill-slate {{ background: {PALETTE["slate_soft"]}; color: #D5E2E6; border: 1px solid rgba(144, 168, 176, 0.34); }}
        .pill-sand {{ background: {PALETTE["sand_soft"]}; color: {PALETTE["sand_ink"]}; border: 1px solid rgba(242, 223, 178, 0.32); }}

        /* KPI Tiles */
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 0.9rem;
            margin-bottom: 1.05rem;
        }}
        .kpi-tile {{
            position: relative;
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 16px;
            padding: 1.1rem 1.25rem;
            backdrop-filter: blur(14px);
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.25), inset 0 1px 0 rgba(255, 255, 255, 0.06);
            transition: transform 0.22s ease, border-color 0.22s ease;
            overflow: hidden;
        }}
        .kpi-tile:hover {{ transform: translateY(-3px); border-color: {PALETTE["border_strong"]}; }}
        .kpi-tile::before {{ content: ""; position: absolute; top: 0; left: 0; right: 0; height: 3px; }}
        .kpi-tile.mint::before {{ background: linear-gradient(90deg, {PALETTE["mint"]}, transparent); }}
        .kpi-tile.saffron::before {{ background: linear-gradient(90deg, {PALETTE["saffron"]}, transparent); }}
        .kpi-tile.coral::before {{ background: linear-gradient(90deg, {PALETTE["coral"]}, transparent); }}
        .kpi-tile.slate::before {{ background: linear-gradient(90deg, {PALETTE["slate"]}, transparent); }}

        .kpi-label {{
            font-family: 'DM Sans', sans-serif;
            font-size: 0.80rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: {PALETTE["ink_muted"]};
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 1.92rem;
            font-weight: 700;
            color: {PALETTE["ink"]};
            line-height: 1.15;
            letter-spacing: -0.02em;
        }}
        .kpi-meta {{
            font-family: 'DM Sans', sans-serif;
            font-size: 0.86rem;
            color: {PALETTE["ink_muted"]};
            margin-top: 0.32rem;
        }}

        /* Signal callouts */
        .signal-bar {{
            background: rgba(19, 34, 28, 0.78);
            border: 1px solid rgba(74, 240, 179, 0.28);
            border-left: 4px solid {PALETTE["mint"]};
            border-radius: 14px;
            padding: 1.05rem 1.3rem;
            margin: 0.65rem 0 1.05rem 0;
            font-family: 'DM Sans', sans-serif;
            font-size: 0.98rem;
            line-height: 1.6;
            color: {PALETTE["ink"]};
        }}
        .signal-bar.amber {{
            border-color: rgba(247, 188, 88, 0.36);
            border-left-color: {PALETTE["saffron"]};
            background: rgba(46, 35, 18, 0.50);
        }}
        .signal-bar.coral {{
            border-color: rgba(255, 118, 102, 0.42);
            border-left-color: {PALETTE["coral"]};
            background: rgba(54, 23, 21, 0.56);
        }}

        /* Tab bar */
        div[data-baseweb="tab-list"] {{
            gap: 0.4rem;
            background: rgba(16, 27, 23, 0.84);
            border: 1px solid {PALETTE["border"]};
            border-radius: 14px;
            padding: 0.36rem;
            margin-bottom: 1.2rem;
            flex-wrap: wrap;
        }}
        button[data-baseweb="tab"] {{
            border-radius: 10px !important;
            padding: 0.58rem 1.15rem !important;
            font-family: 'Sora', sans-serif !important;
            font-weight: 600 !important;
            font-size: 0.90rem !important;
            color: {PALETTE["ink_muted"]} !important;
            background: transparent !important;
            border: none !important;
            white-space: nowrap !important;
        }}
        button[data-baseweb="tab"] p,
        button[data-baseweb="tab"] span {{
            color: inherit !important;
        }}
        button[data-baseweb="tab"]:hover {{
            color: {PALETTE["ink"]} !important;
            background: rgba(74, 240, 179, 0.12) !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            background: linear-gradient(135deg, {PALETTE["mint"]}, {PALETTE["emerald"]}) !important;
            color: #052017 !important;
            box-shadow: 0 4px 16px rgba(74, 240, 179, 0.28) !important;
        }}
        div[data-baseweb="tab-highlight"] {{ display: none !important; }}

        /* Failure cards */
        .fail-card {{
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 14px;
            padding: 1.05rem 1.25rem;
            margin-bottom: 0.75rem;
            transition: border-color 0.2s ease, transform 0.2s ease;
        }}
        .fail-card:hover {{ border-color: {PALETTE["border_strong"]}; transform: translateX(3px); }}
        .fail-title {{
            font-family: 'Sora', sans-serif;
            font-size: 1.06rem;
            font-weight: 700;
            color: {PALETTE["ink"]};
            margin: 0.45rem 0 0.28rem 0;
        }}
        .fail-body {{
            font-family: 'DM Sans', sans-serif;
            font-size: 0.94rem;
            color: {PALETTE["ink_muted"]};
            line-height: 1.55;
        }}

        /* Section kicker */
        .sec-kicker {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: {PALETTE["mint"]};
            margin-bottom: 0.2rem;
        }}

        /* Dataframe crisp container */
        [data-testid="stDataFrame"] {{
            border: 1px solid {PALETTE["border"]};
            border-radius: 14px;
            overflow: hidden;
            font-size: 0.90rem !important;
        }}

        /* Primary button */
        button[kind="primary"] {{
            background: linear-gradient(135deg, {PALETTE["mint"]}, {PALETTE["emerald"]}) !important;
            color: #052017 !important;
            border: none !important;
            font-family: 'Sora', sans-serif !important;
            font-size: 0.94rem !important;
            font-weight: 700 !important;
            padding: 0.55rem 1.2rem !important;
            border-radius: 10px !important;
            box-shadow: 0 6px 20px rgba(74, 240, 179, 0.26) !important;
        }}

        /* Responsive adjustments so nothing squashes on smaller viewports */
        @media (max-width: 960px) {{
            .hero-title {{ font-size: 2.05rem !important; }}
            .hero-title em {{ font-size: 2.2rem !important; }}
            .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
            .logic-flow {{ grid-template-columns: 1fr !important; }}
            .logic-op {{ display: none !important; }}
        }}

        header[data-testid="stHeader"] {{ background: transparent; }}
        footer {{ visibility: hidden; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_strip(items: list[tuple[str, str, str, str]]) -> None:
    """Render high-contrast KPI tiles: (label, value, meta, accent)."""
    boxes = [
        f'<div class="kpi-tile {accent}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-meta">{meta}</div>'
        f"</div>"
        for label, value, meta, accent in items
    ]
    st.markdown(f'<div class="kpi-grid">{"".join(boxes)}</div>', unsafe_allow_html=True)
