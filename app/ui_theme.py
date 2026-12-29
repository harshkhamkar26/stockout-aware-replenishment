"""Botanical-Instrument Design System — deep moss-obsidian studio with hairline glass bezels."""

from __future__ import annotations

import altair as alt
import streamlit as st

PALETTE = {
    "bg": "#0B1210",
    "bg_elev": "#111C18",
    "surface": "rgba(18, 30, 25, 0.78)",
    "surface_solid": "#13201B",
    "surface_hi": "rgba(25, 43, 36, 0.88)",
    "border": "rgba(184, 224, 204, 0.13)",
    "border_strong": "rgba(184, 224, 204, 0.28)",
    "ink": "#EAF3EE",
    "ink_muted": "#92A89D",
    "ink_dim": "#637A6F",
    "mint": "#4AF0B3",          # Primary heirloom signal / optimal / ACI / MILP
    "mint_soft": "rgba(74, 240, 179, 0.13)",
    "emerald": "#1F9D73",
    "saffron": "#F5B54B",       # Drift flag / shortage / warning
    "saffron_soft": "rgba(245, 181, 75, 0.14)",
    "coral": "#FF6B5B",         # Waste / stockout critical / shock
    "coral_soft": "rgba(255, 107, 91, 0.14)",
    "slate": "#7C939A",         # Baseline / raw comparison
    "slate_soft": "rgba(124, 147, 154, 0.15)",
    "sand_soft": "rgba(245, 222, 168, 0.12)",
    "sand_ink": "#EBD7A7",
}


def register_altair_theme() -> None:
    """Register dark botanical-instrument Altair theme matching the glass UI."""
    def _theme() -> dict:
        return {
            "config": {
                "background": "transparent",
                "view": {"stroke": "transparent", "fill": "transparent"},
                "title": {
                    "font": "Space Grotesk, Inter, sans-serif",
                    "fontSize": 14,
                    "fontWeight": 600,
                    "color": PALETTE["ink"],
                    "anchor": "start",
                    "offset": 12,
                },
                "axis": {
                    "domainColor": "rgba(184, 224, 204, 0.22)",
                    "gridColor": "rgba(184, 224, 204, 0.08)",
                    "gridDash": [3, 4],
                    "tickColor": "rgba(184, 224, 204, 0.22)",
                    "labelColor": PALETTE["ink_muted"],
                    "titleColor": PALETTE["ink"],
                    "labelFont": "JetBrains Mono, Consolas, monospace",
                    "labelFontSize": 11,
                    "titleFont": "Space Grotesk, Inter, sans-serif",
                    "titleFontSize": 11.5,
                    "titleFontWeight": 500,
                    "titlePadding": 9,
                },
                "legend": {
                    "labelColor": PALETTE["ink_muted"],
                    "titleColor": PALETTE["ink"],
                    "labelFont": "Space Grotesk, Inter, sans-serif",
                    "labelFontSize": 11.5,
                    "titleFontSize": 11,
                    "orient": "top",
                    "symbolType": "circle",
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
    """Inject atmospheric layered botanical-glass CSS with kinetic micro-interactions."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=JetBrains+Mono:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Space Grotesk', -apple-system, BlinkMacSystemFont, sans-serif;
            color: {PALETTE["ink"]};
        }}

        /* Deep moss-obsidian canvas with subtle ambient light blooms */
        .stApp {{
            background-color: {PALETTE["bg"]};
            background-image:
                radial-gradient(ellipse 68% 45% at 12% -5%, rgba(31, 157, 115, 0.20), transparent 62%),
                radial-gradient(ellipse 52% 40% at 92% 8%, rgba(245, 181, 75, 0.11), transparent 58%),
                radial-gradient(ellipse 55% 45% at 50% 105%, rgba(74, 240, 179, 0.08), transparent 65%),
                linear-gradient(rgba(184, 224, 204, 0.025) 1px, transparent 1px),
                linear-gradient(90deg, rgba(184, 224, 204, 0.025) 1px, transparent 1px);
            background-size: 100% 100%, 100% 100%, 100% 100%, 44px 44px, 44px 44px;
            background-attachment: fixed;
        }}

        .block-container {{
            padding-top: 1.25rem;
            padding-bottom: 3rem;
            max-width: 1400px;
        }}

        /* Sidebar frosted glass */
        section[data-testid="stSidebar"] {{
            background: rgba(11, 19, 16, 0.92);
            border-right: 1px solid {PALETTE["border"]};
            backdrop-filter: blur(18px);
        }}
        section[data-testid="stSidebar"] * {{
            color: {PALETTE["ink"]};
        }}
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] .stMarkdown p {{
            color: {PALETTE["ink_muted"]};
        }}

        /* Force crisp legibility on Streamlit native inputs/labels */
        [data-testid="stWidgetLabel"] label,
        [data-testid="stWidgetLabel"] p,
        .stMarkdown p,
        .stCaption p {{
            color: {PALETTE["ink_muted"]};
        }}
        h1, h2, h3, h4 {{
            color: {PALETTE["ink"]} !important;
            font-family: 'Space Grotesk', sans-serif !important;
            letter-spacing: -0.02em;
        }}

        /* Animated hero masthead */
        @keyframes deskFloatIn {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes pulseDot {{
            0%, 100% {{ box-shadow: 0 0 0 0 rgba(74, 240, 179, 0.55); }}
            50% {{ box-shadow: 0 0 0 7px rgba(74, 240, 179, 0.0); }}
        }}
        @keyframes sheenSweep {{
            0% {{ transform: translateX(-120%) skewX(-18deg); }}
            100% {{ transform: translateX(260%) skewX(-18deg); }}
        }}

        .hero-shell {{
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, rgba(19, 34, 28, 0.88), rgba(13, 22, 19, 0.92));
            border: 1px solid {PALETTE["border_strong"]};
            border-radius: 20px;
            padding: 1.55rem 1.85rem;
            margin-bottom: 1.05rem;
            backdrop-filter: blur(20px);
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(234, 243, 238, 0.12);
            animation: deskFloatIn 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
        }}
        .hero-shell::after {{
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            width: 28%;
            height: 100%;
            background: linear-gradient(90deg, transparent, rgba(74, 240, 179, 0.06), transparent);
            animation: sheenSweep 9s ease-in-out infinite;
            pointer-events: none;
        }}
        .hero-top {{
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            gap: 1.2rem;
            flex-wrap: wrap;
        }}
        .hero-kicker {{
            display: inline-flex;
            align-items: center;
            gap: 0.48rem;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.14em;
            color: {PALETTE["mint"]};
            margin-bottom: 0.38rem;
        }}
        .live-dot {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: {PALETTE["mint"]};
            animation: pulseDot 2.2s infinite;
        }}
        .hero-title {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 2.35rem;
            font-weight: 700;
            line-height: 1.04;
            margin: 0;
            letter-spacing: -0.035em;
            color: {PALETTE["ink"]};
        }}
        .hero-title em {{
            font-family: 'Instrument Serif', Georgia, serif;
            font-style: italic;
            font-weight: 400;
            font-size: 2.55rem;
            color: {PALETTE["mint"]};
            letter-spacing: -0.01em;
        }}
        .hero-sub {{
            font-size: 0.92rem;
            color: {PALETTE["ink_muted"]};
            margin: 0.45rem 0 0 0;
            max-width: 720px;
            line-height: 1.48;
        }}
        .pill-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            align-items: center;
        }}
        .pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.32rem;
            padding: 0.28rem 0.72rem;
            border-radius: 999px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.70rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            white-space: nowrap;
            backdrop-filter: blur(10px);
        }}
        .pill-mint {{ background: {PALETTE["mint_soft"]}; color: {PALETTE["mint"]}; border: 1px solid rgba(74, 240, 179, 0.34); }}
        .pill-saffron {{ background: {PALETTE["saffron_soft"]}; color: {PALETTE["saffron"]}; border: 1px solid rgba(245, 181, 75, 0.34); }}
        .pill-coral {{ background: {PALETTE["coral_soft"]}; color: {PALETTE["coral"]}; border: 1px solid rgba(255, 107, 91, 0.36); }}
        .pill-slate {{ background: {PALETTE["slate_soft"]}; color: #C2D2D6; border: 1px solid rgba(124, 147, 154, 0.30); }}
        .pill-sand {{ background: {PALETTE["sand_soft"]}; color: {PALETTE["sand_ink"]}; border: 1px solid rgba(235, 215, 167, 0.28); }}

        /* Interactive hovering KPI instrument tiles */
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
            gap: 0.85rem;
            margin-bottom: 1rem;
        }}
        .kpi-tile {{
            position: relative;
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 16px;
            padding: 1rem 1.15rem;
            backdrop-filter: blur(14px);
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.25), inset 0 1px 0 rgba(255, 255, 255, 0.06);
            transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.22s ease, box-shadow 0.22s ease;
            overflow: hidden;
        }}
        .kpi-tile:hover {{
            transform: translateY(-3px);
            border-color: {PALETTE["border_strong"]};
            box-shadow: 0 16px 38px rgba(0, 0, 0, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.12);
        }}
        .kpi-tile::before {{
            content: "";
            position: absolute;
            top: 0; left: 0; right: 0; height: 2px;
        }}
        .kpi-tile.mint::before {{ background: linear-gradient(90deg, {PALETTE["mint"]}, transparent); }}
        .kpi-tile.saffron::before {{ background: linear-gradient(90deg, {PALETTE["saffron"]}, transparent); }}
        .kpi-tile.coral::before {{ background: linear-gradient(90deg, {PALETTE["coral"]}, transparent); }}
        .kpi-tile.slate::before {{ background: linear-gradient(90deg, {PALETTE["slate"]}, transparent); }}

        .kpi-label {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.69rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: {PALETTE["ink_muted"]};
            margin-bottom: 0.32rem;
        }}
        .kpi-value {{
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 1.65rem;
            font-weight: 700;
            color: {PALETTE["ink"]};
            line-height: 1.15;
            letter-spacing: -0.02em;
        }}
        .kpi-meta {{
            font-size: 0.77rem;
            color: {PALETTE["ink_muted"]};
            margin-top: 0.28rem;
        }}

        /* Glassmorphic reason & warning callouts */
        .signal-bar {{
            background: rgba(19, 34, 28, 0.72);
            border: 1px solid rgba(74, 240, 179, 0.26);
            border-left: 4px solid {PALETTE["mint"]};
            border-radius: 14px;
            padding: 0.95rem 1.2rem;
            margin: 0.55rem 0 1rem 0;
            font-size: 0.90rem;
            line-height: 1.54;
            color: {PALETTE["ink"]};
            backdrop-filter: blur(12px);
        }}
        .signal-bar.amber {{
            border-color: rgba(245, 181, 75, 0.32);
            border-left-color: {PALETTE["saffron"]};
            background: rgba(46, 35, 18, 0.45);
        }}
        .signal-bar.coral {{
            border-color: rgba(255, 107, 91, 0.38);
            border-left-color: {PALETTE["coral"]};
            background: rgba(54, 23, 21, 0.52);
        }}

        /* Custom sleek pill tab bar */
        div[data-baseweb="tab-list"] {{
            gap: 0.35rem;
            background: rgba(16, 27, 23, 0.80);
            border: 1px solid {PALETTE["border"]};
            border-radius: 14px;
            padding: 0.32rem;
            margin-bottom: 1.1rem;
            backdrop-filter: blur(14px);
        }}
        button[data-baseweb="tab"] {{
            border-radius: 10px !important;
            padding: 0.50rem 1.05rem !important;
            font-family: 'Space Grotesk', sans-serif !important;
            font-weight: 600 !important;
            font-size: 0.84rem !important;
            color: {PALETTE["ink_muted"]} !important;
            transition: all 0.18s ease !important;
            border: none !important;
        }}
        button[data-baseweb="tab"]:hover {{
            color: {PALETTE["ink"]} !important;
            background: rgba(74, 240, 179, 0.08) !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            background: linear-gradient(135deg, {PALETTE["mint"]}, {PALETTE["emerald"]}) !important;
            color: #062118 !important;
            box-shadow: 0 4px 16px rgba(74, 240, 179, 0.25) !important;
        }}
        div[data-baseweb="tab-highlight"] {{ display: none !important; }}

        /* Subtle glass wrapper for failure cards */
        .fail-card {{
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 14px;
            padding: 0.95rem 1.15rem;
            margin-bottom: 0.65rem;
            transition: border-color 0.2s ease, transform 0.2s ease;
        }}
        .fail-card:hover {{
            border-color: {PALETTE["border_strong"]};
            transform: translateX(3px);
        }}
        .fail-title {{
            font-size: 0.95rem;
            font-weight: 600;
            color: {PALETTE["ink"]};
            margin: 0.25rem 0;
        }}
        .fail-body {{
            font-size: 0.84rem;
            color: {PALETTE["ink_muted"]};
            line-height: 1.5;
        }}

        /* Section kicker label */
        .sec-kicker {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: {PALETTE["mint"]};
            margin-bottom: 0.1rem;
        }}

        /* Dataframe dark border polish */
        [data-testid="stDataFrame"] {{
            border: 1px solid {PALETTE["border"]};
            border-radius: 14px;
            overflow: hidden;
        }}

        /* Primary button mint glow */
        button[kind="primary"] {{
            background: linear-gradient(135deg, {PALETTE["mint"]}, {PALETTE["emerald"]}) !important;
            color: #052017 !important;
            border: none !important;
            font-weight: 700 !important;
            border-radius: 10px !important;
            box-shadow: 0 6px 20px rgba(74, 240, 179, 0.24) !important;
            transition: transform 0.16s ease, box-shadow 0.16s ease !important;
        }}
        button[kind="primary"]:hover {{
            transform: translateY(-1px) !important;
            box-shadow: 0 10px 26px rgba(74, 240, 179, 0.36) !important;
        }}

        header[data-testid="stHeader"] {{ background: transparent; }}
        footer {{ visibility: hidden; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_strip(items: list[tuple[str, str, str, str]]) -> None:
    """Render kinetic glass KPI instrument tiles: (label, value, meta, accent)."""
    boxes = [
        f'<div class="kpi-tile {accent}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-meta">{meta}</div>'
        f"</div>"
        for label, value, meta, accent in items
    ]
    st.markdown(f'<div class="kpi-grid">{"".join(boxes)}</div>', unsafe_allow_html=True)
