"""Visual design tokens, editorial CSS, and Altair theme for 'The 6 AM Produce Desk'."""

from __future__ import annotations

import altair as alt
import streamlit as st

# Warm, calm, high-contrast grocery-ops palette (WCAG AA+ against #F6F4EE / #FFFFFF)
PALETTE = {
    "canvas": "#F6F4EE",
    "surface": "#FFFFFF",
    "surface_soft": "#FAF8F3",
    "border": "#E2DDD2",
    "border_strong": "#CFC7B8",
    "ink": "#1B2421",
    "ink_muted": "#56635E",
    "pine": "#1F5C4A",        # Primary accent / optimal / healthy
    "pine_soft": "#E5F0EC",
    "sage": "#4E8F78",        # Secondary positive / ACI band
    "amber": "#B86214",       # Drift flag / caution / shortage
    "amber_soft": "#FAF0E1",
    "clay": "#B23A30",        # Critical / waste / P5 failure zone
    "clay_soft": "#FAEAE8",
    "slate": "#64748B",       # Baseline / raw / neutral comparison
    "slate_soft": "#EEF1F4",
    "sand": "#EFE9D8",        # Explicit "Simulated Assumption" pill
    "sand_ink": "#5F5234",
}


def register_altair_theme() -> None:
    """Register a clean editorial Altair theme matching the Streamlit UI."""
    def _theme() -> dict:
        return {
            "config": {
                "background": "transparent",
                "view": {"stroke": "transparent", "fill": PALETTE["surface"]},
                "title": {
                    "font": "Plus Jakarta Sans, Inter, sans-serif",
                    "fontSize": 14,
                    "fontWeight": 600,
                    "color": PALETTE["ink"],
                    "anchor": "start",
                    "offset": 10,
                },
                "axis": {
                    "domainColor": PALETTE["border_strong"],
                    "gridColor": "#EDE8DD",
                    "gridDash": [2, 3],
                    "tickColor": PALETTE["border_strong"],
                    "labelColor": PALETTE["ink_muted"],
                    "titleColor": PALETTE["ink"],
                    "labelFont": "JetBrains Mono, Consolas, monospace",
                    "labelFontSize": 11,
                    "titleFont": "Plus Jakarta Sans, Inter, sans-serif",
                    "titleFontSize": 11.5,
                    "titleFontWeight": 600,
                    "titlePadding": 8,
                },
                "legend": {
                    "labelColor": PALETTE["ink_muted"],
                    "titleColor": PALETTE["ink"],
                    "labelFont": "Plus Jakarta Sans, Inter, sans-serif",
                    "labelFontSize": 11.5,
                    "titleFontSize": 11,
                    "orient": "top",
                    "symbolType": "circle",
                },
                "range": {
                    "category": [
                        PALETTE["pine"],
                        PALETTE["amber"],
                        PALETTE["slate"],
                        PALETTE["clay"],
                        PALETTE["sage"],
                    ]
                },
            }
        }

    alt.themes.register("produce_desk", _theme)
    alt.themes.enable("produce_desk")


def inject_css() -> None:
    """Inject refined editorial CSS into the Streamlit page."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: {PALETTE["ink"]};
        }}

        .stApp {{
            background-color: {PALETTE["canvas"]};
        }}

        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1360px;
        }}

        /* Sidebar */
        section[data-testid="stSidebar"] {{
            background-color: {PALETTE["surface"]};
            border-right: 1px solid {PALETTE["border"]};
        }}

        /* Hero masthead */
        .desk-masthead {{
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1.25rem;
            flex-wrap: wrap;
        }}
        .desk-eyebrow {{
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: {PALETTE["pine"]};
            margin-bottom: 0.25rem;
        }}
        .desk-title {{
            font-size: 1.65rem;
            font-weight: 700;
            line-height: 1.18;
            color: {PALETTE["ink"]};
            margin: 0;
            letter-spacing: -0.02em;
        }}
        .desk-subtitle {{
            font-size: 0.90rem;
            color: {PALETTE["ink_muted"]};
            margin: 0.30rem 0 0 0;
        }}
        .desk-badge-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            align-items: center;
        }}

        /* Assumption & status pills */
        .pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.32rem;
            padding: 0.24rem 0.65rem;
            border-radius: 999px;
            font-size: 0.73rem;
            font-weight: 600;
            white-space: nowrap;
        }}
        .pill-sand {{
            background: {PALETTE["sand"]};
            color: {PALETTE["sand_ink"]};
            border: 1px solid #DFD5BE;
        }}
        .pill-pine {{
            background: {PALETTE["pine_soft"]};
            color: {PALETTE["pine"]};
            border: 1px solid #C5DDD5;
        }}
        .pill-amber {{
            background: {PALETTE["amber_soft"]};
            color: {PALETTE["amber"]};
            border: 1px solid #E9D0AE;
        }}
        .pill-clay {{
            background: {PALETTE["clay_soft"]};
            color: {PALETTE["clay"]};
            border: 1px solid #E7C3BF;
        }}
        .pill-slate {{
            background: {PALETTE["slate_soft"]};
            color: {PALETTE["slate"]};
            border: 1px solid #D7DFE6;
        }}

        /* Surface cards */
        .desk-card {{
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 12px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
        }}
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
            gap: 0.75rem;
            margin-bottom: 0.9rem;
        }}
        .kpi-box {{
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 12px;
            padding: 0.85rem 1rem;
        }}
        .kpi-box.accent-pine {{ border-left: 4px solid {PALETTE["pine"]}; }}
        .kpi-box.accent-amber {{ border-left: 4px solid {PALETTE["amber"]}; }}
        .kpi-box.accent-clay {{ border-left: 4px solid {PALETTE["clay"]}; }}
        .kpi-box.accent-slate {{ border-left: 4px solid {PALETTE["slate"]}; }}

        .kpi-label {{
            font-size: 0.73rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {PALETTE["ink_muted"]};
            margin-bottom: 0.25rem;
        }}
        .kpi-value {{
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 1.45rem;
            font-weight: 600;
            color: {PALETTE["ink"]};
            line-height: 1.2;
        }}
        .kpi-meta {{
            font-size: 0.76rem;
            color: {PALETTE["ink_muted"]};
            margin-top: 0.22rem;
        }}

        /* Reason callout card */
        .reason-card {{
            background: {PALETTE["surface_soft"]};
            border: 1px solid {PALETTE["border"]};
            border-left: 4px solid {PALETTE["pine"]};
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            margin: 0.5rem 0 0.9rem 0;
            font-size: 0.90rem;
            line-height: 1.5;
        }}
        .reason-card.warn {{
            border-left-color: {PALETTE["clay"]};
            background: {PALETTE["clay_soft"]};
        }}

        /* Clean native tabs */
        div[data-baseweb="tab-list"] {{
            gap: 0.35rem;
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 12px;
            padding: 0.3rem;
            margin-bottom: 0.9rem;
        }}
        button[data-baseweb="tab"] {{
            border-radius: 9px !important;
            padding: 0.45rem 0.95rem !important;
            font-weight: 600 !important;
            font-size: 0.85rem !important;
            color: {PALETTE["ink_muted"]} !important;
            border: none !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            background: {PALETTE["pine"]} !important;
            color: #FFFFFF !important;
        }}
        div[data-baseweb="tab-highlight"] {{
            display: none !important;
        }}

        /* Failure matrix card */
        .fail-card {{
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.6rem;
        }}
        .fail-title {{
            font-size: 0.93rem;
            font-weight: 700;
            color: {PALETTE["ink"]};
            margin-bottom: 0.25rem;
        }}
        .fail-body {{
            font-size: 0.84rem;
            color: {PALETTE["ink_muted"]};
            line-height: 1.45;
        }}

        /* Monospace metric font inside Streamlit native metric widgets */
        [data-testid="stMetricValue"] {{
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
        }}

        /* Hide default Streamlit footer clutter */
        footer {{ visibility: hidden; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_strip(items: list[tuple[str, str, str, str]]) -> None:
    """Render a crisp row of KPI boxes: (label, value, meta, accent_color_key)."""
    boxes = []
    for label, value, meta, accent in items:
        boxes.append(
            f'<div class="kpi-box accent-{accent}">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f'<div class="kpi-meta">{meta}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="kpi-grid">{"".join(boxes)}</div>', unsafe_allow_html=True)
