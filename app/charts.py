"""Reusable Altair visualization builders for Project 03."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from ui_theme import PALETTE


def chart_sku_history_and_band(sku_hist: pd.DataFrame, aci_margin: float) -> alt.Chart:
    """21-day SKU demand history: observed vs recovered sales + ACI 80% uncertainty ribbon."""
    df = sku_hist.sort_values("dt").copy()
    df["date"] = pd.to_datetime(df["dt"])
    df["cal_q10"] = np.maximum(0.0, df["q10"] - aci_margin)
    df["cal_q90"] = df["q90"] + aci_margin
    df["status_label"] = np.where(df["stock_hour6_22_cnt"] > 0, "Censored day (stockout)", "Fully in-stock day")

    band = (
        alt.Chart(df)
        .mark_area(color=PALETTE["sage"], opacity=0.22)
        .encode(
            x=alt.X("date:T", title="Date"),
            y=alt.Y("cal_q10:Q", title="Normalized daily units"),
            y2="cal_q90:Q",
            tooltip=[
                alt.Tooltip("dt:N", title="Date"),
                alt.Tooltip("cal_q10:Q", format=".2f", title="ACI q10"),
                alt.Tooltip("q50:Q", format=".2f", title="Median q50"),
                alt.Tooltip("cal_q90:Q", format=".2f", title="ACI q90"),
            ],
        )
    )
    med_line = (
        alt.Chart(df)
        .mark_line(color=PALETTE["pine"], strokeWidth=2.2)
        .encode(
            x="date:T",
            y="q50:Q",
            tooltip=[alt.Tooltip("dt:N", title="Date"), alt.Tooltip("q50:Q", format=".2f", title="Forecast q50")],
        )
    )
    rec_line = (
        alt.Chart(df)
        .mark_line(color=PALETTE["amber"], strokeWidth=1.8, strokeDash=[4, 3])
        .encode(
            x="date:T",
            y="recovered_sale_amount:Q",
            tooltip=[
                alt.Tooltip("dt:N", title="Date"),
                alt.Tooltip("recovered_sale_amount:Q", format=".2f", title="P1 Recovered Demand"),
            ],
        )
    )
    obs_pts = (
        alt.Chart(df)
        .mark_circle(size=65, stroke="#FFFFFF", strokeWidth=1)
        .encode(
            x="date:T",
            y="sale_amount:Q",
            color=alt.Color(
                "status_label:N",
                scale=alt.Scale(
                    domain=["Fully in-stock day", "Censored day (stockout)"],
                    range=[PALETTE["ink"], PALETTE["clay"]],
                ),
                title="",
            ),
            tooltip=[
                alt.Tooltip("dt:N", title="Date"),
                alt.Tooltip("sale_amount:Q", format=".2f", title="Observed Sale"),
                alt.Tooltip("recovered_sale_amount:Q", format=".2f", title="P1 Recovered"),
                alt.Tooltip("stock_hour6_22_cnt:Q", title="OOS Hours (6-22)"),
            ],
        )
    )
    return (
        (band + rec_line + med_line + obs_pts)
        .properties(height=275, title="Recent Demand vs. P1 Recovered & ACI 80% Forecast Band")
        .interactive()
    )


def chart_hourly_stockout_clock(hourly_oos: list[float], hourly_sale: list[float], title: str) -> alt.Chart:
    """Dual-axis 0-23h clock showing when demand peaks vs when stockouts pile up."""
    df = pd.DataFrame(
        {
            "hour": list(range(24)),
            "oos_pct": [x * 100.0 for x in hourly_oos],
            "mean_sale": hourly_sale,
        }
    )
    bars = (
        alt.Chart(df)
        .mark_bar(color=PALETTE["pine"], opacity=0.75, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("hour:O", title="Hour of day (0–23)"),
            y=alt.Y("mean_sale:Q", title="Mean in-stock sale / hr", axis=alt.Axis(titleColor=PALETTE["pine"])),
            tooltip=[
                alt.Tooltip("hour:O", title="Hour"),
                alt.Tooltip("mean_sale:Q", format=".4f", title="Mean in-stock sale"),
                alt.Tooltip("oos_pct:Q", format=".1f", title="Stockout rate (%)"),
            ],
        )
    )
    line = (
        alt.Chart(df)
        .mark_line(color=PALETTE["clay"], strokeWidth=2.5, point=alt.OverlayMarkDef(color=PALETTE["clay"], size=36))
        .encode(
            x="hour:O",
            y=alt.Y("oos_pct:Q", title="Stockout probability (%)", axis=alt.Axis(titleColor=PALETTE["clay"])),
            tooltip=[
                alt.Tooltip("hour:O", title="Hour"),
                alt.Tooltip("oos_pct:Q", format=".1f", title="Stockout rate (%)"),
            ],
        )
    )
    return (
        alt.layer(bars, line)
        .resolve_scale(y="independent")
        .properties(height=275, title=title)
    )


def chart_stacked_cost_anatomy(ab_df: pd.DataFrame, scenario: str, lens: str) -> alt.Chart:
    """Stacked cost breakdown (shortage vs waste vs holding) across the central ablation."""
    sub = ab_df[(ab_df["scenario"] == scenario) & (ab_df["eval_lens"] == lens)].copy()
    pretty_names = {
        "exp1_raw_baseline": "1. Raw + MA7",
        "exp2_rec_baseline": "2. Rec + MA7",
        "exp3a_rec_lgbm_point_rop": "3a. Rec + LGBM Pt",
        "exp3_rec_quantile_baseline": "3b. Rec + q75 ROP",
        "exp4_rec_quantile_uncertainty": "4. Rec + Joint MC",
        "exp4_raw_quantile_uncertainty": "4*. Raw + Joint MC",
    }
    sub["label"] = sub["experiment"].map(pretty_names).fillna(sub["experiment"])
    melted = sub.melt(
        id_vars=["label", "total_cost", "fill_rate", "waste_rate"],
        value_vars=["shortage_cost", "waste_cost", "holding_cost"],
        var_name="component",
        value_name="cost",
    )
    comp_map = {
        "shortage_cost": "Shortage (Cu)",
        "waste_cost": "Expiration Waste (Co)",
        "holding_cost": "Holding (h)",
    }
    melted["component"] = melted["component"].map(comp_map)
    order = list(pretty_names.values())
    return (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("label:N", sort=order, title="", axis=alt.Axis(labelAngle=-18)),
            y=alt.Y("cost:Q", title="Simulated cost (normalized units)"),
            color=alt.Color(
                "component:N",
                scale=alt.Scale(
                    domain=["Shortage (Cu)", "Expiration Waste (Co)", "Holding (h)"],
                    range=[PALETTE["amber"], PALETTE["clay"], PALETTE["slate"]],
                ),
                title="Cost component",
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Policy"),
                alt.Tooltip("component:N", title="Component"),
                alt.Tooltip("cost:Q", format=".1f", title="Cost"),
                alt.Tooltip("total_cost:Q", format=".1f", title="Total cost"),
                alt.Tooltip("fill_rate:Q", format=".1%", title="Fill rate"),
                alt.Tooltip("waste_rate:Q", format=".1%", title="Waste rate"),
            ],
        )
        .properties(height=300, title=f"Cost Anatomy — {scenario.capitalize()} Supply ({lens.replace('_', ' ')})")
    )


def chart_shelf_life_crossover(p5_cap_df: pd.DataFrame) -> alt.Chart:
    """Line chart showing P5+ batch cap flipping shelf_life=1d from +45.5% loss to -17.7% win."""
    keep = ["exp1_raw_baseline", "exp4_mc_uncapped", "exp4_mc_cap_1x_sl_q50", "exp4_mc_cap_0.75x_sl_q50"]
    sub = p5_cap_df[p5_cap_df["policy"].isin(keep)].copy()
    labels = {
        "exp1_raw_baseline": "Baseline (Raw + MA7)",
        "exp4_mc_uncapped": "Joint MC (Uncapped)",
        "exp4_mc_cap_1x_sl_q50": "Joint MC + 1.0× Cap (P5+)",
        "exp4_mc_cap_0.75x_sl_q50": "Joint MC + 0.75× Cap (P5+)",
    }
    sub["label"] = sub["policy"].map(labels)
    return (
        alt.Chart(sub)
        .mark_line(strokeWidth=2.6, point=alt.OverlayMarkDef(size=65))
        .encode(
            x=alt.X("shelf_life_days:O", title="Assumed shelf life (days)"),
            y=alt.Y("total_cost:Q", title="Total simulated cost (normalized units)"),
            color=alt.Color(
                "label:N",
                scale=alt.Scale(
                    domain=list(labels.values()),
                    range=[PALETTE["slate"], PALETTE["clay"], PALETTE["pine"], PALETTE["sage"]],
                ),
                title="",
            ),
            tooltip=[
                alt.Tooltip("shelf_life_days:O", title="Shelf life (d)"),
                alt.Tooltip("label:N", title="Policy"),
                alt.Tooltip("total_cost:Q", format=".1f", title="Total cost"),
                alt.Tooltip("fill_rate:Q", format=".1%", title="Fill rate"),
                alt.Tooltip("waste_rate:Q", format=".1%", title="Waste rate"),
            ],
        )
        .properties(height=300, title="P5+ Shelf-Life Crossover: How Batch Capping Fixes 1-Day Perishables")
    )


def chart_p6_comparison(df: pd.DataFrame) -> alt.Chart:
    """Side-by-side comparison of Greedy Priority vs Exact HiGHS MILP (Benefit & Funded SKUs)."""
    melted = df.melt(
        id_vars=["constraint_regime", "solver"],
        value_vars=["expected_net_benefit", "n_funded_skus"],
        var_name="metric",
        value_name="value",
    )
    metric_labels = {
        "expected_net_benefit": "Expected Net Benefit",
        "n_funded_skus": "SKUs Funded (out of 400)",
    }
    melted["metric_label"] = melted["metric"].map(metric_labels)
    melted["solver_short"] = np.where(melted["solver"].str.contains("milp"), "HiGHS MILP", "Greedy Rule")
    return (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("solver_short:N", title="", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("value:Q", title="Value"),
            color=alt.Color(
                "solver_short:N",
                scale=alt.Scale(domain=["Greedy Rule", "HiGHS MILP"], range=[PALETTE["slate"], PALETTE["pine"]]),
                title="",
            ),
            column=alt.Column("metric_label:N", title=""),
            tooltip=[
                alt.Tooltip("constraint_regime:N", title="Regime"),
                alt.Tooltip("solver_short:N", title="Solver"),
                alt.Tooltip("value:Q", format=".1f", title="Value"),
            ],
        )
        .properties(height=230, width=260)
        .resolve_scale(y="independent")
    )


def chart_p1_recovery(rec_df: pd.DataFrame) -> alt.Chart:
    """Horizontal bar comparison of P1 daily recovery WAPE & signed bias."""
    df = rec_df.copy()
    labels = {
        "raw_sales": "Raw Sales (no recovery)",
        "intraday_profile": "Intraday Profile (EB)",
        "lgbm_direct": "LightGBM Direct (winner)",
        "lgbm_hybrid": "LightGBM Hybrid (scaled)",
    }
    df["label"] = df["method"].map(labels).fillna(df["method"])
    wape_chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            y=alt.Y("label:N", sort=list(labels.values()), title=""),
            x=alt.X("daily_wape:Q", title="Daily WAPE (lower is better)"),
            color=alt.Color(
                "method:N",
                scale=alt.Scale(
                    domain=list(labels.keys()),
                    range=[PALETTE["clay"], PALETTE["slate"], PALETTE["pine"], PALETTE["sage"]],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Method"),
                alt.Tooltip("daily_wape:Q", format=".4f", title="Daily WAPE"),
                alt.Tooltip("daily_bias:Q", format="+.1%", title="Daily Bias"),
            ],
        )
        .properties(height=190, title="P1 Artificial-Censoring Daily WAPE (n = 4,696)")
    )
    bias_chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusBottomLeft=4)
        .encode(
            y=alt.Y("label:N", sort=list(labels.values()), title="", axis=alt.Axis(labels=False)),
            x=alt.X("daily_bias:Q", title="Signed Bias (0 = unbiased)"),
            color=alt.Color(
                "method:N",
                scale=alt.Scale(
                    domain=list(labels.keys()),
                    range=[PALETTE["clay"], PALETTE["slate"], PALETTE["pine"], PALETTE["sage"]],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Method"),
                alt.Tooltip("daily_bias:Q", format="+.1%", title="Daily Bias"),
            ],
        )
        .properties(height=190, title="Signed Demand Bias")
    )
    return alt.hconcat(wape_chart, bias_chart).resolve_scale(y="shared")


def chart_aci_shock(spike_df: pd.DataFrame) -> alt.Chart:
    """Demand-spike (+80% at Day 30) showing raw failure vs ACI interval recovery."""
    rule = (
        alt.Chart(pd.DataFrame({"day": [30], "label": ["+80% Demand Shock (Day 30)"]}))
        .mark_rule(color=PALETTE["clay"], strokeDash=[5, 4], strokeWidth=2)
        .encode(x="day:Q")
    )
    aci_band = (
        alt.Chart(spike_df)
        .mark_area(color=PALETTE["sage"], opacity=0.25)
        .encode(
            x=alt.X("day:Q", title="Simulation day"),
            y=alt.Y("cal_lo:Q", title="Normalized demand units"),
            y2="cal_hi:Q",
        )
    )
    raw_hi = (
        alt.Chart(spike_df)
        .mark_line(color=PALETTE["slate"], strokeDash=[4, 3], strokeWidth=2)
        .encode(
            x="day:Q",
            y="raw_hi:Q",
            tooltip=[alt.Tooltip("day:Q"), alt.Tooltip("raw_hi:Q", format=".2f", title="Raw q90")],
        )
    )
    cal_hi = (
        alt.Chart(spike_df)
        .mark_line(color=PALETTE["pine"], strokeWidth=2.5)
        .encode(
            x="day:Q",
            y="cal_hi:Q",
            tooltip=[
                alt.Tooltip("day:Q"),
                alt.Tooltip("cal_hi:Q", format=".2f", title="ACI q90"),
                alt.Tooltip("aci_margin:Q", format=".2f", title="ACI Margin"),
            ],
        )
    )
    pts = (
        alt.Chart(spike_df)
        .mark_circle(size=48, stroke="#FFFFFF", strokeWidth=0.8)
        .encode(
            x="day:Q",
            y="y_true:Q",
            color=alt.Color(
                "cal_covered:N",
                scale=alt.Scale(domain=[0, 1], range=[PALETTE["clay"], PALETTE["ink"]]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("day:Q"),
                alt.Tooltip("y_true:Q", format=".2f", title="Actual demand"),
                alt.Tooltip("raw_covered:N", title="Raw covered?"),
                alt.Tooltip("cal_covered:N", title="ACI covered?"),
            ],
        )
    )
    return (
        (aci_band + raw_hi + cal_hi + pts + rule)
        .properties(height=280, title="Injected +80% Demand Spike: Static q90 (dashed) vs. Online ACI Band (green)")
        .interactive()
    )


def chart_delay_shock(delay_df: pd.DataFrame) -> alt.Chart:
    """Supplier lead-time shock (1.2d -> 4.4d at Day 30) with rolling mean & alert threshold."""
    rule = (
        alt.Chart(pd.DataFrame({"day": [30]}))
        .mark_rule(color=PALETTE["clay"], strokeDash=[5, 4], strokeWidth=2)
        .encode(x="day:Q")
    )
    thresh = (
        alt.Chart(pd.DataFrame({"y": [1.95]}))
        .mark_rule(color=PALETTE["amber"], strokeDash=[3, 3], strokeWidth=1.8)
        .encode(y="y:Q")
    )
    bars = (
        alt.Chart(delay_df)
        .mark_bar(color=PALETTE["slate"], opacity=0.35, cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
        .encode(
            x=alt.X("day:Q", title="Simulation day"),
            y=alt.Y("observed_lt_days:Q", title="Lead time (days)"),
            tooltip=[
                alt.Tooltip("day:Q"),
                alt.Tooltip("observed_lt_days:Q", title="Observed LT (d)"),
                alt.Tooltip("rolling_lt_mean:Q", format=".2f", title="5d Rolling Mean (d)"),
            ],
        )
    )
    line = (
        alt.Chart(delay_df)
        .mark_line(color=PALETTE["pine"], strokeWidth=2.5)
        .encode(x="day:Q", y="rolling_lt_mean:Q")
    )
    return (
        (bars + line + rule + thresh)
        .properties(height=260, title="Injected Supplier Delay (1.2d → 4.4d) with 1.95d Alert Threshold")
    )
