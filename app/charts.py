"""Plain-English Altair charts tuned for the ShelfPulse Botanical-Instrument theme."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from ui_theme import PALETTE


def chart_sku_history_and_band(sku_hist: pd.DataFrame, aci_margin: float) -> alt.Chart:
    """Recent 21-day item story: what sold vs what shoppers really wanted + safety range."""
    df = sku_hist.sort_values("dt").copy()
    df["date"] = pd.to_datetime(df["dt"])
    df["cal_q10"] = np.maximum(0.0, df["q10"] - aci_margin)
    df["cal_q90"] = df["q90"] + aci_margin
    df["status_label"] = np.where(df["stock_hour6_22_cnt"] > 0, "Ran out of stock", "Fully stocked")

    band = (
        alt.Chart(df)
        .mark_area(color=PALETTE["mint"], opacity=0.16)
        .encode(
            x=alt.X("date:T", title="Date"),
            y=alt.Y("cal_q10:Q", title="Daily units (scaled)"),
            y2="cal_q90:Q",
            tooltip=[
                alt.Tooltip("dt:N", title="Date"),
                alt.Tooltip("cal_q10:Q", format=".2f", title="Slow-day estimate"),
                alt.Tooltip("q50:Q", format=".2f", title="Typical-day estimate"),
                alt.Tooltip("cal_q90:Q", format=".2f", title="Busy-day estimate"),
            ],
        )
    )
    med_line = (
        alt.Chart(df)
        .mark_line(color=PALETTE["mint"], strokeWidth=2.4)
        .encode(
            x="date:T",
            y="q50:Q",
            tooltip=[alt.Tooltip("dt:N", title="Date"), alt.Tooltip("q50:Q", format=".2f", title="Typical day")],
        )
    )
    rec_line = (
        alt.Chart(df)
        .mark_line(color=PALETTE["saffron"], strokeWidth=1.9, strokeDash=[4, 3])
        .encode(
            x="date:T",
            y="recovered_sale_amount:Q",
            tooltip=[
                alt.Tooltip("dt:N", title="Date"),
                alt.Tooltip("recovered_sale_amount:Q", format=".2f", title="Estimated true demand"),
            ],
        )
    )
    obs_pts = (
        alt.Chart(df)
        .mark_circle(size=74, stroke="#0B1210", strokeWidth=1.2)
        .encode(
            x="date:T",
            y="sale_amount:Q",
            color=alt.Color(
                "status_label:N",
                scale=alt.Scale(
                    domain=["Fully stocked", "Ran out of stock"],
                    range=[PALETTE["ink"], PALETTE["coral"]],
                ),
                title="",
            ),
            tooltip=[
                alt.Tooltip("dt:N", title="Date"),
                alt.Tooltip("sale_amount:Q", format=".2f", title="Units sold"),
                alt.Tooltip("recovered_sale_amount:Q", format=".2f", title="True demand estimate"),
                alt.Tooltip("stock_hour6_22_cnt:Q", title="Hours empty (6AM-10PM)"),
            ],
        )
    )
    return (
        (band + rec_line + med_line + obs_pts)
        .properties(
            height=360,
            title=alt.TitleParams(
                text="Last 21 Days: Sales, True Demand & Safe Range",
                subtitle="Green = safe range & forecast · Gold = true demand · Dots = sales",
                subtitleColor=PALETTE["ink_muted"],
                subtitleFont="DM Sans, sans-serif",
                subtitleFontSize=11.5,
            ),
        )
        .interactive()
    )


def chart_stacked_cost_anatomy(ab_df: pd.DataFrame, scenario: str, lens: str) -> alt.Chart:
    """Plain-English stacked cost breakdown showing lost sales vs spoiled food vs storage."""
    sub = ab_df[(ab_df["scenario"] == scenario) & (ab_df["eval_lens"] == lens)].copy()
    pretty_names = {
        "exp1_raw_baseline": "1. Basic Rule",
        "exp2_rec_baseline": "2. + Missing-Sales Fix",
        "exp3a_rec_lgbm_point_rop": "3a. + Smart Forecast",
        "exp3_rec_quantile_baseline": "3b. + Safety Buffer",
        "exp4_rec_quantile_uncertainty": "4. Full Smart System",
        "exp4_raw_quantile_uncertainty": "4*. Smart (Raw Sales)",
    }
    scen_labels = {"calm": "On-Time Trucks", "variable": "Unpredictable Trucks", "disrupted": "Delayed Trucks"}
    sub["label"] = sub["experiment"].map(pretty_names).fillna(sub["experiment"])
    melted = sub.melt(
        id_vars=["label", "total_cost", "fill_rate", "waste_rate"],
        value_vars=["shortage_cost", "waste_cost", "holding_cost"],
        var_name="component",
        value_name="cost",
    )
    comp_map = {
        "shortage_cost": "Lost Sales (Ran Out)",
        "waste_cost": "Spoiled Food (Expired)",
        "holding_cost": "Fridge Storage",
    }
    melted["component"] = melted["component"].map(comp_map)
    return (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("label:N", sort=list(pretty_names.values()), title="", axis=alt.Axis(labelAngle=-14)),
            y=alt.Y("cost:Q", title="Total simulated cost (lower is better)"),
            color=alt.Color(
                "component:N",
                scale=alt.Scale(
                    domain=["Lost Sales (Ran Out)", "Spoiled Food (Expired)", "Fridge Storage"],
                    range=[PALETTE["saffron"], PALETTE["coral"], PALETTE["slate"]],
                ),
                title="",
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Approach"),
                alt.Tooltip("component:N", title="Cost type"),
                alt.Tooltip("cost:Q", format=".1f", title="Cost"),
                alt.Tooltip("total_cost:Q", format=".1f", title="Total cost"),
                alt.Tooltip("fill_rate:Q", format=".1%", title="Orders filled"),
                alt.Tooltip("waste_rate:Q", format=".1%", title="Spoilage %"),
            ],
        )
        .properties(height=335, title=f"Where the Money Goes — {scen_labels.get(scenario, scenario)}")
    )


def chart_shelf_life_crossover(p5_cap_df: pd.DataFrame) -> alt.Chart:
    """Plain-English proof that adding a Freshness Order Limit fixes 1-day items."""
    keep = ["exp1_raw_baseline", "exp4_mc_uncapped", "exp4_mc_cap_1x_sl_q50", "exp4_mc_cap_0.75x_sl_q50"]
    sub = p5_cap_df[p5_cap_df["policy"].isin(keep)].copy()
    labels = {
        "exp1_raw_baseline": "Basic Rule",
        "exp4_mc_uncapped": "Smart System (No Limit)",
        "exp4_mc_cap_1x_sl_q50": "Smart + Freshness Limit (1.0×)",
        "exp4_mc_cap_0.75x_sl_q50": "Smart + Tight Limit (0.75×)",
    }
    sub["label"] = sub["policy"].map(labels)
    return (
        alt.Chart(sub)
        .mark_line(strokeWidth=2.8, point=alt.OverlayMarkDef(size=78))
        .encode(
            x=alt.X("shelf_life_days:O", title="How many days food stays fresh", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("total_cost:Q", title="Total simulated cost (lower is better)"),
            color=alt.Color(
                "label:N",
                scale=alt.Scale(
                    domain=list(labels.values()),
                    range=[PALETTE["slate"], PALETTE["coral"], PALETTE["mint"], PALETTE["saffron"]],
                ),
                legend=alt.Legend(orient="top", columns=2, title=None),
            ),
            tooltip=[
                alt.Tooltip("shelf_life_days:O", title="Fresh days"),
                alt.Tooltip("label:N", title="Approach"),
                alt.Tooltip("total_cost:Q", format=".1f", title="Total cost"),
                alt.Tooltip("fill_rate:Q", format=".1%", title="Orders filled"),
                alt.Tooltip("waste_rate:Q", format=".1%", title="Spoilage %"),
            ],
        )
        .properties(height=335, title="Why the Freshness Limit Matters on 1–2 Day Produce")
    )


def chart_p1_recovery(rec_df: pd.DataFrame) -> alt.Chart:
    """Plain-English proof of fixing missing sales during empty-shelf hours."""
    df = rec_df.copy()
    labels = {
        "raw_sales": "Do Nothing (raw sales)",
        "intraday_profile": "Time-of-Day Average",
        "lgbm_direct": "Smart Estimator (best)",
        "lgbm_hybrid": "Smart + Same-Day Boost",
    }
    df["label"] = df["method"].map(labels).fillna(df["method"])
    err_chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
        .encode(
            y=alt.Y("label:N", sort=list(labels.values()), title=""),
            x=alt.X("daily_wape:Q", title="Guess error (lower = better)"),
            color=alt.Color(
                "method:N",
                scale=alt.Scale(
                    domain=list(labels.keys()),
                    range=[PALETTE["coral"], PALETTE["slate"], PALETTE["mint"], PALETTE["saffron"]],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Method"),
                alt.Tooltip("daily_wape:Q", format=".1%", title="Guess error"),
                alt.Tooltip("daily_bias:Q", format="+.1%", title="Under / Over guess"),
            ],
        )
        .properties(height=230, title="How Well We Guess Hidden Demand (4,696 test days)")
    )
    zero_rule = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color=PALETTE["ink"], strokeWidth=1.5, opacity=0.65).encode(x="x:Q")
    bias_chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusBottomLeft=5)
        .encode(
            y=alt.Y("label:N", sort=list(labels.values()), title="", axis=alt.Axis(labels=False)),
            x=alt.X("daily_bias:Q", title="Too low (−) vs Too high (+)", axis=alt.Axis(format="+.0%", tickCount=4)),
            color=alt.Color(
                "method:N",
                scale=alt.Scale(
                    domain=list(labels.keys()),
                    range=[PALETTE["coral"], PALETTE["slate"], PALETTE["mint"], PALETTE["saffron"]],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Method"),
                alt.Tooltip("daily_bias:Q", format="+.1%", title="Under / Over guess"),
            ],
        )
        .properties(height=230, title="Under-Guessing Fixed")
    )
    return alt.hconcat(err_chart, bias_chart + zero_rule).resolve_scale(y="shared")


def chart_delay_shock(delay_df: pd.DataFrame) -> alt.Chart:
    """Plain-English supplier delay detection chart."""
    rule = (
        alt.Chart(pd.DataFrame({"day": [30]}))
        .mark_rule(color=PALETTE["coral"], strokeDash=[5, 4], strokeWidth=2)
        .encode(x="day:Q")
    )
    rule_lbl = (
        alt.Chart(pd.DataFrame({"day": [30.8], "y": [6.1], "txt": ["Delay starts (Day 30)"]}))
        .mark_text(align="left", color=PALETTE["coral"], font="DM Sans", fontSize=11.5, fontWeight=700)
        .encode(x="day:Q", y="y:Q", text="txt:N")
    )
    thresh = (
        alt.Chart(pd.DataFrame({"y": [1.95]}))
        .mark_rule(color=PALETTE["saffron"], strokeDash=[3, 3], strokeWidth=1.8)
        .encode(y="y:Q")
    )
    thresh_lbl = (
        alt.Chart(pd.DataFrame({"day": [1.0], "y": [2.25], "txt": ["Alert threshold: 1.95d"]}))
        .mark_text(align="left", color=PALETTE["saffron"], font="DM Sans", fontSize=11.2, fontWeight=700)
        .encode(x="day:Q", y="y:Q", text="txt:N")
    )
    bars = (
        alt.Chart(delay_df)
        .mark_bar(color=PALETTE["slate"], opacity=0.35, cornerRadiusTopLeft=3, cornerRadiusTopRight=3, clip=True)
        .encode(
            x=alt.X("day:Q", title="Day", scale=alt.Scale(domain=[0, 59], nice=False, padding=0)),
            y=alt.Y("observed_lt_days:Q", title="Truck delivery time (days)", scale=alt.Scale(domain=[0, 6.6], nice=False)),
            tooltip=[
                alt.Tooltip("day:Q"),
                alt.Tooltip("observed_lt_days:Q", title="Delivery time (days)"),
                alt.Tooltip("rolling_lt_mean:Q", format=".2f", title="5-day average"),
            ],
        )
    )
    line = (
        alt.Chart(delay_df)
        .mark_line(color=PALETTE["mint"], strokeWidth=2.6)
        .encode(x="day:Q", y="rolling_lt_mean:Q")
    )
    return (
        (bars + line + rule + rule_lbl + thresh + thresh_lbl)
        .properties(height=290, title="Late Trucks Starting Day 30 (1.2d → 4.4d)")
    )
