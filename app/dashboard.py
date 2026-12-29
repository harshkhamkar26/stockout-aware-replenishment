"""Streamlit Dashboard — Project 03: Stockout-Aware, Disruption-Ready Replenishment.

Run from repository root:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from replenishment.override_log import append_override, read_overrides

AUDIT_DIR = ROOT / "data" / "audits"
RECS_PATH = ROOT / "data" / "processed" / "phase5_recommendations.parquet"

st.set_page_config(
    page_title="Project 03 — Stockout-Aware Replenishment",
    layout="wide",
)

st.title("Stockout-Aware, Disruption-Ready Replenishment")
st.warning(
    "**Assumptions & Responsible-Use Notice:** FreshRetailNet-50K does **not** include real prices, "
    "costs, supplier lead times, shelf life, or on-hand stock. All monetary values are **normalized cost units** "
    "(not currency), lead-time scenarios (`calm`, `variable`, `disrupted`) are **what-if simulations** (not predictions), "
    "and displayed stock positions are simulated placeholders. A human planner remains in control of every order."
)


@st.cache_data
def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_data
def _load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data
def _load_recs() -> pd.DataFrame:
    return pd.read_parquet(RECS_PATH) if RECS_PATH.exists() else pd.DataFrame()


tabs = st.tabs(
    [
        "1. Recommendations & Overrides",
        "2. Central Ablation & Holdout",
        "3. Drift & Stress Tests (P4)",
        "4. Failure Cases & Limitations",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: Explainable Recommendations & Planner Override Logging (P7)
# ---------------------------------------------------------------------------
with tabs[0]:
    recs = _load_recs()
    if recs.empty:
        st.error("Run `python scripts/run_phase5_drift_stress.py` first to generate recommendations.")
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            scenario = st.selectbox("What-if lead-time scenario", ["calm", "variable", "disrupted"], index=1)
        with c2:
            drift_only = st.checkbox("Show drift-flagged series only (P4)", value=False)
        with c3:
            shelf_life_display = st.slider("Assumed shelf life (days) — warning check", 1, 7, 3)

        if shelf_life_display <= 2 and scenario in {"variable", "disrupted"}:
            st.error(
                f"**P5 Shelf-Life Warning:** In Phase 4 backtests, multi-day order-up-to buffers "
                f"under `{scenario}` supply **increased** cost by +28% to +52% when shelf life ≤ 2 days "
                "due to expiration pileups."
            )

        view = recs[recs["scenario"] == scenario].copy()
        if drift_only:
            view = view[view["drift_flagged"] == True]  # noqa: E712

        st.metric("Matching store-product series", f"{len(view):,}")
        show_cols = [
            "store_id", "product_id", "first_category_id", "recommended_order_qty",
            "target_order_up_to", "usable_on_hand", "on_order_pipeline",
            "demand_q10", "demand_q50", "demand_q90", "drift_flagged",
        ]
        st.dataframe(view[show_cols].sort_values("recommended_order_qty", ascending=False), width="stretch", height=260)

        if not view.empty:
            st.subheader("Inspect Recommendation & Log Planner Override")
            options = [f"Store {int(r.store_id)} | SKU {int(r.product_id)}" for r in view.itertuples()]
            choice_idx = st.selectbox("Select Store-SKU", range(len(options)), format_func=lambda i: options[i])
            row = view.iloc[choice_idx]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Recommended Order", f"{row['recommended_order_qty']:.2f}")
            m2.metric("Order-Up-To Target (S)", f"{row['target_order_up_to']:.2f}")
            m3.metric("80% Demand Range (ACI)", f"{row['demand_q10']:.2f} – {row['demand_q90']:.2f}")
            m4.metric("Drift Flag", "FLAGGED" if row["drift_flagged"] else "OK")

            st.info(f"**Why this order:** {row['reason']}")
            st.caption(row["assumptions_label"])

            with st.form("override_form"):
                fc1, fc2, fc3 = st.columns(3)
                override_qty = fc1.number_input(
                    "Override order quantity",
                    min_value=0.0,
                    value=float(row["recommended_order_qty"]),
                    step=0.1,
                )
                reason_code = fc2.selectbox(
                    "Override reason code",
                    ["shelf_space_cap", "local_event", "supplier_cap", "quality_risk", "weather_concern", "other"],
                )
                planner_id = fc3.text_input("Planner ID", value="planner_demo")
                note = st.text_input("Optional note")
                submitted = st.form_submit_button("Log Planner Override")
                if submitted:
                    evt = append_override(
                        store_id=int(row["store_id"]),
                        product_id=int(row["product_id"]),
                        scenario=scenario,
                        recommended_qty=float(row["recommended_order_qty"]),
                        override_qty=float(override_qty),
                        reason_code=reason_code,
                        note=note,
                        planner_id=planner_id,
                    )
                    st.success(f"Logged override (delta {evt['delta_qty']:+.2f}) to planner_overrides.jsonl.")

        st.subheader("Recent Logged Overrides")
        ov = read_overrides(limit=20)
        if ov:
            st.dataframe(pd.DataFrame(ov), width="stretch")
        else:
            st.caption("No overrides logged yet.")


# ---------------------------------------------------------------------------
# TAB 2: Central 4-Step Ablation & Untouched Holdout (P1-P3, P5)
# ---------------------------------------------------------------------------
with tabs[1]:
    ab = _load_csv(AUDIT_DIR / "phase4_central_ablation.csv")
    hold = _load_csv(AUDIT_DIR / "phase4_eval_holdout.csv")
    sens = _load_csv(AUDIT_DIR / "phase4_sensitivity.csv")

    if not ab.empty:
        lens = st.radio(
            "Evaluation lens",
            ["all_series_observed_sales", "clean_7d_uncensored_only"],
            horizontal=True,
        )
        scen_pick = st.selectbox("Scenario", ["calm", "variable", "disrupted"], index=1, key="ab_scen")
        sub_ab = ab[(ab["eval_lens"] == lens) & (ab["scenario"] == scen_pick)]
        st.subheader(f"Central Ablation — {scen_pick} ({lens})")
        st.bar_chart(sub_ab.set_index("experiment")["total_cost"])
        st.dataframe(sub_ab, width="stretch")

    if not hold.empty:
        st.subheader("Final Untouched Holdout (`eval.parquet`, 2024-06-26 to 2024-07-02, +19.5% Shift)")
        st.dataframe(hold, width="stretch")

    if not sens.empty:
        st.subheader("Sensitivity Sweeps (Variable Supply)")
        sc1, sc2 = st.columns(2)
        with sc1:
            st.caption("Cost vs Cu/Co Ratio (shelf_life = 3d)")
            s_cu = sens[sens["sweep"] == "cu_co_ratio"].pivot(index="param_value", columns="policy", values="total_cost")
            st.line_chart(s_cu)
        with sc2:
            st.caption("Cost vs Shelf Life (days) — crossover at ~2.5-3d!")
            s_sl = sens[sens["sweep"] == "shelf_life_days"].pivot(index="param_value", columns="policy", values="total_cost")
            st.line_chart(s_sl)


# ---------------------------------------------------------------------------
# TAB 3: Drift Monitoring & Adaptive Conformal Inference (P4)
# ---------------------------------------------------------------------------
with tabs[2]:
    p5 = _load_json(AUDIT_DIR / "phase5_summary.json")
    spike = _load_csv(AUDIT_DIR / "phase5_spike_stress_trace.csv")
    delay = _load_csv(AUDIT_DIR / "phase5_delay_stress_trace.csv")

    if p5:
        st.subheader("Real Validation Stream: Uncalibrated vs ACI (Target 80%)")
        r = p5["real_validation_aci"]
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Raw 80% Coverage (post-3d)", f"{r['raw_coverage_post_3d_warmup']:.1%}")
        a2.metric("ACI 80% Coverage (post-3d)", f"{r['aci_coverage_post_3d_warmup']:.1%}")
        a3.metric("Raw Mean Width", f"{r['raw_mean_width']:.3f}")
        a4.metric("ACI Mean Width", f"{r['aci_mean_width']:.3f}")

        st.subheader("Injected Stress Test Summary")
        st.dataframe(pd.DataFrame([p5["demand_spike_stress_test"], p5["supplier_delay_stress_test"]]), width="stretch")

    if not spike.empty:
        st.subheader("Demand Spike (+80% at Day 30) — Actual vs ACI Interval")
        st.line_chart(spike.set_index("day")[["y_true", "raw_hi", "cal_hi"]])
    if not delay.empty:
        st.subheader("Supplier Delay (L=1.2d -> 4.5d at Day 30) — Rolling Lead Time")
        st.line_chart(delay.set_index("day")[["observed_lt_days", "rolling_lt_mean"]])


# ---------------------------------------------------------------------------
# TAB 4: Failure Cases & Documented Limitations
# ---------------------------------------------------------------------------
with tabs[3]:
    st.markdown(
        """
### Documented Failure Cases (from Repository Evidence)
1. **Ultra-short shelf life (`1–2d`) under variable supply (P5):** Joint `(D, L)` MC order-up-to *loses* to simple baseline (`+51.7%` cost at 1d, `+28.0%` at 2d) because consecutive short lead times cause multi-day orders to expire before sale.
2. **Low-volume intraday scaling noise (P1):** On low-volume SKUs, `lgbm_hybrid` same-day scaling slightly underperforms `lgbm_direct` (`0.3444` vs `0.3277` daily WAPE) because sparse morning sales distort scaling ratios.
3. **Hidden-hour cell WAPE > 1.0 (P1):** Sparse hourly sales mean predicting `0` beats smooth imputers per hour cell; accuracy gains appear only when aggregated to the daily replenishment horizon (`0.5016 → 0.2639`).
4. **Recovered-demand upward bias vs censored sales (P1/P2):** `lgbm_q50_recovered` won on the +19.5% summer holdout (`0.3651` vs `0.3772` WAPE), yet had `+6.3%` bias and `71.4–72.5%` uncalibrated 80% coverage on validation — increasing waste cost when evaluated against censored sales.
5. **Sentinel `discount == 0.0` SKUs (Phase 1):** 99.2% of `discount == 0` rows came from two SKUs (`267`, `589`) with 15.2× higher volume; excluding them was essential to prevent cost distortion.
6. **Simulated economics:** No real currency savings can be claimed without true unit costs, margins, waste disposal fees, and supplier lead-time logs.
        """
    )
