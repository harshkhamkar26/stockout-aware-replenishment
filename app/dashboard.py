"""The 6 AM Produce Desk — Dynamic Botanical-Instrument Frontend for Project 03.

Run from repository root:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
for p in (str(ROOT / "src"), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from charts import (
    chart_delay_shock,
    chart_p1_recovery,
    chart_shelf_life_crossover,
    chart_sku_history_and_band,
    chart_stacked_cost_anatomy,
)
from replenishment.allocation import (
    AllocationConfig,
    solve_greedy_priority_allocation,
    solve_milp_allocation,
)
from replenishment.explain import build_recommendation_explanation
from replenishment.override_log import append_override, read_overrides
from replenishment.policies import compute_joint_order_up_to
from ui_theme import PALETTE, inject_css, register_altair_theme, render_kpi_strip
from widgets import (
    render_allocation_mosaic,
    render_chrono_dial,
    render_mc_instrument,
    render_shock_replay,
)

AUDIT_DIR = ROOT / "data" / "audits"
PROCESSED_DIR = ROOT / "data" / "processed"
CONFIG_PATH = ROOT / "configs" / "assumptions.yaml"

st.set_page_config(
    page_title="The 6 AM Produce Desk · Project 03",
    layout="wide",
    initial_sidebar_state="expanded",
)

register_altair_theme()
inject_css()


@st.cache_data
def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_data
def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_data
def _load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data
def _load_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def _classify_triage_lane(row: pd.Series) -> str:
    if bool(row["drift_flagged"]):
        return "Needs Review (Drift)"
    if float(row["inventory_position"]) < float(row["demand_q50"]):
        return "Stockout Risk"
    if float(row["recommended_order_qty"]) > 0.05:
        return "Order Ready"
    return "Covered / Hold"


cfg = _load_yaml(CONFIG_PATH)
recs_all = _load_parquet(PROCESSED_DIR / "phase5_recommendations.parquet")
val_q = _load_parquet(PROCESSED_DIR / "phase4_val_quantile_preds.parquet")
p1_audit = _load_json(AUDIT_DIR / "phase1_audit_summary.json")

# ---------------------------------------------------------------------------
# Sidebar — Tactile Instrument Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f'<div class="sec-kicker">Precision Controls</div>'
        f'<div style="font-size:1.25rem;font-weight:700;color:{PALETTE["ink"]};margin-bottom:0.8rem;">'
        f"Morning Desk</div>",
        unsafe_allow_html=True,
    )
    scenario = st.selectbox(
        "What-if lead-time scenario",
        ["calm", "variable", "disrupted"],
        index=1,
        help="What-if supply distributions (NOT predictions): calm=1d, variable=1–3d, disrupted=1–7d.",
    )
    shelf_life = st.slider("Assumed shelf life (days)", 1, 7, int(cfg.get("shelf_life_days", {}).get("default", 3)))
    cu_co_ratio = st.slider("Shortage / waste ratio (Cu / Co)", 1.0, 9.0, 3.0, step=0.5)
    apply_p5_cap = st.toggle(
        "P5+ perishable batch cap",
        value=True,
        help="Caps each single batch at multiplier × shelf_life × median demand to stop expiration pileups.",
    )
    cap_mult = st.select_slider(
        "Batch cap multiplier",
        options=[0.75, 1.0, 1.25],
        value=1.0,
        disabled=not apply_p5_cap,
    )

    st.divider()
    target_q_global = cu_co_ratio / (cu_co_ratio + 1.0)
    st.markdown(
        f"""
        <div style="font-size:0.78rem;color:{PALETTE["ink_muted"]};line-height:1.58;">
          <div style="margin-bottom:0.5rem;"><span class="pill pill-sand">Simulated Assumptions</span></div>
          Target quantile: <code style="color:{PALETTE["mint"]};">{target_q_global:.2f}</code><br/>
          Batch cap: <code style="color:{PALETTE["mint"]};">{"ON · " + str(cap_mult) + "×" if apply_p5_cap else "OFF"}</code><br/><br/>
          FreshRetailNet-50K omits prices, costs, lead times, shelf life &amp; stock on hand.
          All quantities are <strong>normalized units</strong> — never currency.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Hero Masthead
# ---------------------------------------------------------------------------
scen_cfg = cfg.get("lead_time_scenarios", {}).get(scenario, {"values_days": [1], "probabilities": [1.0]})
lt_vals = np.array(scen_cfg["values_days"], dtype=np.int64)
lt_probs = np.array(scen_cfg["probabilities"], dtype=np.float64)
lt_mean = float(np.sum(lt_vals * lt_probs))

st.markdown(
    f"""
    <div class="hero-shell">
      <div class="hero-top">
        <div>
          <div class="hero-kicker"><span class="live-dot"></span>FreshRetailNet-50K · Live Ops Instrument</div>
          <h1 class="hero-title">The 6 AM <em>Produce</em> Desk</h1>
          <p class="hero-sub">
            Exception-first perishable replenishment studio — uniting P1 latent demand recovery,
            online ACI conformal calibration, live joint (D, L) Monte Carlo simulation,
            P5+ batch capping, and exact HiGHS MILP allocation.
          </p>
        </div>
        <div class="pill-row">
          <span class="pill pill-mint">{scenario.upper()} · mean {lt_mean:.2f}d</span>
          <span class="pill pill-sand">Shelf life {shelf_life}d</span>
          <span class="pill pill-sand">Normalized units</span>
          <span class="pill pill-slate">Human-in-the-loop</span>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Contextual live P5+ safety signal
if shelf_life <= 2 and scenario in {"variable", "disrupted"}:
    if apply_p5_cap:
        st.markdown(
            f'<div class="signal-bar amber">'
            f'<strong>P5+ Shield Active:</strong> Ultra-short shelf life ({shelf_life}d) under '
            f'<code>{scenario}</code> supply lost +28% to +52% uncapped in Phase 4. '
            f'Per-batch cap (<code>{cap_mult}× × {shelf_life}d × q50</code>) is ON — in Phase 6 it flipped 1-day '
            f'stock from <strong>+45.5% loss to -17.7% savings</strong>.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="signal-bar coral">'
            f'<strong>P5 Critical Waste Alert (Cap OFF):</strong> With shelf life {shelf_life}d under '
            f'<code>{scenario}</code> supply, uncapped multi-day order-up-to buffers lost '
            f'<strong>+28.0% (2d) to +51.7% (1d)</strong> from expiration pileups. '
            f'Enable <strong>P5+ perishable batch cap</strong> in the sidebar.</div>',
            unsafe_allow_html=True,
        )

tabs = st.tabs(
    [
        "Today's Desk",
        "Budget & Space Lab (P6)",
        "Decision Evidence (P1–P5)",
        "Drift & Shock Replay (P4)",
        "Honesty & Failure Log",
    ]
)

# ===========================================================================
# TAB 1: Today's Desk (Exception-First Triage + Chrono-Dial + Live MC Studio)
# ===========================================================================
with tabs[0]:
    if recs_all.empty:
        st.error("Run `python scripts/run_phase5_drift_stress.py` to generate the recommendation snapshot.")
    else:
        view = recs_all[recs_all["scenario"] == scenario].copy().reset_index(drop=True)
        view["triage_lane"] = view.apply(_classify_triage_lane, axis=1)
        lane_counts = view["triage_lane"].value_counts().to_dict()

        render_kpi_strip(
            [
                ("Needs Review · Drift", f"{lane_counts.get('Needs Review (Drift)', 0):,}", "P4 bias / coverage flags", "saffron"),
                ("Stockout Risk", f"{lane_counts.get('Stockout Risk', 0):,}", "Inv. position < median q50", "coral"),
                ("Order Ready", f"{lane_counts.get('Order Ready', 0):,}", "Actionable replenishment", "mint"),
                ("Covered · Hold", f"{lane_counts.get('Covered / Hold', 0):,}", "No order required today", "slate"),
            ]
        )

        # Queue controls
        f1, f2, f3 = st.columns([2.4, 1.0, 1.2])
        with f1:
            lane_pick = st.radio(
                "Triage lane",
                ["All", "Needs Review (Drift)", "Stockout Risk", "Order Ready", "Covered / Hold"],
                horizontal=True,
                label_visibility="collapsed",
            )
        with f2:
            cats = ["All"] + sorted(str(int(x)) for x in view["first_category_id"].unique())
            cat_pick = st.selectbox("Category", cats, label_visibility="collapsed")
        with f3:
            search_txt = st.text_input("Search", placeholder="Filter Store or SKU ID…", label_visibility="collapsed")

        filtered = view.copy()
        if lane_pick != "All":
            filtered = filtered[filtered["triage_lane"] == lane_pick]
        if cat_pick != "All":
            filtered = filtered[filtered["first_category_id"] == int(cat_pick)]
        if search_txt.strip():
            q = search_txt.strip()
            filtered = filtered[
                filtered["store_id"].astype(str).str.contains(q)
                | filtered["product_id"].astype(str).str.contains(q)
            ]

        lane_rank = {"Needs Review (Drift)": 0, "Stockout Risk": 1, "Order Ready": 2, "Covered / Hold": 3}
        filtered = (
            filtered.assign(_rk=filtered["triage_lane"].map(lane_rank))
            .sort_values(["_rk", "recommended_order_qty"], ascending=[True, False])
            .drop(columns=["_rk"])
        )

        # Main split: Priority queue on left, interactive 24h Chrono-Dial on right!
        q_col, dial_col = st.columns([1.65, 1.0])
        with q_col:
            display_cols = [
                "triage_lane", "store_id", "product_id", "recommended_order_qty",
                "target_order_up_to", "inventory_position", "demand_q10", "demand_q50", "demand_q90",
            ]
            st.dataframe(
                filtered[display_cols],
                width="stretch",
                height=318,
                hide_index=True,
                column_config={
                    "triage_lane": st.column_config.TextColumn("Status"),
                    "recommended_order_qty": st.column_config.NumberColumn("Rec. Order", format="%.2f"),
                    "target_order_up_to": st.column_config.NumberColumn("Target S", format="%.2f"),
                    "inventory_position": st.column_config.NumberColumn("Inv. Pos.", format="%.2f"),
                    "demand_q10": st.column_config.NumberColumn("q10", format="%.2f"),
                    "demand_q50": st.column_config.NumberColumn("q50", format="%.2f"),
                    "demand_q90": st.column_config.NumberColumn("q90", format="%.2f"),
                },
            )
        with dial_col:
            stock_stats = p1_audit.get("frn50k", {}).get("train_summary", {}).get("stockouts", {})
            if stock_stats:
                render_chrono_dial(
                    stock_stats["hourly_oos_rate_by_hour"],
                    stock_stats["hourly_mean_sale_instock_by_hour"],
                    height=330,
                )

        if not filtered.empty:
            st.markdown('<div class="sec-kicker" style="margin-top:0.8rem;">Live SKU Instrument</div>', unsafe_allow_html=True)
            opts = [
                f"[{r.triage_lane}] Store {int(r.store_id)} · SKU {int(r.product_id)} (cat {int(r.first_category_id)})"
                for r in filtered.itertuples()
            ]
            pick_i = st.selectbox("Select Store–SKU to inspect", range(len(opts)), format_func=lambda i: opts[i])
            row = filtered.iloc[pick_i]
            sid, pid = int(row["store_id"]), int(row["product_id"])

            sb1, sb2, sb3 = st.columns([1.0, 1.0, 1.3])
            with sb1:
                live_on_hand = st.number_input(
                    "Usable on-hand (simulated)",
                    min_value=0.0,
                    value=float(row["usable_on_hand"]),
                    step=0.1,
                    key=f"oh_{sid}_{pid}_{scenario}",
                )
            with sb2:
                live_on_order = st.number_input(
                    "Open pipeline orders (simulated)",
                    min_value=0.0,
                    value=float(row["on_order_pipeline"]),
                    step=0.1,
                    key=f"oo_{sid}_{pid}_{scenario}",
                )
            with sb3:
                st.markdown(
                    f'<div style="padding-top:1.55rem;font-family:\'JetBrains Mono\',monospace;font-size:0.8rem;color:{PALETTE["ink_muted"]};">'
                    f'ACI margin <span style="color:{PALETTE["mint"]};">+{float(row["aci_margin"]):.3f}</span> · '
                    f'q target <span style="color:{PALETTE["mint"]};">{target_q_global:.2f}</span> · '
                    f'inv pos <span style="color:{PALETTE["saffron"]};">{live_on_hand + live_on_order:.2f}</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

            q_probs = np.array([0.10, 0.25, 0.50, 0.75, 0.90], dtype=np.float64)
            q10, q50, q90 = float(row["demand_q10"]), float(row["demand_q50"]), float(row["demand_q90"])
            q25, q75 = 0.5 * (q10 + q50), 0.5 * (q50 + q90)
            sku_hist = pd.DataFrame()
            if not val_q.empty:
                sku_hist = val_q[(val_q["store_id"] == sid) & (val_q["product_id"] == pid)].sort_values("dt")
                if not sku_hist.empty:
                    q25 = float(sku_hist.iloc[-1]["q25"])
                    q75 = float(sku_hist.iloc[-1]["q75"])
            q_vals = np.sort(np.array([q10, q25, q50, q75, q90], dtype=np.float64))

            live_target_s = compute_joint_order_up_to(
                q_probs=q_probs,
                q_vals=q_vals,
                lead_time_values=lt_vals,
                lead_time_probs=lt_probs,
                review_period_days=1,
                target_quantile=target_q_global,
                n_sims=400,
                seed=100 + sid + pid,
            )
            raw_order_qty = max(0.0, live_target_s - (live_on_hand + live_on_order))
            batch_cap = float(cap_mult) * float(shelf_life) * q50
            final_order_qty = min(raw_order_qty, batch_cap) if apply_p5_cap else raw_order_qty

            exp = build_recommendation_explanation(
                store_id=sid,
                product_id=pid,
                scenario=scenario,
                lead_time_mean_days=lt_mean,
                shelf_life_days=shelf_life,
                cu=cu_co_ratio,
                co=1.0,
                q10=q10,
                q50=q50,
                q90=q90,
                target_order_up_to=live_target_s,
                usable_on_hand=live_on_hand,
                on_order_pipeline=live_on_order,
                recommended_order_qty=final_order_qty,
                drift_flagged=bool(row["drift_flagged"]),
                drift_reasons=list(row["drift_reasons"]) if row["drift_reasons"] is not None else [],
            )

            # Bespoke interactive MC simulator + 21-day Altair ribbon side-by-side!
            mc_col, hist_col = st.columns([1.08, 1.12])
            with mc_col:
                render_mc_instrument(
                    q_vals=q_vals.tolist(),
                    lt_vals=lt_vals.tolist(),
                    lt_probs=lt_probs.tolist(),
                    target_q=target_q_global,
                    inv_position=live_on_hand + live_on_order,
                    shelf_life=shelf_life,
                    apply_cap=apply_p5_cap,
                    cap_mult=cap_mult,
                    height=315,
                )
            with hist_col:
                if not sku_hist.empty:
                    st.altair_chart(
                        chart_sku_history_and_band(sku_hist, float(row["aci_margin"])),
                        width="stretch",
                    )

            sig_cls = "signal-bar coral" if (shelf_life <= 2 and not apply_p5_cap and scenario != "calm") else "signal-bar"
            st.markdown(
                f'<div class="{sig_cls}"><strong>Deterministic Rationale:</strong> {exp["reason"]}'
                f'<div style="font-size:0.77rem;color:{PALETTE["ink_muted"]};margin-top:0.35rem;">'
                f'{exp["assumptions_label"]}</div></div>',
                unsafe_allow_html=True,
            )

            with st.form(f"ov_form_{sid}_{pid}_{scenario}"):
                oc1, oc2, oc3, oc4 = st.columns([1.0, 1.25, 1.0, 1.75])
                ov_qty = oc1.number_input("Final order qty", min_value=0.0, value=float(final_order_qty), step=0.1)
                ov_reason = oc2.selectbox(
                    "Reason code",
                    ["shelf_space_cap", "local_event", "supplier_cap", "quality_risk", "weather_concern", "confirm_model", "other"],
                )
                ov_planner = oc3.text_input("Planner ID", value="planner_demo")
                ov_note = oc4.text_input("Note (optional)", placeholder="e.g., cooler at 90% capacity")
                submitted = st.form_submit_button(
                    f"Log Planner Decision (Δ {ov_qty - final_order_qty:+.2f})",
                    type="primary",
                )
                if submitted:
                    evt = append_override(
                        store_id=sid,
                        product_id=pid,
                        scenario=scenario,
                        recommended_qty=final_order_qty,
                        override_qty=ov_qty,
                        reason_code=ov_reason,
                        note=ov_note,
                        planner_id=ov_planner,
                    )
                    st.success(f"Logged to planner_overrides.jsonl · Δ {evt['delta_qty']:+.2f} ({ov_reason})")

        with st.expander("Recent Logged Override Events", expanded=False):
            ov_events = read_overrides(limit=25)
            if ov_events:
                st.dataframe(pd.DataFrame(ov_events), width="stretch", hide_index=True)
            else:
                st.caption("No overrides logged yet — submit one above to populate the JSONL audit trail.")


# ===========================================================================
# TAB 2: Budget & Space Lab (Interactive 400-SKU Mosaic + Live HiGHS MILP)
# ===========================================================================
with tabs[1]:
    st.markdown('<div class="sec-kicker">Exact Mixed-Integer Optimization · SciPy HiGHS</div>', unsafe_allow_html=True)
    st.subheader("Budget & Cold-Storage Allocation Lab (P6)")

    p6_csv = _load_csv(AUDIT_DIR / "phase6_p6_allocation.csv")
    if recs_all.empty or val_q.empty:
        st.error("Run Phase 4 and Phase 5 scripts first to populate recommendation inputs.")
    else:
        sl1, sl2, sl3 = st.columns([1.2, 1.2, 0.75])
        budget_pct = sl1.slider("Procurement budget (% of unconstrained)", 25, 100, 45, step=5)
        space_pct = sl2.slider("Cold-storage space (% of unconstrained)", 25, 100, 50, step=5)
        use_moq = sl3.toggle("Enforce MOQ (0.40)", value=True)

        latest_dt = str(recs_all["date"].iloc[0])
        inner_q = val_q[val_q["dt"] == latest_dt][["store_id", "product_id", "q25", "q75"]].drop_duplicates()
        sub = recs_all[recs_all["scenario"] == scenario].merge(inner_q, on=["store_id", "product_id"], how="left")

        rng = np.random.default_rng(2026)
        items = pd.DataFrame(
            {
                "store_id": sub["store_id"].to_numpy(),
                "product_id": sub["product_id"].to_numpy(),
                "desired_qty": sub["recommended_order_qty"].to_numpy(dtype=np.float64),
                "unit_cost": np.round(rng.uniform(0.8, 3.5, size=len(sub)), 3),
                "unit_space": np.round(rng.uniform(0.5, 2.0, size=len(sub)), 3),
                "moq": np.where(sub["recommended_order_qty"].to_numpy() >= 0.4, 0.4, 0.0) if use_moq else 0.0,
                "inv_position": sub["inventory_position"].to_numpy(dtype=np.float64),
                "q10": sub["demand_q10"].to_numpy(dtype=np.float64),
                "q25": sub["q25"].to_numpy(dtype=np.float64),
                "q50": sub["demand_q50"].to_numpy(dtype=np.float64),
                "q75": sub["q75"].to_numpy(dtype=np.float64),
                "q90": sub["demand_q90"].to_numpy(dtype=np.float64),
            }
        )
        unc_b = float((items["desired_qty"] * items["unit_cost"]).sum())
        unc_s = float((items["desired_qty"] * items["unit_space"]).sum())
        alloc_cfg = AllocationConfig(
            total_budget=unc_b * (budget_pct / 100.0),
            total_space=unc_s * (space_pct / 100.0),
            cu_default=cu_co_ratio,
            co_default=1.0,
            n_segments=5,
        )

        milp_out, milp_meta = solve_milp_allocation(items, alloc_cfg)
        greedy_out, greedy_meta = solve_greedy_priority_allocation(
            items, alloc_cfg, milp_meta["_step_values"], milp_meta["_step_sizes"]
        )

        m_ben = float(milp_meta["expected_net_benefit"])
        g_ben = float(greedy_meta["expected_net_benefit"])
        lift_pct = ((m_ben / g_ben) - 1.0) * 100.0 if g_ben > 0 else 0.0
        rescued = int(milp_meta["n_funded_skus"]) - int(greedy_meta["n_funded_skus"])

        render_kpi_strip(
            [
                ("MILP Benefit Lift", f"{lift_pct:+.1f}%", f"{m_ben:,.1f} vs {g_ben:,.1f} greedy", "mint"),
                ("SKUs Funded · MILP", f"{milp_meta['n_funded_skus']} / 400", f"{rescued:+d} SKUs rescued (gold tiles)", "saffron"),
                ("Budget Used", f"{milp_meta['budget_used']:,.1f}", f"Cap {milp_meta['budget_limit']:,.1f} ({budget_pct}%)", "slate"),
                ("Space Used", f"{milp_meta['space_used']:,.1f}", f"Cap {milp_meta['space_limit']:,.1f} ({space_pct}%)", "slate"),
            ]
        )

        comp_skus = milp_out[["store_id", "product_id", "desired_qty", "unit_cost", "unit_space", "alloc_qty"]].rename(
            columns={"alloc_qty": "milp_qty"}
        )
        comp_skus["greedy_qty"] = greedy_out["alloc_qty"].to_numpy()
        render_allocation_mosaic(comp_skus, height=345)

        rescued_df = comp_skus[(comp_skus["milp_qty"] > 0.01) & (comp_skus["greedy_qty"] <= 0.01)]
        with st.expander(f"Inspect {len(rescued_df)} SKUs Starved by Greedy & Rescued by MILP", expanded=False):
            st.dataframe(rescued_df.sort_values("milp_qty", ascending=False).head(40), width="stretch", hide_index=True)
        if not p6_csv.empty:
            with st.expander("Saved Phase 6 Benchmark Table (4 Tightness Regimes)", expanded=False):
                st.dataframe(p6_csv, width="stretch", hide_index=True)


# ===========================================================================
# TAB 3: Decision Evidence (P1-P5 Ablation & P5+ Crossover)
# ===========================================================================
with tabs[2]:
    ab = _load_csv(AUDIT_DIR / "phase4_central_ablation.csv")
    hold = _load_csv(AUDIT_DIR / "phase4_eval_holdout.csv")
    p3_rec = _load_csv(AUDIT_DIR / "phase3_recovery_overall.csv")
    p5_cap = _load_csv(AUDIT_DIR / "phase6_p5_cap_sweep.csv")

    if not ab.empty:
        ev1, ev2 = st.columns(2)
        with ev1:
            ab_scen = st.radio("Scenario", ["calm", "variable", "disrupted"], index=2, horizontal=True, key="ev_sc")
        with ev2:
            ab_lens = st.radio(
                "Evaluation lens",
                ["all_series_observed_sales", "clean_7d_uncensored_only"],
                horizontal=True,
                key="ev_ln",
            )
        st.altair_chart(chart_stacked_cost_anatomy(ab, ab_scen, ab_lens), width="stretch")

    c_left, c_right = st.columns(2)
    with c_left:
        if not p5_cap.empty:
            st.altair_chart(chart_shelf_life_crossover(p5_cap), width="stretch")
    with c_right:
        if not hold.empty:
            st.markdown("#### Untouched Summer Holdout (`eval.parquet`, +19.5% Shift)")
            st.dataframe(
                hold,
                width="stretch",
                hide_index=True,
                column_config={
                    "fill_rate": st.column_config.NumberColumn("Fill Rate", format="%.3f"),
                    "stockout_day_rate": st.column_config.NumberColumn("OOS Days", format="%.3f"),
                    "waste_rate": st.column_config.NumberColumn("Waste Rate", format="%.3f"),
                    "total_cost": st.column_config.NumberColumn("Total Cost", format="%.2f"),
                },
            )
            st.caption("Holdout cost reduction vs. baseline: **-10.1%** calm · **-24.8%** variable · **-36.4%** disrupted.")

    if not p3_rec.empty:
        st.markdown("---")
        st.altair_chart(chart_p1_recovery(p3_rec), width="stretch")


# ===========================================================================
# TAB 4: Drift & Shock Replay (P4 Online ACI)
# ===========================================================================
with tabs[3]:
    p5 = _load_json(AUDIT_DIR / "phase5_summary.json")
    spike = _load_csv(AUDIT_DIR / "phase5_spike_stress_trace.csv")
    delay = _load_csv(AUDIT_DIR / "phase5_delay_stress_trace.csv")

    if p5:
        r = p5["real_validation_aci"]
        sp = p5["demand_spike_stress_test"]
        dl = p5["supplier_delay_stress_test"]
        render_kpi_strip(
            [
                ("Real Val 80% Cov · Raw", f"{r['raw_coverage_all_21d']:.1%}", "Under-covered baseline", "saffron"),
                ("Real Val 80% Cov · ACI", f"{r['aci_coverage_all_21d']:.1%}", f"+{r['mean_aci_margin_post_3d']:.3f} mean margin", "mint"),
                ("Demand-Spike Delay", f"{sp['detection_delay_days']} days", f"Calm false alarms: {sp['false_alarm_rate_calm']:.1%}", "mint"),
                ("Supplier-Delay Alert", f"{dl['detection_delay_days']} days", f"Calm false alarms: {dl['false_alarm_rate_calm']:.1%}", "mint"),
            ]
        )

    if not spike.empty:
        render_shock_replay(spike, height=318)
    if not delay.empty:
        st.altair_chart(chart_delay_shock(delay), width="stretch")


# ===========================================================================
# TAB 5: Honesty & Failure Log
# ===========================================================================
with tabs[4]:
    st.markdown('<div class="sec-kicker">Radical Transparency</div>', unsafe_allow_html=True)
    st.subheader("Documented Failure Cases & Limits")
    failures = [
        ("HIGH · P5 Shelf-Life Crossover", "Uncapped joint MC lost +51.7% (1d) and +28.0% (2d) under variable supply", "Consecutive short lead times caused multi-day orders to expire before sale. Fixed in Phase 6 via per-batch cap (`cap_1x_sl_q50` flipped 1d to **-17.7%** vs baseline).", "coral"),
        ("MED · P1 Low-Volume Scaling Noise", "Same-day hybrid scaling hurt sparse low-volume SKUs (0.3444 vs 0.3277 WAPE)", "Sparse morning sales create noisy scaling ratios. Route low-volume SKUs to `lgbm_direct`, high-volume SKUs to `lgbm_hybrid` (0.2228).", "saffron"),
        ("MED · P1 Sparse Hourly Cell WAPE", "Hidden-hour cell WAPE exceeded 1.0 (1.22–1.25 vs 1.00 zero baseline)", "Expected-value estimators spread fractional demand across zero hours. Aggregated daily WAPE drops 47% (`0.5016 → 0.2639`).", "saffron"),
        ("MED · P1/P2 Recovered Bias vs Censored Sales", "Recovered model won shifted holdout WAPE (0.3651 vs 0.3772) yet added waste cost in sim", "Simulation scores against observed (censored) sales, while recovered training shifted levels +6–10% upward with 71.4% uncalibrated coverage.", "saffron"),
        ("INFO · Phase 1 Sentinel SKUs", "16,039 train rows had discount == 0.0 (99.2% in SKUs 267 & 589, 15.2× volume)", "Likely free/accessory items that would silently dominate cost metrics. Excluded cleanly from the frozen 400-series subset.", "slate"),
        ("INFO · Simulated Economics", "No real financial savings claimed", "FreshRetailNet-50K quantities are globally normalized and lack prices, margins, waste fees, lead times, and stock on hand.", "slate"),
    ]
    for badge, title, body, color in failures:
        st.markdown(
            f'<div class="fail-card">'
            f'<span class="pill pill-{color}">{badge}</span>'
            f'<div class="fail-title">{title}</div>'
            f'<div class="fail-body">{body}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("#### Reproduce Everything")
    st.code(
        "python -m pytest -q\n"
        "python scripts/download_data.py\n"
        "python scripts/audit_phase1.py\n"
        "python scripts/run_phase2_baselines.py\n"
        "python scripts/run_phase3_recovery.py\n"
        "python scripts/run_phase4_experiments.py\n"
        "python scripts/run_phase5_drift_stress.py\n"
        "python scripts/run_phase6_extensions.py\n"
        "streamlit run app/dashboard.py",
        language="powershell",
    )
