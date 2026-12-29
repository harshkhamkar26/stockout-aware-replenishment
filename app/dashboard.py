"""ShelfPulse — Plain-English, Human-First Perishable Ordering Studio (Project 03).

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

SCENARIO_LABELS = {
    "calm": "On-Time Trucks (1d)",
    "variable": "Unpredictable (1–3d)",
    "disrupted": "Delayed Trucks (1–7d)",
}
LABEL_TO_SCENARIO = {v: k for k, v in SCENARIO_LABELS.items()}

st.set_page_config(
    page_title="ShelfPulse · Smart Store Ordering",
    layout="wide",
    initial_sidebar_state="expanded",
)

register_altair_theme()
inject_css()

# Subtle extra CSS for the 4-step plain-English logic strip
st.markdown(
    f"""
    <style>
    .logic-flow {{
        display: grid;
        grid-template-columns: 1fr auto 1fr auto 1fr auto 1fr;
        gap: 0.5rem;
        align-items: center;
        margin: 0.7rem 0 1rem 0;
    }}
    .logic-step {{
        background: rgba(18, 30, 25, 0.85);
        border: 1px solid {PALETTE["border"]};
        border-radius: 14px;
        padding: 0.75rem 0.9rem;
        text-align: center;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }}
    .logic-step:hover {{ transform: translateY(-2px); border-color: {PALETTE["border_strong"]}; }}
    .logic-step.final {{
        border-color: rgba(74, 240, 179, 0.52);
        background: linear-gradient(145deg, rgba(24, 52, 41, 0.9), rgba(14, 28, 23, 0.95));
        box-shadow: 0 8px 24px rgba(74, 240, 179, 0.14);
    }}
    .logic-num {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.62rem;
        font-weight: 700;
        color: {PALETTE["ink"]};
        line-height: 1.18;
    }}
    .logic-step.final .logic-num {{ color: {PALETTE["mint"]}; }}
    .logic-tag {{
        font-family: 'DM Sans', sans-serif;
        font-size: 0.80rem;
        font-weight: 700;
        color: {PALETTE["ink_muted"]};
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.25rem;
    }}
    .logic-note {{ font-family: 'DM Sans', sans-serif; font-size: 0.82rem; color: {PALETTE["ink_muted"]}; margin-top: 0.22rem; }}
    .logic-op {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.45rem;
        font-weight: 700;
        color: {PALETTE["mint"]};
        text-align: center;
    }}
    .story-grid {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.85rem;
        margin-bottom: 1.15rem;
        align-items: stretch;
    }}
    .story-card {{
        background: rgba(18, 30, 25, 0.78);
        border: 1px solid {PALETTE["border"]};
        border-radius: 14px;
        padding: 0.95rem 1.15rem;
        display: flex;
        flex-direction: column;
        justify-content: flex-start;
        height: 100%;
    }}
    @media (max-width: 1000px) {{
        .story-grid {{ grid-template-columns: repeat(2, 1fr); }}
    }}
    .story-card h5 {{
        font-family: 'Sora', sans-serif;
        margin: 0 0 0.35rem 0;
        font-size: 0.98rem;
        font-weight: 700;
        color: {PALETTE["mint"]};
    }}
    .story-card p {{
        font-family: 'DM Sans', sans-serif;
        margin: 0;
        font-size: 0.90rem;
        line-height: 1.5;
        color: {PALETTE["ink_muted"]};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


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


def _classify_status(row: pd.Series) -> str:
    if bool(row["drift_flagged"]):
        return "Needs Check"
    if float(row["inventory_position"]) < float(row["demand_q50"]):
        return "Running Low"
    if float(row["recommended_order_qty"]) > 0.05:
        return "Order Now"
    return "All Good"


def _build_plain_english_reason(
    *,
    store_id: int,
    product_id: int,
    scenario: str,
    lt_mean: float,
    shelf_life: int,
    penalty_ratio: float,
    slow_day: float,
    typical_day: float,
    busy_day: float,
    goal_stock: float,
    on_hand: float,
    on_way: float,
    raw_order: float,
    final_order: float,
    was_capped: bool,
    needs_check: bool,
) -> str:
    have = on_hand + on_way
    msg = (
        f"For <strong>Store {store_id} · Item {product_id}</strong>, shoppers typically buy "
        f"<strong>{typical_day:.2f}</strong> units a day (about <strong>{slow_day:.2f}</strong> on slow days "
        f"and <strong>{busy_day:.2f}</strong> on busy days). With <strong>{SCENARIO_LABELS[scenario].lower()}</strong> "
        f"(average <strong>{lt_mean:.1f}</strong> days) and running out hurting <strong>{penalty_ratio:.1f}×</strong> "
        f"more than throwing away extras, you want <strong>{goal_stock:.2f}</strong> units covered. "
        f"You already have <strong>{have:.2f}</strong> ({on_hand:.2f} on shelf + {on_way:.2f} on the truck), "
        f"leaving a gap of <strong>{raw_order:.2f}</strong>."
    )
    if was_capped:
        msg += (
            f" Because this food only stays fresh for <strong>{shelf_life} day(s)</strong>, our "
            f"<strong>Freshness Limit</strong> trimmed the order down to <strong>{final_order:.2f}</strong> "
            f"so it won't spoil together."
        )
    else:
        msg += f" Final suggested order: <strong>{final_order:.2f}</strong>."
    if needs_check:
        msg += " <strong>Heads up:</strong> Recent sales surprised our estimates — worth a quick human look."
    return msg


cfg = _load_yaml(CONFIG_PATH)
recs_all = _load_parquet(PROCESSED_DIR / "phase5_recommendations.parquet")
val_q = _load_parquet(PROCESSED_DIR / "phase4_val_quantile_preds.parquet")
p1_audit = _load_json(AUDIT_DIR / "phase1_audit_summary.json")

# ---------------------------------------------------------------------------
# Sidebar — Simple Everyday Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f'<div class="sec-kicker">Your Store Settings</div>'
        f'<div style="font-size:1.28rem;font-weight:700;color:{PALETTE["ink"]};margin-bottom:0.8rem;">'
        f"ShelfPulse</div>",
        unsafe_allow_html=True,
    )
    scen_label = st.selectbox(
        "How reliable are deliveries?",
        list(SCENARIO_LABELS.values()),
        index=1,
        help="Pick a 'what-if' delivery situation to test how orders change.",
    )
    scenario = LABEL_TO_SCENARIO[scen_label]

    shelf_life = st.slider(
        "Days the food stays fresh",
        1, 7, int(cfg.get("shelf_life_days", {}).get("default", 3)),
        help="Shorter shelf life means leftovers expire faster.",
    )
    cu_co_ratio = st.slider(
        "How bad is running out vs. wasting?",
        1.0, 9.0, 3.0, step=0.5,
        help="3× means an empty shelf costs you 3 times more than throwing away 1 unsold unit.",
    )
    apply_cap = st.toggle(
        "Turn on Freshness Limit",
        value=True,
        help="Stops us from ordering more than can sell before the food expires.",
    )
    cap_mult = st.select_slider(
        "Freshness Limit safety size",
        options=[0.75, 1.0, 1.25],
        value=1.0,
        disabled=not apply_cap,
        format_func=lambda v: {0.75: "Strict (0.75×)", 1.0: "Balanced (1.0×)", 1.25: "Generous (1.25×)"}[v],
    )

    st.divider()
    target_q = cu_co_ratio / (cu_co_ratio + 1.0)
    st.markdown(
        f"""
        <div style="font-size:0.79rem;color:{PALETTE["ink_muted"]};line-height:1.58;">
          <div style="margin-bottom:0.45rem;"><span class="pill pill-sand">Practice Numbers</span></div>
          Safety aim: <strong style="color:{PALETTE["mint"]};">{target_q * 100:.0f}%</strong> chance you won't run out<br/>
          Freshness Limit: <strong style="color:{PALETTE["mint"]};">{"ON" if apply_cap else "OFF"}</strong><br/><br/>
          Real store prices, truck times, and current stock aren't in the public dataset —
          so quantities are <strong>scaled test units</strong>, not dollars.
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
          <div class="hero-kicker"><span class="live-dot"></span>Fresh Grocery Replenishment · By Harsh</div>
          <h1 class="hero-title">Shelf<em>Pulse</em></h1>
          <p class="hero-sub">
            Order the right amount of fresh food every morning — even when empty shelves hide true demand
            and delivery trucks run late. Every number is explained in plain English, and <strong>you</strong> always make the final call.
          </p>
        </div>
        <div class="pill-row">
          <span class="pill pill-mint">{SCENARIO_LABELS[scenario]}</span>
          <span class="pill pill-sand">Fresh {shelf_life}d</span>
          <span class="pill pill-slate">You approve every order</span>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Live plain-English warning banner when food spoils quickly
if shelf_life <= 2 and scenario in {"variable", "disrupted"}:
    if apply_cap:
        st.markdown(
            f'<div class="signal-bar amber">'
            f'<strong>Freshness Limit is protecting you:</strong> Because this food only lasts <strong>{shelf_life} day(s)</strong> '
            f'and trucks can be late, ordering big batches causes spoilage. With the limit ON, our tests flipped 1-day food '
            f'from <strong>+45.5% extra cost</strong> to <strong>17.7% savings</strong>.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="signal-bar coral">'
            f'<strong>Spoilage Warning:</strong> With only <strong>{shelf_life} day(s)</strong> of freshness and unpredictable trucks, '
            f'turning the Freshness Limit OFF caused <strong>28% to 52% higher waste costs</strong> in our tests. '
            f'Turn it back ON in the left panel.</div>',
            unsafe_allow_html=True,
        )

tabs = st.tabs(
    [
        "Today's Orders",
        "Split My Budget",
        "Why This Beats Guessing",
        "Surprise & Delay Alerts",
        "Limits & How It Works",
    ]
)

# ===========================================================================
# TAB 1: Today's Orders (Plain-English Logic Flow + Queue + Live Sandbox)
# ===========================================================================
with tabs[0]:
    if recs_all.empty:
        st.error("Missing precomputed orders. Run `python scripts/run_phase5_drift_stress.py`.")
    else:
        view = recs_all[recs_all["scenario"] == scenario].copy().reset_index(drop=True)
        view["status"] = view.apply(_classify_status, axis=1)
        counts = view["status"].value_counts().to_dict()

        render_kpi_strip(
            [
                ("Needs Check", f"{counts.get('Needs Check', 0):,}", "Recent sales surprised us", "saffron"),
                ("Running Low", f"{counts.get('Running Low', 0):,}", "Below 1 typical day left", "coral"),
                ("Order Now", f"{counts.get('Order Now', 0):,}", "Ready to reorder", "mint"),
                ("All Good", f"{counts.get('All Good', 0):,}", "Enough stock for now", "slate"),
            ]
        )

        # Quick filter bar
        f1, f2, f3 = st.columns([2.4, 1.0, 1.2])
        with f1:
            pick_status = st.radio(
                "Filter list",
                ["All", "Needs Check", "Running Low", "Order Now", "All Good"],
                horizontal=True,
                label_visibility="collapsed",
            )
        with f2:
            cats = ["All"] + sorted(str(int(x)) for x in view["first_category_id"].unique())
            cat_pick = st.selectbox("Group", cats, label_visibility="collapsed")
        with f3:
            search_txt = st.text_input("Find store or item", placeholder="Search store or item #…", label_visibility="collapsed")

        filtered = view.copy()
        if pick_status != "All":
            filtered = filtered[filtered["status"] == pick_status]
        if cat_pick != "All":
            filtered = filtered[filtered["first_category_id"] == int(cat_pick)]
        if search_txt.strip():
            q = search_txt.strip()
            filtered = filtered[
                filtered["store_id"].astype(str).str.contains(q)
                | filtered["product_id"].astype(str).str.contains(q)
            ]

        rank_map = {"Needs Check": 0, "Running Low": 1, "Order Now": 2, "All Good": 3}
        filtered = (
            filtered.assign(_rk=filtered["status"].map(rank_map))
            .sort_values(["_rk", "recommended_order_qty"], ascending=[True, False])
            .drop(columns=["_rk"])
        )

        q_col, dial_col = st.columns([1.65, 1.0])
        with q_col:
            show_cols = [
                "status", "store_id", "product_id", "recommended_order_qty",
                "target_order_up_to", "inventory_position", "demand_q10", "demand_q50", "demand_q90",
            ]
            st.dataframe(
                filtered[show_cols],
                width="stretch",
                height=388,
                hide_index=True,
                column_config={
                    "status": st.column_config.TextColumn("Status"),
                    "store_id": st.column_config.NumberColumn("Store #", format="%d"),
                    "product_id": st.column_config.NumberColumn("Item #", format="%d"),
                    "recommended_order_qty": st.column_config.NumberColumn("Suggested Order", format="%.2f"),
                    "target_order_up_to": st.column_config.NumberColumn("Ideal Level", format="%.2f"),
                    "inventory_position": st.column_config.NumberColumn("Have + On Way", format="%.2f"),
                    "demand_q10": st.column_config.NumberColumn("Slow Day", format="%.2f"),
                    "demand_q50": st.column_config.NumberColumn("Typical Day", format="%.2f"),
                    "demand_q90": st.column_config.NumberColumn("Busy Day", format="%.2f"),
                },
            )
        with dial_col:
            stock_stats = p1_audit.get("frn50k", {}).get("train_summary", {}).get("stockouts", {})
            if stock_stats:
                render_chrono_dial(
                    stock_stats["hourly_oos_rate_by_hour"],
                    stock_stats["hourly_mean_sale_instock_by_hour"],
                    height=395,
                )

        if not filtered.empty:
            st.markdown('<div class="sec-kicker" style="margin-top:0.85rem;">Item Calculator</div>', unsafe_allow_html=True)
            opts = [
                f"[{r.status}] Store {int(r.store_id)} · Item {int(r.product_id)}"
                for r in filtered.itertuples()
            ]
            pick_i = st.selectbox("Pick an item to explore the order math", range(len(opts)), format_func=lambda i: opts[i])
            row = filtered.iloc[pick_i]
            sid, pid = int(row["store_id"]), int(row["product_id"])

            sb1, sb2, sb3 = st.columns([1.0, 1.0, 1.3])
            with sb1:
                live_on_hand = st.number_input(
                    "Already on shelf (test input)",
                    min_value=0.0,
                    value=float(row["usable_on_hand"]),
                    step=0.1,
                    key=f"oh_{sid}_{pid}_{scenario}",
                )
            with sb2:
                live_on_way = st.number_input(
                    "Already on a truck (test input)",
                    min_value=0.0,
                    value=float(row["on_order_pipeline"]),
                    step=0.1,
                    key=f"oo_{sid}_{pid}_{scenario}",
                )
            with sb3:
                st.markdown(
                    f'<div style="padding-top:1.55rem;font-size:0.83rem;color:{PALETTE["ink_muted"]};">'
                    f'Change either number above to watch the order formula recalculate live.</div>',
                    unsafe_allow_html=True,
                )

            # Live exact calculation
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

            goal_stock = compute_joint_order_up_to(
                q_probs=q_probs,
                q_vals=q_vals,
                lead_time_values=lt_vals,
                lead_time_probs=lt_probs,
                review_period_days=1,
                target_quantile=target_q,
                n_sims=400,
                seed=100 + sid + pid,
            )
            have_total = live_on_hand + live_on_way
            raw_order = max(0.0, goal_stock - have_total)
            fresh_limit = float(cap_mult) * float(shelf_life) * q50
            final_order = min(raw_order, fresh_limit) if apply_cap else raw_order
            was_capped = apply_cap and (raw_order > fresh_limit + 1e-6)

            # SIGNATURE 4-STEP VISUAL ORDER FORMULA
            cap_note = f"Trimmed to {fresh_limit:.2f}" if was_capped else (f"Limit {fresh_limit:.2f} (ok)" if apply_cap else "Limit turned off")
            st.markdown(
                f"""
                <div class="logic-flow">
                  <div class="logic-step">
                    <div class="logic-tag">1. Stock Goal</div>
                    <div class="logic-num">{goal_stock:.2f}</div>
                    <div class="logic-note">Needed before truck arrives</div>
                  </div>
                  <div class="logic-op">−</div>
                  <div class="logic-step">
                    <div class="logic-tag">2. Already Have</div>
                    <div class="logic-num">{have_total:.2f}</div>
                    <div class="logic-note">{live_on_hand:.1f} shelf + {live_on_way:.1f} on way</div>
                  </div>
                  <div class="logic-op">=</div>
                  <div class="logic-step">
                    <div class="logic-tag">3. Gap to Fill</div>
                    <div class="logic-num">{raw_order:.2f}</div>
                    <div class="logic-note">Raw order suggestion</div>
                  </div>
                  <div class="logic-op">→</div>
                  <div class="logic-step final">
                    <div class="logic-tag">4. Final Order</div>
                    <div class="logic-num">{final_order:.2f}</div>
                    <div class="logic-note">{cap_note}</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            plain_why = _build_plain_english_reason(
                store_id=sid,
                product_id=pid,
                scenario=scenario,
                lt_mean=lt_mean,
                shelf_life=shelf_life,
                penalty_ratio=cu_co_ratio,
                slow_day=q10,
                typical_day=q50,
                busy_day=q90,
                goal_stock=goal_stock,
                on_hand=live_on_hand,
                on_way=live_on_way,
                raw_order=raw_order,
                final_order=final_order,
                was_capped=was_capped,
                needs_check=bool(row["drift_flagged"]),
            )
            sig_cls = "signal-bar coral" if (shelf_life <= 2 and not apply_cap and scenario != "calm") else "signal-bar"
            st.markdown(f'<div class="{sig_cls}"><strong>In plain English:</strong> {plain_why}</div>', unsafe_allow_html=True)

            mc_col, hist_col = st.columns([1.08, 1.12])
            with mc_col:
                render_mc_instrument(
                    q_vals=q_vals.tolist(),
                    lt_vals=lt_vals.tolist(),
                    lt_probs=lt_probs.tolist(),
                    target_q=target_q,
                    inv_position=have_total,
                    shelf_life=shelf_life,
                    apply_cap=apply_cap,
                    cap_mult=cap_mult,
                    height=408,
                )
            with hist_col:
                if not sku_hist.empty:
                    st.altair_chart(
                        chart_sku_history_and_band(sku_hist, float(row["aci_margin"])),
                        width="stretch",
                    )

            st.markdown("#### Override or Approve This Order")
            with st.form(f"ov_form_{sid}_{pid}_{scenario}"):
                oc1, oc2, oc3, oc4 = st.columns([1.0, 1.3, 1.0, 1.7])
                ov_qty = oc1.number_input("Your final order", min_value=0.0, value=float(final_order), step=0.1)
                ov_reason = oc2.selectbox(
                    "Why?",
                    ["Looks good — approve", "Fridge is full", "Local event coming", "Supplier short", "Quality worry", "Weather worry", "Other"],
                )
                ov_planner = oc3.text_input("Your name", value="Harsh")
                ov_note = oc4.text_input("Quick note (optional)", placeholder="e.g., weekend rush expected")
                submitted = st.form_submit_button(
                    f"Save My Decision ({ov_qty - final_order:+.2f} vs suggestion)",
                    type="primary",
                )
                if submitted:
                    evt = append_override(
                        store_id=sid,
                        product_id=pid,
                        scenario=scenario,
                        recommended_qty=final_order,
                        override_qty=ov_qty,
                        reason_code=ov_reason,
                        note=ov_note,
                        planner_id=ov_planner,
                    )
                    st.success(f"Saved! Change logged: {evt['delta_qty']:+.2f} ({ov_reason}).")

        with st.expander("Past Decisions Saved", expanded=False):
            ov_events = read_overrides(limit=25)
            if ov_events:
                st.dataframe(pd.DataFrame(ov_events), width="stretch", hide_index=True)
            else:
                st.caption("No decisions saved yet — try saving one above.")


# ===========================================================================
# TAB 2: Split My Budget (Plain-English Constrained Allocator)
# ===========================================================================
with tabs[1]:
    st.markdown('<div class="sec-kicker">Limited Money &amp; Fridge Space</div>', unsafe_allow_html=True)
    st.subheader("Smart Budget Splitter")
    st.caption(
        "When you can't afford to buy everything, **Simple Ranking** fills top sellers until cash runs out — "
        "leaving hundreds of other shelves empty. Our **Smart Splitter** spreads cash & fridge space where the first units help most."
    )

    p6_csv = _load_csv(AUDIT_DIR / "phase6_p6_allocation.csv")
    if recs_all.empty or val_q.empty:
        st.error("Run the data preparation scripts first.")
    else:
        sl1, sl2, sl3 = st.columns([1.2, 1.2, 0.75])
        budget_pct = sl1.slider("Available cash (% of full wish list)", 25, 100, 45, step=5)
        space_pct = sl2.slider("Available fridge space (% of full wish list)", 25, 100, 50, step=5)
        use_moq = sl3.toggle("Require minimum order (0.40)", value=True)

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
        comp_skus = milp_out[["store_id", "product_id", "desired_qty", "unit_cost", "unit_space", "alloc_qty"]].rename(
            columns={"alloc_qty": "milp_qty"}
        )
        comp_skus["greedy_qty"] = greedy_out["alloc_qty"].to_numpy()
        rescued_df = comp_skus[(comp_skus["milp_qty"] > 0.01) & (comp_skus["greedy_qty"] <= 0.01)]
        net_extra = int(milp_meta["n_funded_skus"]) - int(greedy_meta["n_funded_skus"])

        render_kpi_strip(
            [
                ("Extra Value Gained", f"{lift_pct:+.1f}%", "Better return from same cash", "mint"),
                ("Items Stocked", f"{milp_meta['n_funded_skus']} / 400", f"{len(rescued_df)} saved (gold) · net {net_extra:+d} vs Simple", "saffron"),
                ("Cash Used", f"{milp_meta['budget_used']:,.1f}", f"Limit {milp_meta['budget_limit']:,.1f} ({budget_pct}%)", "slate"),
                ("Fridge Space Used", f"{milp_meta['space_used']:,.1f}", f"Limit {milp_meta['space_limit']:,.1f} ({space_pct}%)", "slate"),
            ]
        )

        render_allocation_mosaic(comp_skus, height=408)
        with st.expander(f"See the {len(rescued_df)} items Smart Splitter saved from being skipped", expanded=False):
            st.dataframe(
                rescued_df.sort_values("milp_qty", ascending=False).head(40),
                width="stretch",
                hide_index=True,
                column_config={
                    "store_id": st.column_config.NumberColumn("Store #", format="%d"),
                    "product_id": st.column_config.NumberColumn("Item #", format="%d"),
                    "desired_qty": st.column_config.NumberColumn("Wanted", format="%.2f"),
                    "milp_qty": st.column_config.NumberColumn("Smart Gave", format="%.2f"),
                    "greedy_qty": st.column_config.NumberColumn("Simple Gave", format="%.2f"),
                },
            )


# ===========================================================================
# TAB 3: Why This Beats Guessing (Plain-English Proof)
# ===========================================================================
with tabs[2]:
    ab = _load_csv(AUDIT_DIR / "phase4_central_ablation.csv")
    hold = _load_csv(AUDIT_DIR / "phase4_eval_holdout.csv")
    p3_rec = _load_csv(AUDIT_DIR / "phase3_recovery_overall.csv")
    p5_cap = _load_csv(AUDIT_DIR / "phase6_p5_cap_sweep.csv")

    st.markdown(
        """
        <div class="story-grid">
          <div class="story-card">
            <h5>1. Empty shelves lie</h5>
            <p>If strawberries sell out at 11 AM, cash registers record fewer sales — fooling basic apps into ordering too little again.</p>
          </div>
          <div class="story-card">
            <h5>2. Lower error ≠ lower cost</h5>
            <p>A forecast that looks slightly "less accurate" on paper still saves up to 17% when running out costs more than spoilage.</p>
          </div>
          <div class="story-card">
            <h5>3. Late trucks change everything</h5>
            <p>Testing 400 possible futures cut total cost by <strong>36%</strong> on our unseen summer test week when trucks ran late.</p>
          </div>
          <div class="story-card">
            <h5>4. Fresh food needs a cap</h5>
            <p>Without the Freshness Limit, 1-day food spoils fast. Turning the limit ON flipped a <strong>+45.5% loss into 17.7% savings</strong>.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not ab.empty:
        ev1, ev2 = st.columns(2)
        with ev1:
            short_scen = {"calm": "On-Time", "variable": "Unpredictable", "disrupted": "Delayed"}
            short_to_scen = {v: k for k, v in short_scen.items()}
            ab_scen_lbl = st.radio("Delivery situation", list(short_scen.values()), index=2, horizontal=True, key="ev_sc")
            ab_scen = short_to_scen[ab_scen_lbl]
        with ev2:
            lens_choice = st.radio(
                "Which days to count",
                ["All 400 items (recorded sales)", "Only fully stocked weeks (exact demand)"],
                horizontal=True,
                key="ev_ln",
            )
            ab_lens = "all_series_observed_sales" if lens_choice.startswith("All") else "clean_7d_uncensored_only"
        st.altair_chart(chart_stacked_cost_anatomy(ab, ab_scen, ab_lens), width="stretch")

    c_left, c_right = st.columns(2)
    with c_left:
        if not p5_cap.empty:
            st.altair_chart(chart_shelf_life_crossover(p5_cap), width="stretch")
    with c_right:
        if not hold.empty:
            st.markdown("#### Final Unseen Test Week (+19.5% Hotter Summer Jump)")
            show_h = hold.copy()
            show_h["scenario"] = show_h["scenario"].map({"calm": "On-Time", "variable": "Unpredictable", "disrupted": "Delayed"}).fillna(show_h["scenario"])
            show_h["experiment"] = show_h["experiment"].map(
                {
                    "exp1_raw_baseline": "Basic Rule",
                    "exp4_raw_quantile_uncertainty": "Smart (Raw)",
                    "exp4_rec_quantile_uncertainty": "Smart (Fixed)",
                }
            ).fillna(show_h["experiment"])
            st.dataframe(
                show_h[["scenario", "experiment", "fill_rate", "waste_rate", "total_cost"]],
                width="stretch",
                hide_index=True,
                column_config={
                    "scenario": st.column_config.TextColumn("Trucks"),
                    "experiment": st.column_config.TextColumn("Method"),
                    "fill_rate": st.column_config.NumberColumn("Filled", format="%.1%"),
                    "waste_rate": st.column_config.NumberColumn("Waste", format="%.1%"),
                    "total_cost": st.column_config.NumberColumn("Cost", format="%.1f"),
                },
            )
            st.caption("Savings vs. Basic Rule: **10.1% lower** on-time · **24.8% lower** unpredictable · **36.4% lower** delayed.")

    if not p3_rec.empty:
        st.markdown("---")
        st.altair_chart(chart_p1_recovery(p3_rec), width="stretch")


# ===========================================================================
# TAB 4: Surprise & Delay Alerts (Self-Adjusting Safety Range)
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
                ("Fixed Range Caught", f"{r['raw_coverage_all_21d']:.1%}", "Aim was 80% — too narrow", "saffron"),
                ("Self-Adjusting Range", f"{r['aci_coverage_all_21d']:.1%}", "Hit the 80% aim automatically", "mint"),
                ("Rush Alert Speed", f"{sp['detection_delay_days']} days", f"False alarms: {sp['false_alarm_rate_calm']:.1%}", "mint"),
                ("Late-Truck Alert Speed", f"{dl['detection_delay_days']} days", f"False alarms: {dl['false_alarm_rate_calm']:.1%}", "mint"),
            ]
        )

    if not spike.empty:
        render_shock_replay(spike, height=355)
    if not delay.empty:
        st.altair_chart(chart_delay_shock(delay), width="stretch")


# ===========================================================================
# TAB 5: Limits & How It Works (Plain English + Technical Translator)
# ===========================================================================
with tabs[4]:
    st.markdown('<div class="sec-kicker">Honest Boundaries</div>', unsafe_allow_html=True)
    st.subheader("What Works, What Doesn't, and Why")
    failures = [
        ("IMPORTANT · 1–2 Day Produce", "Without the Freshness Limit, ordering ahead backfires", "Fast deliveries stack up and spoil before selling. Turning the Freshness Limit ON cut 1-day spoilage nearly 4× and flipped +45.5% loss to 17.7% savings.", "coral"),
        ("CAUTION · Slow-Moving Items", "Low-volume items are harder to guess from morning sales", "One random customer at 9 AM makes a simple multiplier jump wildly — so slow items use steady historical patterns instead.", "saffron"),
        ("CAUTION · Hour-by-Hour Guessing", "Exact hourly numbers are noisy, daily totals are sharp", "Our missing-sales fix cuts daily error in half (50% → 26%) even though individual quiet hours bounce around zero.", "saffron"),
        ("NOTE · Two Weird Test Items Removed", "Two special products sold 15× normal volume at zero discount", "Likely free bags/accessories — removed so they don't skew every store's results.", "slate"),
        ("NOTE · Practice Money & Times", "No real-world dollar savings claimed", "The public dataset has no prices, supplier truck times, shelf life, or current shelf stock — every dollar figure is a test assumption.", "slate"),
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

    st.markdown("#### Plain-English Guide (For Non-Tech & Tech Readers)")
    glossary = pd.DataFrame(
        [
            ("Missing-Sales Fix", "Censored demand recovery (LightGBM Tweedie imputer, P1)", "Estimates demand lost during empty-shelf hours."),
            ("Penalty Balance", "Newsvendor ratio Cu / (Cu + Co) (P2)", "Weighs running out against throwing food away."),
            ("400 What-If Futures", "Joint demand × lead-time Monte Carlo (P3)", "Tests busy days and late trucks together."),
            ("Self-Adjusting Safety Range", "Online Adaptive Conformal Inference (P4)", "Automatically widens forecast ranges after surprises."),
            ("Freshness Limit", "Per-batch FIFO perishable cap (P5+)", "Prevents one large order from expiring together."),
            ("Smart Budget Splitter", "Exact HiGHS Mixed-Integer Linear Program (P6)", "Spreads tight cash & fridge space across more items."),
            ("Save My Decision", "Human-in-the-loop JSONL override log (P7)", "Keeps the store planner in final control."),
        ],
        columns=["Plain Name (In App)", "Technical Name (In Code)", "What It Actually Does"],
    )
    st.dataframe(glossary, width="stretch", hide_index=True)

    with st.expander("Reproduce everything from scratch", expanded=False):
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
