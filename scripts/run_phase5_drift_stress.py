"""Phase 5: P4 drift monitoring, Adaptive Conformal Inference (ACI), and P7 recommendation snapshot.

Evaluates:
  1. Real validation stream (`phase4_val_quantile_preds.parquet`): fixes under-coverage
     from Phase 4 (`72.45%` -> ~`80%`) strictly online using uncensored observations.
  2. Injected demand-spike stress test (+80% jump at day 30): measures detection delay,
     false-alarm rate during calm days, and coverage drop + ACI recovery.
  3. Injected supplier-delay stress test (L=1 -> L=5 at day 30): measures detection delay
     and false-alarm rate.
  4. Generates `data/processed/phase5_recommendations.parquet` (400 series x 3 scenarios)
     for instant FastAPI & Streamlit dashboard startup.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from replenishment.explain import build_recommendation_explanation
from replenishment.monitoring import (
    AdaptiveConformalCalibrator,
    DriftThresholds,
    evaluate_drift_flags,
    run_online_aci_dataframe,
)
from replenishment.policies import compute_joint_order_up_to

PROCESSED_DIR = ROOT / "data" / "processed"
AUDIT_DIR = ROOT / "data" / "audits"
CONFIG_PATH = ROOT / "configs" / "assumptions.yaml"


def run_demand_spike_stress_test(
    n_days: int = 60,
    shock_day: int = 30,
    spike_multiplier: float = 1.8,
    seed: int = 42,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Inject a sudden +80% demand regime shift and measure detection delay, false alarms & ACI recovery."""
    rng = np.random.default_rng(seed)
    base_mean = 2.0
    sigma = 0.45
    # Static unadapted model intervals (exact 80% normal coverage during calm regime)
    z80 = 1.2815515655446004
    raw_lo = np.full(n_days, max(0.0, base_mean - z80 * sigma))
    raw_hi = np.full(n_days, base_mean + z80 * sigma)
    q50 = np.full(n_days, base_mean)

    # Demand stream: N(2.0, 0.45^2) calm -> N(3.6, 0.55^2) after shock_day
    y = np.zeros(n_days, dtype=np.float64)
    for t in range(n_days):
        if t < shock_day:
            y[t] = max(0.0, float(rng.normal(base_mean, sigma)))
        else:
            y[t] = max(0.0, float(rng.normal(base_mean * spike_multiplier, sigma * 1.2)))

    cal = AdaptiveConformalCalibrator(nominal_alpha=0.20, gamma=0.05, window_size=25)
    thresholds = DriftThresholds(max_abs_bias=0.20, min_coverage_80=0.70, min_obs=5)
    win = 7

    rows: list[dict[str, object]] = []
    first_alarm_after_shock: int | None = None
    calm_alarms = 0

    for t in range(n_days):
        clo, chi, delta = cal.calibrate_interval(raw_lo[t], raw_hi[t])
        raw_cov = int(raw_lo[t] <= y[t] <= raw_hi[t])
        cal_cov = int(clo <= y[t] <= chi)

        # Rolling drift check strictly on past observations [max(0, t-win+1)..t]
        start = max(0, t - win + 1)
        diag = evaluate_drift_flags(
            y[start : t + 1], q50[start : t + 1], raw_lo[start : t + 1], raw_hi[start : t + 1], thresholds
        )
        flagged = bool(diag["flagged"])
        if t < shock_day and flagged:
            calm_alarms += 1
        if t >= shock_day and flagged and first_alarm_after_shock is None:
            first_alarm_after_shock = t - shock_day + 1

        cal.update(y[t], raw_lo[t], raw_hi[t], is_uncensored=True)
        rows.append(
            {
                "stress_test": "demand_spike_80pct",
                "day": t,
                "post_shock": int(t >= shock_day),
                "y_true": round(float(y[t]), 4),
                "raw_lo": round(float(raw_lo[t]), 4),
                "raw_hi": round(float(raw_hi[t]), 4),
                "cal_lo": round(float(clo), 4),
                "cal_hi": round(float(chi), 4),
                "aci_margin": round(float(delta), 4),
                "raw_covered": raw_cov,
                "cal_covered": cal_cov,
                "drift_flagged": int(flagged),
            }
        )

    trace = pd.DataFrame(rows)
    calm = trace[trace["day"] < shock_day]
    shock_early = trace[(trace["day"] >= shock_day) & (trace["day"] < shock_day + 10)]
    shock_late = trace[trace["day"] >= shock_day + 10]
    metrics = {
        "stress_test": "demand_spike_80pct",
        "shock_day": shock_day,
        "spike_multiplier": spike_multiplier,
        "detection_delay_days": first_alarm_after_shock,
        "false_alarm_rate_calm": round(float(calm_alarms / shock_day), 4),
        "raw_coverage_calm": round(float(calm["raw_covered"].mean()), 4),
        "raw_coverage_shock_early_10d": round(float(shock_early["raw_covered"].mean()), 4),
        "raw_coverage_shock_late_20d": round(float(shock_late["raw_covered"].mean()), 4),
        "aci_coverage_calm": round(float(calm["cal_covered"].mean()), 4),
        "aci_coverage_shock_early_10d": round(float(shock_early["cal_covered"].mean()), 4),
        "aci_coverage_shock_late_20d": round(float(shock_late["cal_covered"].mean()), 4),
        "aci_mean_margin_late_20d": round(float(shock_late["aci_margin"].mean()), 4),
    }
    return metrics, trace


def run_supplier_delay_stress_test(
    n_days: int = 60,
    shock_day: int = 30,
    seed: int = 99,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Inject a sudden supplier lead-time shift (calm 1.2d mean -> disrupted 4.5d mean)."""
    rng = np.random.default_rng(seed)
    lts = np.zeros(n_days, dtype=np.int64)
    for t in range(n_days):
        if t < shock_day:
            lts[t] = int(rng.choice([1, 2], p=[0.8, 0.2]))
        else:
            lts[t] = int(rng.choice([3, 4, 5, 6], p=[0.2, 0.3, 0.3, 0.2]))

    baseline_lt = 1.2
    thresholds = DriftThresholds(lt_delay_threshold_days=0.75, min_obs=3)
    win = 5
    rows = []
    first_alarm: int | None = None
    calm_alarms = 0

    for t in range(n_days):
        start = max(0, t - win + 1)
        diag = evaluate_drift_flags(
            np.ones(1), np.ones(1), np.zeros(1), np.full(1, 2.0),
            thresholds=thresholds,
            observed_lead_times=lts[start : t + 1],
            baseline_mean_lt=baseline_lt,
        )
        flagged = bool(diag["flagged"])
        if t < shock_day and flagged:
            calm_alarms += 1
        if t >= shock_day and flagged and first_alarm is None:
            first_alarm = t - shock_day + 1
        rows.append(
            {
                "stress_test": "supplier_delay_shift",
                "day": t,
                "post_shock": int(t >= shock_day),
                "observed_lt_days": int(lts[t]),
                "rolling_lt_mean": round(float(lts[start : t + 1].mean()), 3),
                "drift_flagged": int(flagged),
            }
        )

    metrics = {
        "stress_test": "supplier_delay_shift",
        "shock_day": shock_day,
        "baseline_mean_lt_days": baseline_lt,
        "post_shock_mean_lt_days": round(float(lts[shock_day:].mean()), 3),
        "detection_delay_days": first_alarm,
        "false_alarm_rate_calm": round(float(calm_alarms / shock_day), 4),
    }
    return metrics, pd.DataFrame(rows)


def main() -> int:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))

    val_preds = pd.read_parquet(PROCESSED_DIR / "phase4_val_quantile_preds.parquet")
    val_preds = val_preds.sort_values(["dt", "store_id", "product_id"]).reset_index(drop=True)

    # 1. Real validation stream ACI calibration (strictly chronological, uncensored updates only!)
    print("[Phase 5] Running online Adaptive Conformal Inference (ACI) on Phase 4 val stream...")
    aci_df = run_online_aci_dataframe(
        val_preds,
        target_col="sale_amount",
        lo_col="q10",
        hi_col="q90",
        uncensored_col="stock_hour6_22_cnt",
        nominal_alpha=0.20,
        gamma=0.05,
        window_size=400,
    )
    unc_mask = aci_df["stock_hour6_22_cnt"] == 0
    real_dates = sorted(aci_df["dt"].unique().tolist())
    # Skip first 3 days as ACI warm-up when checking post-adaptation coverage
    warm_mask = unc_mask & (aci_df["dt"] >= real_dates[3])
    last_week_mask = unc_mask & (aci_df["dt"] >= real_dates[-7])

    real_aci_metrics = {
        "n_uncensored_total": int(unc_mask.sum()),
        "raw_coverage_all_21d": round(float(aci_df.loc[unc_mask, "raw_covered"].mean()), 4),
        "aci_coverage_all_21d": round(float(aci_df.loc[unc_mask, "cal_covered"].mean()), 4),
        "raw_coverage_post_3d_warmup": round(float(aci_df.loc[warm_mask, "raw_covered"].mean()), 4),
        "aci_coverage_post_3d_warmup": round(float(aci_df.loc[warm_mask, "cal_covered"].mean()), 4),
        "raw_coverage_last_7d": round(float(aci_df.loc[last_week_mask, "raw_covered"].mean()), 4),
        "aci_coverage_last_7d": round(float(aci_df.loc[last_week_mask, "cal_covered"].mean()), 4),
        "raw_mean_width": round(float((aci_df.loc[warm_mask, "q90"] - aci_df.loc[warm_mask, "q10"]).mean()), 4),
        "aci_mean_width": round(float((aci_df.loc[warm_mask, "cal_q90"] - aci_df.loc[warm_mask, "cal_q10"]).mean()), 4),
        "mean_aci_margin_post_3d": round(float(aci_df.loc[warm_mask, "aci_margin"].mean()), 4),
    }

    # 2. Injected shock stress tests (demand spike + supplier delay)
    print("[Phase 5] Running injected demand-spike (+80%) & supplier-delay stress tests...")
    spike_metrics, spike_trace = run_demand_spike_stress_test()
    delay_metrics, delay_trace = run_supplier_delay_stress_test()

    spike_trace.to_csv(AUDIT_DIR / "phase5_spike_stress_trace.csv", index=False)
    delay_trace.to_csv(AUDIT_DIR / "phase5_delay_stress_trace.csv", index=False)
    pd.DataFrame([spike_metrics, delay_metrics]).to_csv(AUDIT_DIR / "phase5_drift_metrics.csv", index=False)

    # 3. Per-series drift flags + ready-to-serve recommendation snapshot (400 series x 3 scenarios)
    print("[Phase 5] Building explainable recommendation snapshot (400 series x 3 scenarios)...")
    latest_dt = real_dates[-1]
    cu = float(cfg["costs"]["shortage_cost_cu"])
    co = float(cfg["costs"]["excess_waste_cost_co"])
    shelf_life = int(cfg["shelf_life_days"]["default"])
    target_q = cu / (cu + co)
    thresholds = DriftThresholds(max_abs_bias=0.25, min_coverage_80=0.65, min_obs=5)

    series_drift: dict[tuple[int, int], dict[str, object]] = {}
    for (sid, pid), g in aci_df.groupby(["store_id", "product_id"]):
        g_unc = g[g["stock_hour6_22_cnt"] == 0]
        diag = evaluate_drift_flags(
            g_unc["sale_amount"].to_numpy(),
            g_unc["q50"].to_numpy(),
            g_unc["cal_q10"].to_numpy(),
            g_unc["cal_q90"].to_numpy(),
            thresholds=thresholds,
        )
        series_drift[(int(sid), int(pid))] = diag

    latest_rows = aci_df[aci_df["dt"] == latest_dt].copy().reset_index(drop=True)
    q_probs = np.array([0.10, 0.25, 0.50, 0.75, 0.90], dtype=np.float64)
    rng_stock = np.random.default_rng(2026)

    rec_records: list[dict[str, object]] = []
    for scen_name, scen_cfg in cfg["lead_time_scenarios"].items():
        lt_vals = np.array(scen_cfg["values_days"], dtype=np.int64)
        lt_probs = np.array(scen_cfg["probabilities"], dtype=np.float64)
        lt_mean = float(np.sum(lt_vals * lt_probs))

        for i in range(len(latest_rows)):
            r = latest_rows.iloc[i]
            sid, pid = int(r["store_id"]), int(r["product_id"])
            # Use ACI-calibrated outer bounds [cal_q10, cal_q90] with inner quantiles [q25, q50, q75]
            q_vals = np.sort(
                np.array([r["cal_q10"], r["q25"], r["q50"], r["q75"], r["cal_q90"]], dtype=np.float64)
            )
            target_s = compute_joint_order_up_to(
                q_probs=q_probs,
                q_vals=q_vals,
                lead_time_values=lt_vals,
                lead_time_probs=lt_probs,
                review_period_days=int(cfg["review_period_days"]),
                target_quantile=target_q,
                n_sims=300,
                seed=5000 + i,
            )
            # Simulated illustrative starting stock position (EXPLICITLY labeled simulated!)
            on_hand = round(float(max(0.0, r["q50"] * rng_stock.uniform(0.3, 1.4))), 2)
            on_order = round(float(max(0.0, r["q50"] * rng_stock.choice([0.0, 0.5, 1.0], p=[0.6, 0.25, 0.15]))), 2)
            order_qty = max(0.0, target_s - (on_hand + on_order))

            drift = series_drift.get((sid, pid), {"flagged": False, "reasons": [], "bias": 0.0, "coverage_80pct": 1.0})
            exp = build_recommendation_explanation(
                store_id=sid,
                product_id=pid,
                scenario=scen_name,
                lead_time_mean_days=lt_mean,
                shelf_life_days=shelf_life,
                cu=cu,
                co=co,
                q10=float(r["cal_q10"]),
                q50=float(r["q50"]),
                q90=float(r["cal_q90"]),
                target_order_up_to=target_s,
                usable_on_hand=on_hand,
                on_order_pipeline=on_order,
                recommended_order_qty=order_qty,
                drift_flagged=bool(drift["flagged"]),
                drift_reasons=list(drift["reasons"]),
            )
            exp["date"] = latest_dt
            exp["raw_q10"] = round(float(r["q10"]), 4)
            exp["raw_q90"] = round(float(r["q90"]), 4)
            exp["aci_margin"] = round(float(r["aci_margin"]), 4)
            exp["stock_position_is_simulated"] = True
            exp["first_category_id"] = int(r["first_category_id"])
            rec_records.append(exp)

    recs_df = pd.DataFrame(rec_records)
    recs_df.to_parquet(PROCESSED_DIR / "phase5_recommendations.parquet", index=False)

    n_flagged_series = sum(1 for d in series_drift.values() if d["flagged"])
    summary = {
        "real_validation_aci": real_aci_metrics,
        "demand_spike_stress_test": spike_metrics,
        "supplier_delay_stress_test": delay_metrics,
        "recommendations_snapshot": {
            "date": latest_dt,
            "n_rows": int(len(recs_df)),
            "n_series": int(len(latest_rows)),
            "n_drift_flagged_series": int(n_flagged_series),
            "drift_flagged_share": round(float(n_flagged_series / max(len(latest_rows), 1)), 4),
        },
    }
    (AUDIT_DIR / "phase5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Real Validation Stream: Uncalibrated vs ACI (Target 80%) ===")
    print(json.dumps(real_aci_metrics, indent=2))
    print("\n=== Injected Stress Tests ===")
    print(json.dumps({"demand_spike": spike_metrics, "supplier_delay": delay_metrics}, indent=2))
    print(f"\n[done] Saved {len(recs_df):,} explainable recommendation rows ({n_flagged_series}/400 series drift-flagged).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
