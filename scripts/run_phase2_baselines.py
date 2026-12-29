"""Phase 2: Reproducible rolling-origin baseline forecasts & simulator benchmark.

Evaluates simple causal baselines (moving average 7d/14d, weekly seasonal-naive 7d)
and a fixed-lead-time reorder-point policy across 3 rolling 7-day validation folds
strictly inside the 90-day train split (data/eval.parquet remains UNTOUCHED).

Outputs:
- data/audits/phase2_forecast_metrics.csv
- data/audits/phase2_inventory_metrics.csv
- data/audits/phase2_summary.json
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

from replenishment.baselines import rolling_one_step_forecasts
from replenishment.metrics import compute_point_metrics
from replenishment.simulator import SimConfig, make_fixed_rop_policy, simulate_series

PROCESSED_DIR = ROOT / "data" / "processed"
AUDIT_DIR = ROOT / "data" / "audits"
CONFIG_PATH = ROOT / "configs" / "assumptions.yaml"


def sample_lead_times(
    rng: np.random.Generator,
    n_days: int,
    values: list[int],
    probs: list[float],
) -> np.ndarray:
    return rng.choice(np.array(values, dtype=np.int64), size=n_days, p=np.array(probs, dtype=np.float64))


def main() -> int:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))

    sub_train = pd.read_parquet(PROCESSED_DIR / "frn50k_subset_train.parquet")
    # Ensure strict time order
    sub_train = sub_train.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)

    # Sanity guard: confirm zero discount <= 0 rows in cleaned working subset
    bad_disc = int((sub_train["discount"] <= 0.0).sum())
    if bad_disc > 0:
        raise RuntimeError(f"Subset contains {bad_disc} discount <= 0 rows; re-run audit_phase1.py first.")

    all_dates = sorted(sub_train["dt"].unique().tolist())
    assert len(all_dates) == 90, f"Expected 90 train dates, found {len(all_dates)}"

    # 3 rolling 7-day validation folds at the end of train (keep eval.parquet untouched!)
    val_len = int(cfg["splits"]["validation_fold_days"])
    n_folds = int(cfg["splits"]["num_rolling_folds"])
    folds = []
    for k in range(n_folds, 0, -1):
        end_idx = len(all_dates) - (k - 1) * val_len
        start_idx = end_idx - val_len
        folds.append((start_idx, end_idx, all_dates[start_idx], all_dates[end_idx - 1]))

    sim_cfg = SimConfig(
        shelf_life_days=int(cfg["shelf_life_days"]["default"]),
        shortage_cost_cu=float(cfg["costs"]["shortage_cost_cu"]),
        excess_waste_cost_co=float(cfg["costs"]["excess_waste_cost_co"]),
        holding_cost_per_day=float(cfg["costs"]["holding_cost_per_day"]),
        review_period_days=int(cfg["review_period_days"]),
    )

    forecasters = [
        ("seasonal_naive_7d", "seasonal_naive", 7, 7),
        ("moving_avg_7d", "moving_average", 7, 7),
        ("moving_avg_14d", "moving_average", 14, 7),
    ]

    # Pre-group series arrays for speed
    series_groups = []
    for (store_id, product_id), g in sub_train.groupby(["store_id", "product_id"], sort=True):
        sales = g["sale_amount"].to_numpy(dtype=np.float64)
        oos = g["stock_hour6_22_cnt"].to_numpy(dtype=np.int32)
        if len(sales) == 90:
            series_groups.append((int(store_id), int(product_id), sales, oos))

    print(f"[Phase 2] Loaded {len(series_groups)} clean 90-day series (eval.parquet untouched).")
    print("[Phase 2] Validation folds:")
    for i, (s, e, d0, d1) in enumerate(folds, 1):
        print(f"  Fold {i}: idx [{s}, {e})  dates {d0} .. {d1}")

    # 1. Forecast evaluation across all 3 rolling folds (strictly causal 1-step-ahead)
    forecast_records: list[dict[str, object]] = []
    pred_cache: dict[tuple[str, int, int], np.ndarray] = {}
    for fname, method, window, season in forecasters:
        y_all_list, yhat_all_list, oos_all_list = [], [], []
        y_unc_list, yhat_unc_list = [], []

        for store_id, product_id, sales, oos in series_groups:
            preds = rolling_one_step_forecasts(
                sales, method=method, window=window, season=season, start_idx=folds[0][0]
            )
            pred_cache[(fname, store_id, product_id)] = preds

            for s, e, _, _ in folds:
                yt = sales[s:e]
                yp = preds[s:e]
                oo = oos[s:e]
                y_all_list.append(yt)
                yhat_all_list.append(yp)
                oos_all_list.append(oo)
                mask = oo == 0
                if mask.any():
                    y_unc_list.append(yt[mask])
                    yhat_unc_list.append(yp[mask])

        y_all = np.concatenate(y_all_list)
        yhat_all = np.concatenate(yhat_all_list)
        y_unc = np.concatenate(y_unc_list)
        yhat_unc = np.concatenate(yhat_unc_list)

        m_unc = compute_point_metrics(y_unc, yhat_unc)
        m_all = compute_point_metrics(y_all, yhat_all)
        forecast_records.append(
            {
                "model": fname,
                "eval_subset": "uncensored_days_only",
                **m_unc,
            }
        )
        forecast_records.append(
            {
                "model": fname,
                "eval_subset": "all_days_incl_censored",
                **m_all,
            }
        )

    fc_df = pd.DataFrame(forecast_records)
    fc_df.to_csv(AUDIT_DIR / "phase2_forecast_metrics.csv", index=False)

    # 2. Inventory simulation across the 3 rolling folds (using 7-day warm-up before each fold)
    # Compare pure point-forecast order-up-to (z=0.0) and normal ROP (z=0.674 for Cu/(Cu+Co)=0.75)
    # under calm, variable, and disrupted lead-time scenarios.
    # Deterministic RNG per (scenario, series) ensures common random numbers across policies!
    scenarios = cfg["lead_time_scenarios"]
    z_variants = [
        ("rop_z0", 0.0),
        ("rop_z0674_newsvendor_normal", 0.67448975),
    ]
    warmup_days = 7

    scen_seeds = {"calm": 0, "variable": 1000, "disrupted": 2000}
    inv_records: list[dict[str, object]] = []
    for scen_name, scen_cfg in scenarios.items():
        lt_vals = [int(v) for v in scen_cfg["values_days"]]
        lt_probs = [float(p) for p in scen_cfg["probabilities"]]
        scen_offset = scen_seeds.get(scen_name, 3000)

        # Pre-generate common random lead times per series & fold so comparisons are paired
        common_lts: dict[tuple[int, int, int], np.ndarray] = {}
        for fold_idx, (s, e, _, _) in enumerate(folds):
            w_start = s - warmup_days
            span = e - w_start
            for s_idx, (store_id, product_id, _, _) in enumerate(series_groups):
                rng = np.random.default_rng(100_000 * fold_idx + 17 * s_idx + scen_offset)
                common_lts[(fold_idx, store_id, product_id)] = sample_lead_times(
                    rng, span, lt_vals, lt_probs
                )

        for fname, _, _, _ in forecasters:
            for z_label, z_val in z_variants:
                tot_demand = 0.0
                tot_fulfilled = 0.0
                tot_shortage = 0.0
                tot_waste = 0.0
                tot_hold_units = 0.0
                tot_short_cost = 0.0
                tot_waste_cost = 0.0
                tot_hold_cost = 0.0
                tot_cost = 0.0
                oos_days = 0
                scored_days = 0

                for fold_idx, (s, e, _, _) in enumerate(folds):
                    w_start = s - warmup_days
                    for store_id, product_id, sales, _ in series_groups:
                        # Historical std computed strictly BEFORE w_start (causal)
                        hist_std = float(np.std(sales[:w_start], ddof=1)) if w_start > 2 else 0.0
                        preds_full = pred_cache[(fname, store_id, product_id)]
                        # For warm-up window, use causal simple rolling values
                        local_preds = preds_full[w_start:e].copy()
                        if np.isnan(local_preds).any():
                            fill_val = float(np.mean(sales[max(0, w_start - 7) : w_start]))
                            local_preds = np.where(np.isnan(local_preds), fill_val, local_preds)

                        policy = make_fixed_rop_policy(
                            daily_forecasts=local_preds,
                            daily_std=hist_std,
                            fixed_lead_time_days=1,
                            review_period_days=sim_cfg.review_period_days,
                            service_z=z_val,
                        )
                        init_level = max(0.0, float(local_preds[0]))
                        init_age = np.zeros(sim_cfg.shelf_life_days, dtype=np.float64)
                        init_age[0] = init_level

                        res = simulate_series(
                            demand=sales[w_start:e],
                            lead_times=common_lts[(fold_idx, store_id, product_id)],
                            policy_fn=policy,
                            config=sim_cfg,
                            initial_stock_by_age=init_age,
                            score_start_idx=warmup_days,
                        )
                        sm = res.summary
                        tot_demand += sm["total_demand"]
                        tot_fulfilled += sm["total_fulfilled"]
                        tot_shortage += sm["total_shortage"]
                        tot_waste += sm["total_waste"]
                        tot_hold_units += sm["total_ending_on_hand"]
                        tot_short_cost += sm["shortage_cost"]
                        tot_waste_cost += sm["waste_cost"]
                        tot_hold_cost += sm["holding_cost"]
                        tot_cost += sm["total_cost"]
                        scored_days += int(sm["n_scored_days"])
                        oos_days += int((res.daily.iloc[warmup_days:]["shortage"] > 1e-9).sum())

                inv_records.append(
                    {
                        "scenario": scen_name,
                        "forecaster": fname,
                        "policy": z_label,
                        "n_series_fold_days": scored_days,
                        "total_demand": round(tot_demand, 3),
                        "fill_rate": round(tot_fulfilled / tot_demand, 4) if tot_demand else 1.0,
                        "stockout_day_rate": round(oos_days / scored_days, 4) if scored_days else 0.0,
                        "waste_rate": round(tot_waste / tot_fulfilled, 4) if tot_fulfilled else 0.0,
                        "waste_units": round(tot_waste, 3),
                        "shortage_cost": round(tot_short_cost, 2),
                        "waste_cost": round(tot_waste_cost, 2),
                        "holding_cost": round(tot_hold_cost, 2),
                        "total_cost": round(tot_cost, 2),
                        "cost_per_unit_demand": round(tot_cost / tot_demand, 4) if tot_demand else 0.0,
                    }
                )

    inv_df = pd.DataFrame(inv_records)
    inv_df.to_csv(AUDIT_DIR / "phase2_inventory_metrics.csv", index=False)

    summary = {
        "n_series": len(series_groups),
        "n_folds": len(folds),
        "folds": [
            {"fold": i + 1, "start_idx": s, "end_idx": e, "date_start": d0, "date_end": d1}
            for i, (s, e, d0, d1) in enumerate(folds)
        ],
        "eval_split_touched": False,
        "sim_config": {
            "shelf_life_days": sim_cfg.shelf_life_days,
            "shortage_cost_cu": sim_cfg.shortage_cost_cu,
            "excess_waste_cost_co": sim_cfg.excess_waste_cost_co,
            "holding_cost_per_day": sim_cfg.holding_cost_per_day,
            "review_period_days": sim_cfg.review_period_days,
            "warmup_days": warmup_days,
        },
        "forecast_metrics": forecast_records,
        "inventory_metrics": inv_records,
    }
    (AUDIT_DIR / "phase2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Forecast Metrics (3 Rolling 7-Day Folds) ===")
    print(fc_df.to_string(index=False))
    print("\n=== Inventory Simulation Metrics (Normalized Cost Units) ===")
    print(inv_df[["scenario", "forecaster", "policy", "fill_rate", "stockout_day_rate", "waste_rate", "cost_per_unit_demand", "total_cost"]].to_string(index=False))
    print(f"\n[done] Saved Phase 2 results under {AUDIT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
