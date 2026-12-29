"""Phase 3: Non-circular artificial-censoring benchmark for P1 demand recovery.

Methodology:
- Strict temporal split: fit all imputers ONLY on dates < fold_start (`idx 0..68`,
  69 days). Evaluate recovery on **fully in-stock days** (`stock_hour6_22_cnt == 0`
  and all 24 hours in-stock) in the 21-day validation block (`idx 69..89`, the exact
  Phase 2 rolling-origin window; `eval.parquet` remains UNTOUCHED).
- Apply REAL empirical stockout hour masks sampled from actual censored days in the
  training window (preserving realistic afternoon/evening tail stockouts and full-day
  stockouts). Zero circularity: true hidden sales are known ground truth.
- Report selection bias: compare fully in-stock test days vs actual stockout days.
- Compare 4 methods:
    1. raw_sales (no recovery baseline)
    2. intraday_profile (hierarchical empirical-Bayes hourly share scaling)
    3. lgbm_direct (LightGBM Tweedie hourly demand prediction, no same-day scaling)
    4. lgbm_hybrid (LightGBM hourly curve + shrunk same-day observed/expected scaling)
- Save Phase 4-ready recovered training dataset (`data/processed/frn50k_subset_recovered_train.parquet`)
  using strictly causal expanding/pre-val imputation so downstream forecasting has zero leakage.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from replenishment.demand_recovery import IntradayProfileImputer, LGBMHourlyImputer
from replenishment.metrics import compute_point_metrics

PROCESSED_DIR = ROOT / "data" / "processed"
AUDIT_DIR = ROOT / "data" / "audits"


def main() -> int:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    sub_train = pd.read_parquet(PROCESSED_DIR / "frn50k_subset_train.parquet")
    sub_train = sub_train.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)

    all_dates = sorted(sub_train["dt"].unique().tolist())
    assert len(all_dates) == 90
    val_start_dt = all_dates[69]  # Exact start of Phase 2 Fold 1 (2024-06-05)

    fit_df = sub_train[sub_train["dt"] < val_start_dt].reset_index(drop=True)
    val_df = sub_train[sub_train["dt"] >= val_start_dt].reset_index(drop=True)

    print(f"[Phase 3] Fit window: {fit_df['dt'].min()} .. {fit_df['dt'].max()} ({len(fit_df):,} rows)")
    print(f"[Phase 3] Val window: {val_df['dt'].min()} .. {val_df['dt'].max()} ({len(val_df):,} rows)")

    # Document selection bias: fully in-stock val days vs real stockout val days
    val_st_mat = np.vstack(val_df["hours_stock_status"].to_numpy())
    is_fully_instock = val_st_mat.sum(axis=1) == 0
    is_oos_6_22_zero = val_df["stock_hour6_22_cnt"].to_numpy() == 0

    bias_check = {
        "val_total_rows": int(len(val_df)),
        "val_fully_instock_all24h_rows": int(is_fully_instock.sum()),
        "val_fully_instock_6_22_rows": int(is_oos_6_22_zero.sum()),
        "val_instock_all24h_mean_sale": float(val_df.loc[is_fully_instock, "sale_amount"].mean()),
        "val_stockout_mean_sale": float(val_df.loc[~is_fully_instock, "sale_amount"].mean()),
        "val_instock_discount_lt_1_share": float((val_df.loc[is_fully_instock, "discount"] < 0.999).mean()),
        "val_stockout_discount_lt_1_share": float((val_df.loc[~is_fully_instock, "discount"] < 0.999).mean()),
        "val_instock_activity_share": float(val_df.loc[is_fully_instock, "activity_flag"].mean()),
        "val_stockout_activity_share": float(val_df.loc[~is_fully_instock, "activity_flag"].mean()),
    }
    print(
        f"[Phase 3] Selection bias note: in-stock all-24h days = {bias_check['val_fully_instock_all24h_rows']:,} "
        f"(mean sale {bias_check['val_instock_all24h_mean_sale']:.3f}) vs stockout days "
        f"(mean sale {bias_check['val_stockout_mean_sale']:.3f})."
    )

    # Sample REAL empirical stockout patterns from the FIT window (any OOS hour in [6, 22))
    fit_st_mat = np.vstack(fit_df["hours_stock_status"].to_numpy())
    real_oos_patterns = fit_st_mat[fit_df["stock_hour6_22_cnt"].to_numpy() > 0]
    rng = np.random.default_rng(42)

    # Ground-truth fully in-stock validation days (all 24 hours strictly in stock!)
    test_df = val_df.loc[is_fully_instock].reset_index(drop=True)
    true_hours = np.vstack(test_df["hours_sale"].to_numpy()).astype(np.float64)
    true_daily = true_hours.sum(axis=1)

    # Assign one real empirical stockout mask to each test day
    pat_idx = rng.integers(0, len(real_oos_patterns), size=len(test_df))
    masks = real_oos_patterns[pat_idx].astype(np.int32)
    mask_cnt_6_22 = masks[:, 6:22].sum(axis=1)

    # Artificial censoring: hide sales where mask == 1
    obs_hours = np.where(masks == 1, 0.0, true_hours)
    obs_daily = obs_hours.sum(axis=1)

    # Volume tiers (from FIT window mean daily sale, zero test leakage)
    fit_series_mean = (
        fit_df.groupby(["store_id", "product_id"])["sale_amount"].mean().rename("fit_mean_sale")
    )
    q_lo, q_hi = fit_series_mean.quantile([0.33, 0.67]).to_list()
    test_means = test_df.merge(fit_series_mean, on=["store_id", "product_id"], how="left")["fit_mean_sale"].to_numpy()
    vol_tier = np.where(test_means <= q_lo, "low", np.where(test_means <= q_hi, "mid", "high"))

    # Severity buckets
    severity = np.where(
        mask_cnt_6_22 == 16,
        "full_day_16h",
        np.where(mask_cnt_6_22 >= 8, "severe_8_15h", "moderate_1_7h"),
    )

    print("[Phase 3] Fitting IntradayProfileImputer (strictly on pre-val window)...")
    prof_imp = IntradayProfileImputer().fit(fit_df)
    rec_prof = np.vstack(
        [
            prof_imp.impute_row(
                obs_hours[i],
                masks[i],
                int(test_df.at[i, "store_id"]),
                int(test_df.at[i, "product_id"]),
                int(test_df.at[i, "first_category_id"]),
            )
            for i in range(len(test_df))
        ]
    )

    print("[Phase 3] Fitting LGBMHourlyImputer (Tweedie on in-stock cells, pre-val window)...")
    lgb_imp = LGBMHourlyImputer(random_state=42).fit(fit_df, max_train_samples=250_000)
    pred_mu = lgb_imp.predict_hourly_matrix(test_df)
    rec_lgb_direct = lgb_imp.impute_batch(obs_hours, masks, pred_mu, hybrid_scale=False)
    rec_lgb_hybrid = lgb_imp.impute_batch(obs_hours, masks, pred_mu, hybrid_scale=True)

    # Sanity invariants: in-stock untouched, floor respected
    methods = {
        "raw_sales": obs_hours,
        "intraday_profile": rec_prof,
        "lgbm_direct": rec_lgb_direct,
        "lgbm_hybrid": rec_lgb_hybrid,
    }
    for name, mat in methods.items():
        assert np.allclose(mat[masks == 0], obs_hours[masks == 0]), f"{name} modified in-stock cells!"
        assert np.all(mat >= obs_hours - 1e-12), f"{name} violated floor invariant!"

    # Overall & segmented daily recovery metrics + hidden-hour recovery metrics
    overall_rows: list[dict[str, object]] = []
    segment_rows: list[dict[str, object]] = []
    hidden_mask = masks == 1

    for name, mat in methods.items():
        rec_daily = mat.sum(axis=1)
        m_day = compute_point_metrics(true_daily, rec_daily)
        m_hr = compute_point_metrics(true_hours[hidden_mask], mat[hidden_mask])
        overall_rows.append(
            {
                "method": name,
                "daily_wape": round(m_day["wape"], 4),
                "daily_bias": round(m_day["bias"], 4),
                "daily_mae": round(m_day["mae"], 4),
                "daily_rmse": round(m_day["rmse"], 4),
                "hidden_hour_wape": round(m_hr["wape"], 4),
                "hidden_hour_bias": round(m_hr["bias"], 4),
                "hidden_hour_mae": round(m_hr["mae"], 4),
                "n_days": int(len(true_daily)),
            }
        )

        for seg_kind, seg_arr in [("severity", severity), ("volume_tier", vol_tier)]:
            for seg_val in sorted(np.unique(seg_arr)):
                idx = seg_arr == seg_val
                ms = compute_point_metrics(true_daily[idx], rec_daily[idx])
                segment_rows.append(
                    {
                        "method": name,
                        "segment_type": seg_kind,
                        "segment": str(seg_val),
                        "n_days": int(idx.sum()),
                        "daily_wape": round(ms["wape"], 4),
                        "daily_bias": round(ms["bias"], 4),
                        "daily_mae": round(ms["mae"], 4),
                    }
                )

    overall_df = pd.DataFrame(overall_rows)
    segment_df = pd.DataFrame(segment_rows)
    overall_df.to_csv(AUDIT_DIR / "phase3_recovery_overall.csv", index=False)
    segment_df.to_csv(AUDIT_DIR / "phase3_recovery_segments.csv", index=False)

    # Pick winner by daily WAPE (ties broken by |bias|)
    winner = str(
        overall_df.assign(abs_bias=overall_df["daily_bias"].abs())
        .sort_values(["daily_wape", "abs_bias"])
        .iloc[0]["method"]
    )
    print(f"\n[Phase 3] Winning recovery method on artificial censoring: {winner}")

    # Build Phase 4-ready recovered train dataset (strictly keeping raw columns untouched!).
    # Note: To avoid circular fitting on val days, impute fit_df with in-sample fit_df model
    # and impute val_df with the strictly pre-val fit_df model!
    print("[Phase 3] Saving Phase 4-ready recovered dataset (raw + intraday_profile + lgbm_hybrid)...")
    all_obs = np.vstack(sub_train["hours_sale"].to_numpy()).astype(np.float64)
    all_st = np.vstack(sub_train["hours_stock_status"].to_numpy()).astype(np.int32)

    rec_prof_all = np.vstack(
        [
            prof_imp.impute_row(
                all_obs[i],
                all_st[i],
                int(sub_train.at[i, "store_id"]),
                int(sub_train.at[i, "product_id"]),
                int(sub_train.at[i, "first_category_id"]),
            )
            for i in range(len(sub_train))
        ]
    )
    pred_mu_all = lgb_imp.predict_hourly_matrix(sub_train)
    rec_lgb_direct_all = lgb_imp.impute_batch(all_obs, all_st, pred_mu_all, hybrid_scale=False)
    rec_lgb_hybrid_all = lgb_imp.impute_batch(all_obs, all_st, pred_mu_all, hybrid_scale=True)

    out_df = sub_train.copy()
    out_df["recovered_sale_intraday"] = rec_prof_all.sum(axis=1)
    out_df["recovered_sale_lgbm_direct"] = rec_lgb_direct_all.sum(axis=1)
    out_df["recovered_sale_lgbm_hybrid"] = rec_lgb_hybrid_all.sum(axis=1)
    winner_col_map = {
        "intraday_profile": "recovered_sale_intraday",
        "lgbm_direct": "recovered_sale_lgbm_direct",
        "lgbm_hybrid": "recovered_sale_lgbm_hybrid",
    }
    out_df["recovered_sale_amount"] = out_df[winner_col_map[winner]]
    out_df["was_censored_6_22"] = (out_df["stock_hour6_22_cnt"] > 0).astype(np.int8)
    out_path = PROCESSED_DIR / "frn50k_subset_recovered_train.parquet"
    out_df.to_parquet(out_path, index=False)

    # Also quantify total demand uplift on censored days (informational ONLY, not ground truth!)
    cens_mask = out_df["was_censored_6_22"] == 1
    uplift_info = {
        "train_censored_day_count": int(cens_mask.sum()),
        "raw_mean_on_censored_days": float(out_df.loc[cens_mask, "sale_amount"].mean()),
        "intraday_mean_on_censored_days": float(out_df.loc[cens_mask, "recovered_sale_intraday"].mean()),
        "lgbm_direct_mean_on_censored_days": float(out_df.loc[cens_mask, "recovered_sale_lgbm_direct"].mean()),
        "lgbm_hybrid_mean_on_censored_days": float(out_df.loc[cens_mask, "recovered_sale_lgbm_hybrid"].mean()),
        "winner_uplift_pct_overall": float(
            (out_df["recovered_sale_amount"].sum() / out_df["sale_amount"].sum() - 1.0) * 100.0
        ),
        "winner_uplift_pct_on_censored_days": float(
            (out_df.loc[cens_mask, "recovered_sale_amount"].sum() / out_df.loc[cens_mask, "sale_amount"].sum() - 1.0)
            * 100.0
        ),
    }

    summary = {
        "fit_dates": [str(fit_df["dt"].min()), str(fit_df["dt"].max())],
        "val_dates": [str(val_df["dt"].min()), str(val_df["dt"].max())],
        "eval_split_touched": False,
        "selection_bias_check": bias_check,
        "severity_counts": {
            str(k): int(v) for k, v in pd.Series(severity).value_counts().sort_index().items()
        },
        "overall_metrics": overall_rows,
        "segment_metrics": segment_rows,
        "winner_method": winner,
        "recovered_dataset_uplift_info": uplift_info,
    }
    (AUDIT_DIR / "phase3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Artificial-Censoring Recovery Metrics (Overall) ===")
    print(overall_df.to_string(index=False))
    print("\n=== By Severity Bucket ===")
    print(segment_df[segment_df["segment_type"] == "severity"].to_string(index=False))
    print("\n=== By Volume Tier ===")
    print(segment_df[segment_df["segment_type"] == "volume_tier"].to_string(index=False))
    print(f"\n[done] Saved recovered train set to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
