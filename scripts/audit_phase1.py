"""Phase 1 data audit script for FreshRetailNet-50K (and LT eval metadata sample).

Produces:
- data/audits/phase1_audit_summary.json
- data/audits/subset_series_ids.csv
- data/processed/frn50k_subset_train.parquet
- data/processed/frn50k_subset_eval.parquet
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

from replenishment.data_loader import load_parquet, validate_dataframe
from replenishment.subset_selector import compute_series_summary, select_stratified_subset

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
AUDIT_DIR = ROOT / "data" / "audits"
CONFIG_PATH = ROOT / "configs" / "assumptions.yaml"


def summarize_split(df: pd.DataFrame, sample_seq_rows: int = 50_000) -> dict[str, object]:
    """Compute core descriptive stats for one split."""
    n_rows = int(len(df))
    n_series = int(df.groupby(["store_id", "product_id"]).ngroups)
    dt_min = str(df["dt"].min())
    dt_max = str(df["dt"].max())
    n_dates = int(df["dt"].nunique())

    sale = df["sale_amount"]
    stock_cnt = df["stock_hour6_22_cnt"]

    # Hourly stockout profile on sample
    n_sample = min(n_rows, sample_seq_rows)
    sample = df.iloc[:n_sample] if n_sample == n_rows else df.sample(n_sample, random_state=42)
    hs = np.vstack(sample["hours_sale"].to_numpy())
    st = np.vstack(sample["hours_stock_status"].to_numpy())

    hourly_oos_rate = [round(float(x), 4) for x in st.mean(axis=0)]
    in_stock_mask = st == 0
    hourly_mean_sale_instock = [
        round(float(hs[in_stock_mask[:, h], h].mean()) if in_stock_mask[:, h].any() else 0.0, 5)
        for h in range(24)
    ]

    # Smallest nonzero sale_amount to inspect global scaling coefficient / granularity
    pos_sales = sale[sale > 0]
    min_pos_sale = float(pos_sales.min()) if len(pos_sales) else 0.0
    sample_pos_vals = sorted(float(x) for x in np.unique(np.round(pos_sales.to_numpy()[:100_000], 6))[:15])

    return {
        "n_rows": n_rows,
        "n_series": n_series,
        "n_cities": int(df["city_id"].nunique()),
        "n_stores": int(df["store_id"].nunique()),
        "n_management_groups": int(df["management_group_id"].nunique()),
        "n_first_categories": int(df["first_category_id"].nunique()),
        "n_second_categories": int(df["second_category_id"].nunique()),
        "n_third_categories": int(df["third_category_id"].nunique()),
        "n_products": int(df["product_id"].nunique()),
        "date_min": dt_min,
        "date_max": dt_max,
        "n_unique_dates": n_dates,
        "sale_amount": {
            "min": float(sale.min()),
            "p10": float(sale.quantile(0.10)),
            "median": float(sale.median()),
            "mean": float(sale.mean()),
            "p90": float(sale.quantile(0.90)),
            "p99": float(sale.quantile(0.99)),
            "max": float(sale.max()),
            "zero_share": float((sale == 0).mean()),
            "min_positive": min_pos_sale,
            "smallest_unique_positives_sample": sample_pos_vals,
        },
        "stockouts": {
            "any_stockout_day_share_6_22": float((stock_cnt > 0).mean()),
            "full_stockout_day_share_6_22": float((stock_cnt == 16).mean()),
            "mean_stock_hour6_22_cnt": float(stock_cnt.mean()),
            "hourly_cell_oos_rate_0_23": float(st.mean()),
            "hourly_cell_oos_rate_6_22": float(st[:, 6:22].mean()),
            "hourly_oos_rate_by_hour": hourly_oos_rate,
            "hourly_mean_sale_instock_by_hour": hourly_mean_sale_instock,
        },
        "covariates": {
            "discount_lt_1_share": float((df["discount"] < 0.999).mean()),
            "discount_min": float(df["discount"].min()),
            "discount_median": float(df["discount"].median()),
            "discount_max": float(df["discount"].max()),
            "holiday_flag_share": float(df["holiday_flag"].mean()),
            "activity_flag_share": float(df["activity_flag"].mean()),
            "precpt_gt_0_share": float((df["precpt"] > 0).mean()),
            "temp_min_mean_max": [
                round(float(df["avg_temperature"].min()), 2),
                round(float(df["avg_temperature"].mean()), 2),
                round(float(df["avg_temperature"].max()), 2),
            ],
        },
    }


def main() -> int:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    sub_cfg = cfg["subset_selection"]

    train_path = RAW_DIR / "frn50k" / "train.parquet"
    eval_path = RAW_DIR / "frn50k" / "eval.parquet"
    lt_eval_path = RAW_DIR / "frnlt" / "eval.parquet"

    print("[1/5] Loading FreshRetailNet-50K train and eval parquet files...")
    train_df = load_parquet(train_path)
    eval_df = load_parquet(eval_path)

    print("[2/5] Running validation checks...")
    train_val = validate_dataframe(train_df, sample_seq_rows=50_000)
    eval_val = validate_dataframe(eval_df, sample_seq_rows=50_000)

    print("[3/5] Computing descriptive statistics...")
    train_stats = summarize_split(train_df, sample_seq_rows=50_000)
    eval_stats = summarize_split(eval_df, sample_seq_rows=50_000)

    # Check overlap and exact temporal separation
    train_keys = set(zip(train_df["store_id"].to_numpy(), train_df["product_id"].to_numpy()))
    eval_keys = set(zip(eval_df["store_id"].to_numpy(), eval_df["product_id"].to_numpy()))
    overlap_series = len(train_keys & eval_keys)
    temporal_gap_ok = str(train_df["dt"].max()) < str(eval_df["dt"].min())

    # Inspect FreshRetailNet-50K fully in-stock days (critical for avoiding circular testing)
    series_summary = compute_series_summary(train_df, eval_df)
    all_instock_7d_windows = int((series_summary["stockout_day_rate"] == 0.0).sum())

    # Also inspect LT eval sample if available
    lt_eval_info: dict[str, object] | None = None
    if lt_eval_path.exists():
        print("[3b/5] Inspecting FreshRetailNet-LT eval metadata sample...")
        lt_eval_df = load_parquet(lt_eval_path)
        lt_val = validate_dataframe(lt_eval_df, sample_seq_rows=20_000)
        lt_stats = summarize_split(lt_eval_df, sample_seq_rows=20_000)
        lt_eval_info = {"validation": lt_val.to_dict(), "summary": lt_stats}

    print("[4/5] Selecting reproducible stratified subset...")
    subset_ids = select_stratified_subset(
        series_summary,
        target_series=int(sub_cfg["target_series"]),
        min_days_present=int(sub_cfg["min_days_present"]),
        require_eval_split=bool(sub_cfg["require_eval_split"]),
        exclude_non_positive_discount_series=bool(
            sub_cfg.get("exclude_non_positive_discount_series", True)
        ),
        volume_quantiles=tuple(sub_cfg["volume_quantiles"]),
        random_seed=int(sub_cfg["random_seed"]),
    )
    subset_csv = AUDIT_DIR / "subset_series_ids.csv"
    subset_ids.to_csv(subset_csv, index=False)

    # Filter and save subset parquet files for fast Phases 2-4 iteration
    key_df = subset_ids[["store_id", "product_id"]].copy()
    sub_train = train_df.merge(key_df, on=["store_id", "product_id"], how="inner").sort_values(
        ["store_id", "product_id", "dt"]
    )
    sub_eval = eval_df.merge(key_df, on=["store_id", "product_id"], how="inner").sort_values(
        ["store_id", "product_id", "dt"]
    )
    sub_train.to_parquet(PROCESSED_DIR / "frn50k_subset_train.parquet", index=False)
    sub_eval.to_parquet(PROCESSED_DIR / "frn50k_subset_eval.parquet", index=False)

    # Breakdown of subset strata and fully-in-stock day share
    strata_counts = subset_ids["stratum"].value_counts().sort_index().to_dict()
    subset_summary = {
        "n_series": int(len(subset_ids)),
        "n_train_rows": int(len(sub_train)),
        "n_eval_rows": int(len(sub_eval)),
        "n_stores": int(subset_ids["store_id"].nunique()),
        "n_products": int(subset_ids["product_id"].nunique()),
        "n_first_categories": int(subset_ids["first_category_id"].nunique()),
        "strata_counts": {str(k): int(v) for k, v in strata_counts.items()},
        "train_any_stockout_day_share": float((sub_train["stock_hour6_22_cnt"] > 0).mean()),
        "eval_any_stockout_day_share": float((sub_eval["stock_hour6_22_cnt"] > 0).mean()),
        "train_fully_instock_day_share": float((sub_train["stock_hour6_22_cnt"] == 0).mean()),
        "eval_fully_instock_day_share": float((sub_eval["stock_hour6_22_cnt"] == 0).mean()),
        "train_mean_daily_sale": float(sub_train["sale_amount"].mean()),
        "train_zero_sale_day_share": float((sub_train["sale_amount"] == 0).mean()),
    }

    report = {
        "frn50k": {
            "temporal_separation_ok": bool(temporal_gap_ok),
            "series_overlap_train_eval": int(overlap_series),
            "series_with_zero_stockouts_in_train": all_instock_7d_windows,
            "train_days_per_series_min_med_max": [
                int(series_summary["n_train_days"].min()),
                int(series_summary["n_train_days"].median()),
                int(series_summary["n_train_days"].max()),
            ],
            "stockout_day_rate_quantiles": {
                str(q): round(float(series_summary["stockout_day_rate"].quantile(q)), 4)
                for q in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
            },
            "mean_daily_sale_quantiles": {
                str(q): round(float(series_summary["mean_daily_sale"].quantile(q)), 4)
                for q in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
            },
            "train_validation": train_val.to_dict(),
            "eval_validation": eval_val.to_dict(),
            "train_summary": train_stats,
            "eval_summary": eval_stats,
            "subset_summary": subset_summary,
        },
        "frnlt_eval_sample": lt_eval_info,
    }

    out_json = AUDIT_DIR / "phase1_audit_summary.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("[5/5] Audit complete.")
    print(f"  JSON summary: {out_json}")
    print(f"  Subset IDs:   {subset_csv} ({len(subset_ids)} series)")
    print(f"  Subset train: {len(sub_train):,} rows | eval: {len(sub_eval):,} rows")
    print(f"  Train valid:  {train_val.passed} | Eval valid: {eval_val.passed} | Temporal gap OK: {temporal_gap_ok}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
