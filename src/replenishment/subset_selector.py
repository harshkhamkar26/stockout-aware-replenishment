"""Reproducible stratified subset selection for fast, unbiased experimentation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_series_summary(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Aggregate daily rows to store-product series summary metrics."""
    work = train_df[
        [
            "city_id",
            "store_id",
            "management_group_id",
            "first_category_id",
            "second_category_id",
            "third_category_id",
            "product_id",
            "sale_amount",
            "stock_hour6_22_cnt",
            "discount",
            "activity_flag",
        ]
    ].copy()
    work["has_stockout_day"] = (work["stock_hour6_22_cnt"] > 0).astype(np.int8)
    work["is_zero_sale_day"] = (work["sale_amount"] == 0).astype(np.int8)
    work["is_discounted_day"] = (work["discount"] < 0.999).astype(np.int8)
    work["has_non_positive_discount"] = (work["discount"] <= 0.0).astype(np.int8)

    agg = (
        work.groupby(["store_id", "product_id"], as_index=False)
        .agg(
            city_id=("city_id", "first"),
            management_group_id=("management_group_id", "first"),
            first_category_id=("first_category_id", "first"),
            second_category_id=("second_category_id", "first"),
            third_category_id=("third_category_id", "first"),
            n_train_days=("sale_amount", "size"),
            mean_daily_sale=("sale_amount", "mean"),
            std_daily_sale=("sale_amount", "std"),
            total_sale=("sale_amount", "sum"),
            stockout_day_rate=("has_stockout_day", "mean"),
            mean_stockout_hours=("stock_hour6_22_cnt", "mean"),
            zero_sale_day_rate=("is_zero_sale_day", "mean"),
            discounted_day_rate=("is_discounted_day", "mean"),
            non_positive_discount_days=("has_non_positive_discount", "sum"),
            activity_day_rate=("activity_flag", "mean"),
        )
    )
    agg["std_daily_sale"] = agg["std_daily_sale"].fillna(0.0)
    agg["non_positive_discount_days"] = agg["non_positive_discount_days"].astype(int)

    if eval_df is not None:
        eval_work = eval_df[["store_id", "product_id", "discount"]].copy()
        eval_work["eval_non_pos_discount"] = (eval_work["discount"] <= 0.0).astype(np.int8)
        eval_counts = (
            eval_work.groupby(["store_id", "product_id"], as_index=False)
            .agg(
                n_eval_days=("discount", "size"),
                eval_non_positive_discount_days=("eval_non_pos_discount", "sum"),
            )
        )
        agg = agg.merge(eval_counts, on=["store_id", "product_id"], how="left")
        agg["n_eval_days"] = agg["n_eval_days"].fillna(0).astype(int)
        agg["eval_non_positive_discount_days"] = agg["eval_non_positive_discount_days"].fillna(0).astype(int)
    else:
        agg["n_eval_days"] = 0
        agg["eval_non_positive_discount_days"] = 0

    return agg


def select_stratified_subset(
    series_summary: pd.DataFrame,
    target_series: int = 400,
    min_days_present: int = 85,
    require_eval_split: bool = True,
    exclude_non_positive_discount_series: bool = True,
    volume_quantiles: tuple[float, float] = (0.33, 0.67),
    random_seed: int = 42,
) -> pd.DataFrame:
    """Select a reproducible subset stratified by volume tier and stockout-rate bucket.

    Intentionally keeps low-volume and heavy-stockout series so downstream evaluation
    does not suffer from survivorship bias toward easy, well-stocked items.
    Excludes sentinel/anomaly series with discount <= 0 when enabled.
    """
    eligible = series_summary[series_summary["n_train_days"] >= min_days_present].copy()
    if require_eval_split:
        eligible = eligible[eligible["n_eval_days"] > 0].copy()
    if exclude_non_positive_discount_series and "non_positive_discount_days" in eligible.columns:
        eval_bad = (
            eligible["eval_non_positive_discount_days"]
            if "eval_non_positive_discount_days" in eligible.columns
            else 0
        )
        eligible = eligible[(eligible["non_positive_discount_days"] == 0) & (eval_bad == 0)].copy()

    if len(eligible) <= target_series:
        eligible["volume_tier"] = "all"
        eligible["stockout_bucket"] = "all"
        return eligible.reset_index(drop=True)

    q_lo, q_hi = eligible["mean_daily_sale"].quantile(list(volume_quantiles)).to_list()
    eligible["volume_tier"] = pd.cut(
        eligible["mean_daily_sale"],
        bins=[-np.inf, q_lo, q_hi, np.inf],
        labels=["low_volume", "mid_volume", "high_volume"],
        include_lowest=True,
    ).astype(str)

    eligible["stockout_bucket"] = pd.cut(
        eligible["stockout_day_rate"],
        bins=[-np.inf, 0.05, 0.25, 1.01],
        labels=["low_censoring", "moderate_censoring", "heavy_censoring"],
        include_lowest=True,
    ).astype(str)

    eligible["stratum"] = eligible["volume_tier"] + "__" + eligible["stockout_bucket"]
    rng = np.random.default_rng(random_seed)

    # Balanced allocation across the 3x3 strata grid (capped at stratum availability),
    # then top up proportionally from remaining eligible rows if any stratum is small.
    strata = sorted(eligible["stratum"].unique())
    base_quota = target_series // len(strata)
    selected_indices: list[int] = []

    for s in strata:
        pool = eligible[eligible["stratum"] == s].index.to_numpy()
        take = min(len(pool), base_quota)
        chosen = rng.choice(pool, size=take, replace=False)
        selected_indices.extend(chosen.tolist())

    remaining_needed = target_series - len(selected_indices)
    if remaining_needed > 0:
        already = set(selected_indices)
        leftover = eligible.index[~eligible.index.isin(already)].to_numpy()
        extra = rng.choice(leftover, size=min(remaining_needed, len(leftover)), replace=False)
        selected_indices.extend(extra.tolist())

    subset = eligible.loc[selected_indices].sort_values(["store_id", "product_id"]).reset_index(drop=True)
    return subset
