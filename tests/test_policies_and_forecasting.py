"""Unit tests for causal daily features, quantile monotonicity, and joint MC pooling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from replenishment.forecasting import build_daily_features, enforce_quantile_monotonicity
from replenishment.policies import compute_joint_order_up_to


def test_build_daily_features_is_strictly_causal() -> None:
    rows = []
    for d in range(10):
        rows.append(
            {
                "city_id": 0,
                "store_id": 1,
                "first_category_id": 2,
                "second_category_id": 3,
                "product_id": 10,
                "dt": f"2024-04-{d + 1:02d}",
                "holiday_flag": 0,
                "activity_flag": 0,
                "discount": 1.0,
                "stock_hour6_22_cnt": 0,
                "sale_amount": float(d + 1),
            }
        )
    df_a = pd.DataFrame(rows)
    df_b = df_a.copy()
    # Mutate day 7 (2024-04-08) and future
    df_b.loc[7:, "sale_amount"] = 999.0
    df_b.loc[7:, "stock_hour6_22_cnt"] = 16

    fa = build_daily_features(df_a, "sale_amount")
    fb = build_daily_features(df_b, "sale_amount")

    causal_cols = ["lag_1", "lag_7", "roll_mean_7", "roll_std_7", "censored_rate_7"]
    for col in causal_cols:
        assert np.isclose(fa.loc[7, col], fb.loc[7, col])
    assert fa.loc[7, "lag_1"] == 7.0


def test_enforce_quantile_monotonicity_fixes_crossing() -> None:
    crossed = np.array([[-0.5, 2.0, 1.0, 3.0, 2.5]])
    fixed = enforce_quantile_monotonicity(crossed)
    assert np.all(np.diff(fixed, axis=1) >= 0.0)
    assert np.all(fixed >= 0.0)


def test_joint_mc_does_not_add_daily_quantiles() -> None:
    # Symmetric wide daily distribution; fixed L=3, R=1 -> cover = 4 days
    # Adding 4x q90 would greatly exceed the true q90 of the sum of 4 i.i.d. days!
    q_probs = np.array([0.10, 0.25, 0.50, 0.75, 0.90])
    q_vals = np.array([0.2, 0.6, 1.0, 1.4, 1.8])
    naive_sum_q90 = 4 * 1.8  # 7.2
    mc_q90 = compute_joint_order_up_to(
        q_probs=q_probs,
        q_vals=q_vals,
        lead_time_values=np.array([3]),
        lead_time_probs=np.array([1.0]),
        review_period_days=1,
        target_quantile=0.90,
        n_sims=2000,
        seed=42,
    )
    # True 4-day sum has mean 4.0 and much tighter relative spread than 4*1.8=7.2
    assert 4.0 < mc_q90 < naive_sum_q90 - 1.0


def test_joint_mc_increases_with_lead_time_variability() -> None:
    q_probs = np.array([0.10, 0.25, 0.50, 0.75, 0.90])
    q_vals = np.array([0.5, 0.8, 1.0, 1.2, 1.5])
    s_calm = compute_joint_order_up_to(
        q_probs, q_vals, np.array([1]), np.array([1.0]), 1, 0.75, n_sims=1000, seed=7
    )
    s_disrupted = compute_joint_order_up_to(
        q_probs,
        q_vals,
        np.array([1, 2, 3, 5, 7]),
        np.array([0.30, 0.25, 0.20, 0.15, 0.10]),
        1,
        0.75,
        n_sims=1000,
        seed=7,
    )
    assert s_disrupted > s_calm
