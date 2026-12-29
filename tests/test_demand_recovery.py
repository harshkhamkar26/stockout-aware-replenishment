"""Unit tests for P1 demand recovery invariants (floor preservation, zero change in-stock)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from replenishment.demand_recovery import IntradayProfileImputer


def _make_row(
    store_id: int,
    product_id: int,
    cat_id: int,
    dt: str,
    hs: list[float],
    st: list[int],
) -> dict[str, object]:
    return {
        "city_id": 0,
        "store_id": store_id,
        "management_group_id": 0,
        "first_category_id": cat_id,
        "second_category_id": 0,
        "third_category_id": 0,
        "product_id": product_id,
        "dt": dt,
        "sale_amount": float(sum(hs)),
        "hours_sale": np.array(hs, dtype=np.float64),
        "stock_hour6_22_cnt": int(sum(st[6:22])),
        "hours_stock_status": np.array(st, dtype=np.int32),
        "discount": 1.0,
        "holiday_flag": 0,
        "activity_flag": 0,
    }


def test_intraday_profile_recovers_exact_proportional_day() -> None:
    # Flat 10-hour profile (hours 8..17 = 0.2 each, total = 2.0)
    hs_full = [0.0] * 8 + [0.2] * 10 + [0.0] * 6
    st_full = [0] * 24
    train_df = pd.DataFrame(
        [_make_row(1, 10, 5, f"2024-04-0{d}", hs_full, st_full) for d in range(1, 6)]
    )
    imp = IntradayProfileImputer(series_shrink_k=0.0, prod_shrink_k=0.0, cat_shrink_k=0.0).fit(train_df)

    # Hide the second half (hours 13..17) on a 2x-demand day (observed 0.4 in hours 8..12)
    obs = [0.0] * 8 + [0.4] * 5 + [0.0] * 5 + [0.0] * 6
    st = [0] * 13 + [1] * 5 + [0] * 6
    rec = imp.impute_row(np.array(obs), np.array(st), 1, 10, 5)

    # In-stock hours untouched
    assert np.allclose(rec[:13], obs[:13])
    assert np.allclose(rec[18:], obs[18:])
    # Hidden hours recovered at 0.4 each -> daily total 4.0
    assert np.allclose(rec[13:18], 0.4, atol=1e-6)
    assert np.isclose(rec.sum(), 4.0, atol=1e-6)


def test_partial_hour_floor_is_never_erased() -> None:
    hs_full = [0.0] * 8 + [0.1] * 10 + [0.0] * 6
    train_df = pd.DataFrame(
        [_make_row(1, 10, 5, f"2024-04-0{d}", hs_full, [0] * 24) for d in range(1, 6)]
    )
    imp = IntradayProfileImputer().fit(train_df)

    # Hour 12 is marked OOS=1, yet recorded a real partial sale of 0.9 (> imputed level)
    obs = [0.0] * 8 + [0.05] * 4 + [0.9] + [0.0] * 5 + [0.0] * 6
    st = [0] * 12 + [1] * 6 + [0] * 6
    rec = imp.impute_row(np.array(obs), np.array(st), 1, 10, 5)

    assert np.all(rec >= np.array(obs))
    assert rec[12] == 0.9


def test_full_day_stockout_uses_daily_fallback() -> None:
    hs_full = [0.0] * 8 + [0.2] * 10 + [0.0] * 6
    train_df = pd.DataFrame(
        [_make_row(1, 10, 5, f"2024-04-0{d}", hs_full, [0] * 24) for d in range(1, 6)]
    )
    imp = IntradayProfileImputer(series_shrink_k=0.0, prod_shrink_k=0.0, cat_shrink_k=0.0).fit(train_df)

    rec = imp.impute_row(np.zeros(24), np.ones(24, dtype=np.int32), 1, 10, 5)
    assert np.isclose(rec.sum(), 2.0, atol=1e-6)
