"""Unit tests for FreshRetailNet validation and leakage checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from replenishment.data_loader import check_feature_leakage, validate_dataframe


def _make_valid_row(
    store_id: int = 1,
    product_id: int = 10,
    dt: str = "2024-03-28",
    hourly_sale: list[float] | None = None,
    hourly_status: list[int] | None = None,
) -> dict[str, object]:
    hs = hourly_sale if hourly_sale is not None else [0.1] * 24
    st = hourly_status if hourly_status is not None else [0] * 24
    return {
        "city_id": 0,
        "store_id": store_id,
        "management_group_id": 1,
        "first_category_id": 2,
        "second_category_id": 3,
        "third_category_id": 4,
        "product_id": product_id,
        "dt": dt,
        "sale_amount": float(sum(hs)),
        "hours_sale": np.array(hs, dtype=np.float64),
        "stock_hour6_22_cnt": int(sum(st[6:22])),
        "hours_stock_status": np.array(st, dtype=np.int32),
        "discount": 0.9,
        "holiday_flag": 0,
        "activity_flag": 1,
        "precpt": 0.0,
        "avg_temperature": 18.5,
        "avg_humidity": 60.0,
        "avg_wind_level": 2.0,
    }


def test_validate_dataframe_passes_clean_data() -> None:
    df = pd.DataFrame([_make_valid_row(dt="2024-03-28"), _make_valid_row(dt="2024-03-29")])
    report = validate_dataframe(df, sample_seq_rows=10)
    assert report.passed is True
    assert report.checks["duplicates"]["duplicate_key_rows"] == 0
    assert report.checks["hourly_sequences"]["stock_hour6_22_cnt_mismatch_rows"] == 0


def test_validate_dataframe_catches_duplicates_and_mismatch() -> None:
    bad = _make_valid_row(dt="2024-03-28", hourly_status=[0] * 6 + [1] * 4 + [0] * 14)
    bad["stock_hour6_22_cnt"] = 0  # inconsistent with hours_stock_status[6:22]
    df = pd.DataFrame([bad, bad])
    report = validate_dataframe(df, sample_seq_rows=10)
    assert report.passed is False
    assert report.checks["duplicates"]["ok"] is False
    assert report.checks["hourly_sequences"]["ok"] is False


def test_check_feature_leakage_blocks_historical_and_weather() -> None:
    violations = check_feature_leakage(
        ["sale_amount", "hours_stock_status", "avg_temperature", "holiday_flag", "discount"]
    )
    assert any("sale_amount" in v for v in violations)
    assert any("hours_stock_status" in v for v in violations)
    assert any("avg_temperature" in v for v in violations)
    assert not any("holiday_flag" in v for v in violations)
    assert not any("discount" in v for v in violations)

    oracle_violations = check_feature_leakage(["avg_temperature"], allow_weather_oracle=True)
    assert oracle_violations == []
