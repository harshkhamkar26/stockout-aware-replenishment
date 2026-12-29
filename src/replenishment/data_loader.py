"""Data loading, schema checks, and leakage-guard utilities for FreshRetailNet."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

EXPECTED_COLUMNS: dict[str, str] = {
    "city_id": "int",
    "store_id": "int",
    "management_group_id": "int",
    "first_category_id": "int",
    "second_category_id": "int",
    "third_category_id": "int",
    "product_id": "int",
    "dt": "str",
    "sale_amount": "float",
    "hours_sale": "seq",
    "stock_hour6_22_cnt": "int",
    "hours_stock_status": "seq",
    "discount": "float",
    "holiday_flag": "int",
    "activity_flag": "int",
    "precpt": "float",
    "avg_temperature": "float",
    "avg_humidity": "float",
    "avg_wind_level": "float",
}

# Leakage classification of every dataset column at decision time t (end of day t-1 / start of day t).
# - "known_in_advance": safe to use for target day t if genuinely planned/known beforehand.
# - "historical_only": observed outcome; safe ONLY for dates <= t-1 (never t or future).
# - "weather_proxy_caution": observed weather in this dataset; do NOT feed future observed values
#   unless replaced by a forecast or explicitly flagged as an oracle benchmark.
# - "static_id": entity/hierarchy identifier.
LEAKAGE_CLASSIFICATION: dict[str, str] = {
    "city_id": "static_id",
    "store_id": "static_id",
    "management_group_id": "static_id",
    "first_category_id": "static_id",
    "second_category_id": "static_id",
    "third_category_id": "static_id",
    "product_id": "static_id",
    "dt": "static_id",
    "sale_amount": "historical_only",
    "hours_sale": "historical_only",
    "stock_hour6_22_cnt": "historical_only",
    "hours_stock_status": "historical_only",
    "discount": "known_in_advance_with_assumption",
    "holiday_flag": "known_in_advance",
    "activity_flag": "known_in_advance_with_assumption",
    "precpt": "weather_proxy_caution",
    "avg_temperature": "weather_proxy_caution",
    "avg_humidity": "weather_proxy_caution",
    "avg_wind_level": "weather_proxy_caution",
}

PRIMARY_KEY = ["store_id", "product_id", "dt"]


@dataclass
class ValidationReport:
    """Structured result of dataset validation checks."""

    passed: bool
    checks: dict[str, dict[str, object]]

    def to_dict(self) -> dict[str, object]:
        return {"passed": self.passed, "checks": self.checks}


def validate_dataframe(
    df: pd.DataFrame,
    sample_seq_rows: int = 50_000,
    sale_sum_tol: float = 1e-2,
) -> ValidationReport:
    """Run core schema, duplicate, domain, and censoring-consistency checks."""
    checks: dict[str, dict[str, object]] = {}

    # 1. Schema presence
    missing_cols = sorted(set(EXPECTED_COLUMNS) - set(df.columns))
    extra_cols = sorted(set(df.columns) - set(EXPECTED_COLUMNS))
    checks["schema"] = {
        "ok": len(missing_cols) == 0,
        "missing_columns": missing_cols,
        "extra_columns": extra_cols,
    }
    if missing_cols:
        return ValidationReport(passed=False, checks=checks)

    # 2. Missing values (scalar columns)
    null_counts = {c: int(df[c].isna().sum()) for c in df.columns}
    checks["nulls"] = {
        "ok": sum(null_counts.values()) == 0,
        "total_nulls": int(sum(null_counts.values())),
        "by_column": {k: v for k, v in null_counts.items() if v > 0},
    }

    # 3. Primary key uniqueness
    dup_count = int(df.duplicated(subset=PRIMARY_KEY).sum())
    checks["duplicates"] = {
        "ok": dup_count == 0,
        "duplicate_key_rows": dup_count,
    }

    # 4. Value ranges
    neg_sales = int((df["sale_amount"] < 0).sum())
    bad_stock_cnt = int(
        ((df["stock_hour6_22_cnt"] < 0) | (df["stock_hour6_22_cnt"] > 16)).sum()
    )
    bad_discount = int((df["discount"] <= 0).sum())
    checks["value_ranges"] = {
        "ok": neg_sales == 0 and bad_stock_cnt == 0 and bad_discount == 0,
        "negative_sale_amount_rows": neg_sales,
        "stock_hour6_22_cnt_outside_0_16": bad_stock_cnt,
        "non_positive_discount_rows": bad_discount,
        "discount_gt_1_rows": int((df["discount"] > 1.0001).sum()),
    }

    # 5. Hourly sequence integrity (sampled for speed on 4.5M rows)
    n_sample = min(len(df), sample_seq_rows)
    sample = df.iloc[:n_sample] if n_sample == len(df) else df.sample(n_sample, random_state=42)

    hs = np.vstack(sample["hours_sale"].to_numpy())
    st = np.vstack(sample["hours_stock_status"].to_numpy())

    seq_width_sale = hs.shape[1]
    seq_width_stock = st.shape[1]
    neg_hourly = int((hs < -1e-9).sum())
    invalid_status = int((~np.isin(st, [0, 1])).sum())
    stock_6_22_from_seq = st[:, 6:22].sum(axis=1)
    mismatch_cnt = int((stock_6_22_from_seq != sample["stock_hour6_22_cnt"].to_numpy()).sum())
    diff_sale = np.abs(hs.sum(axis=1) - sample["sale_amount"].to_numpy())
    sale_sum_mismatch = int((diff_sale > sale_sum_tol).sum())
    positive_sale_while_oos = int(((st == 1) & (hs > 0)).sum())

    checks["hourly_sequences"] = {
        "ok": (
            seq_width_sale == 24
            and seq_width_stock == 24
            and neg_hourly == 0
            and invalid_status == 0
            and mismatch_cnt == 0
        ),
        "sample_rows_checked": int(n_sample),
        "hours_sale_length": int(seq_width_sale),
        "hours_stock_status_length": int(seq_width_stock),
        "negative_hourly_sale_cells": neg_hourly,
        "invalid_stock_status_cells": invalid_status,
        "stock_hour6_22_cnt_mismatch_rows": mismatch_cnt,
        "sale_amount_vs_hourly_sum_gt_tol_rows": sale_sum_mismatch,
        "max_abs_sale_sum_diff": float(diff_sale.max()) if n_sample else 0.0,
        "positive_sale_while_stock_status_1_cells": positive_sale_while_oos,
        "positive_sale_while_oos_share_of_oos_cells": (
            float(positive_sale_while_oos / max(int((st == 1).sum()), 1))
        ),
    }

    # Overall pass checks structural validity (strictly excluding informational metrics
    # like discount > 1 or positive sales in partially stocked-out hours).
    passed = all(bool(c["ok"]) for c in checks.values())
    return ValidationReport(passed=passed, checks=checks)


def check_feature_leakage(feature_columns: Iterable[str], allow_weather_oracle: bool = False) -> list[str]:
    """Return any feature columns that are unsafe to pass as *future/target-day* covariates."""
    violations: list[str] = []
    for col in feature_columns:
        cls = LEAKAGE_CLASSIFICATION.get(col)
        if cls == "historical_only":
            violations.append(f"{col} (historical_only: cannot be used for target day or future)")
        elif cls == "weather_proxy_caution" and not allow_weather_oracle:
            violations.append(
                f"{col} (weather_proxy_caution: observed weather, not forecast; "
                "pass allow_weather_oracle=True only for labeled upper-bound benchmarks)"
            )
    return violations


def load_parquet(path: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Load a FreshRetailNet parquet file."""
    return pd.read_parquet(Path(path), columns=columns)
