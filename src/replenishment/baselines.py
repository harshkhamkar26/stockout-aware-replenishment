"""Causal baseline forecasting methods (no look-ahead leakage)."""

from __future__ import annotations

import numpy as np


def _safe_mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if len(values) > 0 else 0.0


def predict_moving_average(history: np.ndarray, window: int = 7) -> float:
    """One-step-ahead causal moving average over the last `window` observed days."""
    if window < 1:
        raise ValueError("window must be >= 1")
    arr = np.asarray(history, dtype=np.float64)
    if len(arr) == 0:
        return 0.0
    return max(0.0, _safe_mean(arr[-window:]))


def predict_seasonal_naive(history: np.ndarray, season: int = 7) -> float:
    """One-step-ahead causal weekly seasonal-naive forecast.

    Returns history[-season] if available, otherwise falls back to expanding mean.
    """
    if season < 1:
        raise ValueError("season must be >= 1")
    arr = np.asarray(history, dtype=np.float64)
    if len(arr) == 0:
        return 0.0
    if len(arr) >= season:
        return max(0.0, float(arr[-season]))
    return max(0.0, _safe_mean(arr))


def rolling_one_step_forecasts(
    series: np.ndarray,
    method: str,
    window: int = 7,
    season: int = 7,
    start_idx: int = 0,
) -> np.ndarray:
    """Generate strictly causal 1-step-ahead forecasts aligned with target index t.

    Entry `out[t]` depends ONLY on `series[:t]` (never `series[t]` or later).
    """
    arr = np.asarray(series, dtype=np.float64)
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)

    for t in range(start_idx, n):
        hist = arr[:t]
        if method == "moving_average":
            out[t] = predict_moving_average(hist, window=window)
        elif method == "seasonal_naive":
            out[t] = predict_seasonal_naive(hist, season=season)
        else:
            raise ValueError(f"Unknown baseline method: {method!r}")
    return out


def rolling_horizon_forecasts(
    history: np.ndarray,
    horizon: int,
    method: str,
    window: int = 7,
    season: int = 7,
) -> np.ndarray:
    """Generate strictly causal h-step-ahead forecasts for h = 1..horizon.

    Strictly uses `history` only (no recursive contamination from future actuals).
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    arr = np.asarray(history, dtype=np.float64)
    if len(arr) == 0:
        return np.zeros(horizon, dtype=np.float64)

    preds = np.zeros(horizon, dtype=np.float64)
    if method == "moving_average":
        level = predict_moving_average(arr, window=window)
        preds[:] = level
    elif method == "seasonal_naive":
        for h in range(1, horizon + 1):
            idx = len(arr) - season + ((h - 1) % season)
            if 0 <= idx < len(arr):
                preds[h - 1] = max(0.0, float(arr[idx]))
            else:
                preds[h - 1] = max(0.0, _safe_mean(arr))
    else:
        raise ValueError(f"Unknown baseline method: {method!r}")
    return preds
