"""Forecast evaluation metrics (point and quantile/probabilistic)."""

from __future__ import annotations

import numpy as np


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error: sum(|y - yhat|) / sum(|y|)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    denom = float(np.sum(np.abs(yt)))
    if denom == 0.0:
        return 0.0 if float(np.sum(np.abs(yp - yt))) == 0.0 else float("nan")
    return float(np.sum(np.abs(yt - yp)) / denom)


def forecast_bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Signed normalized bias: sum(yhat - y) / sum(|y|). Negative = under-forecast."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    denom = float(np.sum(np.abs(yt)))
    if denom == 0.0:
        return 0.0 if float(np.sum(yp - yt)) == 0.0 else float("nan")
    return float(np.sum(yp - yt) / denom)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(yt - yp))) if len(yt) else float("nan")


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((yt - yp) ** 2))) if len(yt) else float("nan")


def pinball_loss(y_true: np.ndarray, q_pred: np.ndarray, quantile: float) -> float:
    """Mean pinball (quantile) loss for target quantile q in (0, 1)."""
    if not (0.0 < quantile < 1.0):
        raise ValueError("quantile must be strictly between 0 and 1")
    yt = np.asarray(y_true, dtype=np.float64)
    qp = np.asarray(q_pred, dtype=np.float64)
    diff = yt - qp
    loss = np.maximum(quantile * diff, (quantile - 1.0) * diff)
    return float(np.mean(loss)) if len(yt) else float("nan")


def interval_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Empirical coverage fraction: mean(lower <= y <= upper)."""
    yt = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    return float(np.mean((yt >= lo) & (yt <= hi))) if len(yt) else float("nan")


def compute_point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "n_obs": float(len(y_true)),
        "wape": wape(y_true, y_pred),
        "bias": forecast_bias(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
    }
