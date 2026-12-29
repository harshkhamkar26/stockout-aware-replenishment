"""P4: Drift monitoring (bias, interval coverage, lead-time delays) and Adaptive Conformal Inference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class AdaptiveConformalCalibrator:
    """Online Adaptive Conformal Inference (ACI; Gibbs & Candes 2021) for prediction intervals.

    Adjusts an additive margin `delta_t >= 0` applied symmetrically to `[lo_t, hi_t]`
    using strictly past uncensored conformity scores `max(lo - y, y - hi, 0)`.
    """

    nominal_alpha: float = 0.20  # Target miscoverage (0.20 -> 80% interval)
    gamma: float = 0.05          # Step size for online alpha_t adaptation
    window_size: int = 120       # Rolling conformity-score buffer (uncensored obs)
    alpha_min: float = 0.01
    alpha_max: float = 0.50

    def __post_init__(self) -> None:
        self.alpha_t: float = self.nominal_alpha
        self.scores: list[float] = []

    def current_margin(self) -> float:
        """Current additive interval widening margin delta_t >= 0."""
        if not self.scores:
            return 0.0
        q_level = float(np.clip(1.0 - self.alpha_t, 0.0, 1.0))
        return max(0.0, float(np.quantile(self.scores, q_level)))

    def calibrate_interval(self, lower: float, upper: float) -> tuple[float, float, float]:
        """Return (cal_lower, cal_upper, margin_used) for the current step."""
        delta = self.current_margin()
        return max(0.0, float(lower) - delta), float(upper) + delta, delta

    def update(self, y_true: float, raw_lower: float, raw_upper: float, is_uncensored: bool = True) -> bool:
        """Update state AFTER observing true outcome (skip censored observations).

        Returns True if the *calibrated* interval covered `y_true`, else False.
        """
        cal_lo, cal_hi, _ = self.calibrate_interval(raw_lower, raw_upper)
        covered = (y_true >= cal_lo) and (y_true <= cal_hi)

        if not is_uncensored:
            return covered

        score = max(float(raw_lower) - float(y_true), float(y_true) - float(raw_upper), 0.0)
        self.scores.append(score)
        if len(self.scores) > self.window_size:
            self.scores.pop(0)

        err_t = 0.0 if covered else 1.0
        self.alpha_t = float(
            np.clip(self.alpha_t + self.gamma * (self.nominal_alpha - err_t), self.alpha_min, self.alpha_max)
        )
        return covered


@dataclass(frozen=True)
class DriftThresholds:
    """Alert thresholds for bias, interval coverage, and supplier lead-time shifts."""

    max_abs_bias: float = 0.20
    min_coverage_80: float = 0.70
    lt_delay_threshold_days: float = 0.75
    min_obs: int = 5


def evaluate_drift_flags(
    y_true: np.ndarray,
    y_pred_med: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    thresholds: DriftThresholds = DriftThresholds(),
    observed_lead_times: np.ndarray | None = None,
    baseline_mean_lt: float | None = None,
) -> dict[str, object]:
    """Compute rolling drift diagnostics and flag items/segments for planner review."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred_med, dtype=np.float64)
    lo_a = np.asarray(lo, dtype=np.float64)
    hi_a = np.asarray(hi, dtype=np.float64)
    n = len(yt)

    denom = float(np.sum(np.abs(yt)))
    bias = float(np.sum(yp - yt) / denom) if denom > 0 else 0.0
    coverage = float(np.mean((yt >= lo_a) & (yt <= hi_a))) if n > 0 else 1.0

    reasons: list[str] = []
    if n >= thresholds.min_obs and abs(bias) > thresholds.max_abs_bias:
        direction = "over-forecasting" if bias > 0 else "under-forecasting"
        reasons.append(f"bias_drift ({bias:+.1%} {direction})")
    if n >= thresholds.min_obs and coverage < thresholds.min_coverage_80:
        reasons.append(f"coverage_drop ({coverage:.1%} < {thresholds.min_coverage_80:.0%})")

    lt_delta = None
    if observed_lead_times is not None and baseline_mean_lt is not None and len(observed_lead_times) > 0:
        lt_mean = float(np.mean(observed_lead_times))
        lt_delta = lt_mean - float(baseline_mean_lt)
        if lt_delta > thresholds.lt_delay_threshold_days:
            reasons.append(f"supplier_delay (+{lt_delta:.2f}d vs {baseline_mean_lt:.2f}d baseline)")

    return {
        "n_obs": int(n),
        "bias": round(bias, 4),
        "coverage_80pct": round(coverage, 4),
        "lt_mean_delta_days": round(lt_delta, 4) if lt_delta is not None else None,
        "flagged": len(reasons) > 0,
        "reasons": reasons,
    }


def run_online_aci_dataframe(
    df: pd.DataFrame,
    target_col: str = "sale_amount",
    lo_col: str = "q10",
    hi_col: str = "q90",
    uncensored_col: str = "stock_hour6_22_cnt",
    nominal_alpha: float = 0.20,
    gamma: float = 0.05,
    window_size: int = 200,
) -> pd.DataFrame:
    """Apply online ACI day-by-day in strict chronological order (zero look-ahead)."""
    work = df.sort_values(["dt", "store_id", "product_id"]).reset_index(drop=True).copy()
    cal = AdaptiveConformalCalibrator(nominal_alpha=nominal_alpha, gamma=gamma, window_size=window_size)

    cal_lo = np.zeros(len(work), dtype=np.float64)
    cal_hi = np.zeros(len(work), dtype=np.float64)
    margins = np.zeros(len(work), dtype=np.float64)
    raw_cov = np.zeros(len(work), dtype=np.int8)
    cal_cov = np.zeros(len(work), dtype=np.int8)

    # Batch-update per calendar day so predictions on day d never use same-day day-d outcomes!
    for dt, idx in work.groupby("dt", sort=True).groups.items():
        ii = np.asarray(idx)
        delta = cal.current_margin()
        lo_vals = work.loc[ii, lo_col].to_numpy(dtype=np.float64)
        hi_vals = work.loc[ii, hi_col].to_numpy(dtype=np.float64)
        y_vals = work.loc[ii, target_col].to_numpy(dtype=np.float64)
        unc_vals = work.loc[ii, uncensored_col].to_numpy() == 0

        clo = np.maximum(0.0, lo_vals - delta)
        chi = hi_vals + delta
        cal_lo[ii] = clo
        cal_hi[ii] = chi
        margins[ii] = delta
        raw_cov[ii] = ((y_vals >= lo_vals) & (y_vals <= hi_vals)).astype(np.int8)
        cal_cov[ii] = ((y_vals >= clo) & (y_vals <= chi)).astype(np.int8)

        # After day `dt` closes, update calibrator on uncensored outcomes from day `dt`
        for y, l_raw, h_raw, is_unc in zip(y_vals, lo_vals, hi_vals, unc_vals):
            if is_unc:
                cal.update(float(y), float(l_raw), float(h_raw), is_uncensored=True)

    work["cal_q10"] = cal_lo
    work["cal_q90"] = cal_hi
    work["aci_margin"] = margins
    work["raw_covered"] = raw_cov
    work["cal_covered"] = cal_cov
    return work
