"""Unit tests for causal baselines and forecast evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from replenishment.baselines import (
    rolling_horizon_forecasts,
    rolling_one_step_forecasts,
)
from replenishment.metrics import (
    forecast_bias,
    interval_coverage,
    pinball_loss,
    wape,
)


def test_rolling_one_step_forecasts_are_strictly_causal() -> None:
    base = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    mutated = base.copy()
    mutated[7:] = 999.0  # mutate target day 7 and future

    for method in ["moving_average", "seasonal_naive"]:
        f_base = rolling_one_step_forecasts(base, method=method, window=7, season=7, start_idx=7)
        f_mut = rolling_one_step_forecasts(mutated, method=method, window=7, season=7, start_idx=7)
        # Forecast for index 7 MUST be identical regardless of mutated values at 7..9
        assert f_base[7] == pytest.approx(f_mut[7])


def test_baseline_hand_values() -> None:
    s = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    ma = rolling_one_step_forecasts(s, method="moving_average", window=7, start_idx=7)
    sn = rolling_one_step_forecasts(s, method="seasonal_naive", season=7, start_idx=7)
    assert ma[7] == pytest.approx(4.0)  # mean(1..7)
    assert sn[7] == pytest.approx(1.0)  # s[0]

    h_sn = rolling_horizon_forecasts(s[:7], horizon=3, method="seasonal_naive", season=7)
    assert list(h_sn) == pytest.approx([1.0, 2.0, 3.0])


def test_metrics_hand_values() -> None:
    y = np.array([10.0, 20.0, 10.0])
    yhat = np.array([8.0, 24.0, 10.0])
    # |err| = [2, 4, 0] -> sum 6 / 40 = 0.15
    assert wape(y, yhat) == pytest.approx(0.15)
    # err = yhat - y = [-2, +4, 0] -> sum +2 / 40 = +0.05
    assert forecast_bias(y, yhat) == pytest.approx(0.05)

    # Pinball loss at q=0.75:
    # y=10, q=8 -> diff=+2 -> 0.75*2 = 1.5
    # y=10, q=12 -> diff=-2 -> (0.75-1)*(-2) = 0.5
    # mean = 1.0
    assert pinball_loss(np.array([10.0, 10.0]), np.array([8.0, 12.0]), 0.75) == pytest.approx(1.0)
    assert interval_coverage(np.array([1.0, 5.0, 9.0]), np.array([0.0, 6.0, 8.0]), np.array([2.0, 7.0, 10.0])) == pytest.approx(2.0 / 3.0)
