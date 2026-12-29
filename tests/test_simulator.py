"""Hand-checked unit tests for the FIFO/FEFO perishable inventory simulator."""

from __future__ import annotations

import numpy as np
import pytest

from replenishment.simulator import SimConfig, make_fixed_rop_policy, simulate_series


def test_hand_worked_fifo_4day_trace() -> None:
    cfg = SimConfig(
        shelf_life_days=2,
        shortage_cost_cu=3.0,
        excess_waste_cost_co=1.0,
        holding_cost_per_day=0.05,
        review_period_days=1,
    )
    demand = np.array([4.0, 2.0, 0.0, 5.0])
    lead_times = np.array([1, 1, 1, 1])
    orders = [1.0, 0.0, 4.0, 0.0]

    res = simulate_series(
        demand=demand,
        lead_times=lead_times,
        policy_fn=lambda t, on_hand, on_order, age: orders[t],
        config=cfg,
        initial_stock_by_age=np.array([2.0, 3.0]),
    )
    d = res.daily
    assert list(d["fulfilled"]) == pytest.approx([4.0, 2.0, 0.0, 4.0])
    assert list(d["shortage"]) == pytest.approx([0.0, 0.0, 0.0, 1.0])
    assert list(d["waste"]) == pytest.approx([0.0, 0.0, 0.0, 0.0])
    assert list(d["ending_on_hand"]) == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert res.summary["shortage_cost"] == pytest.approx(3.0)
    assert res.summary["waste_cost"] == pytest.approx(0.0)
    assert res.summary["holding_cost"] == pytest.approx(0.05)
    assert res.summary["total_cost"] == pytest.approx(3.05)
    assert res.summary["fill_rate"] == pytest.approx(10.0 / 11.0)


def test_hand_worked_fifo_expiration_waste() -> None:
    cfg = SimConfig(
        shelf_life_days=2,
        shortage_cost_cu=3.0,
        excess_waste_cost_co=1.0,
        holding_cost_per_day=0.05,
    )
    res = simulate_series(
        demand=np.array([1.0, 1.0, 0.0]),
        lead_times=np.array([1, 1, 1]),
        policy_fn=lambda t, on_hand, on_order, age: 0.0,
        config=cfg,
        initial_stock_by_age=np.array([2.0, 3.0]),
    )
    assert list(res.daily["waste"]) == pytest.approx([2.0, 1.0, 0.0])
    assert list(res.daily["ending_on_hand"]) == pytest.approx([2.0, 0.0, 0.0])
    assert res.summary["waste_cost"] == pytest.approx(3.0)
    assert res.summary["holding_cost"] == pytest.approx(0.10)
    assert res.summary["total_cost"] == pytest.approx(3.10)


def test_order_crossing_and_mass_balance() -> None:
    cfg = SimConfig(shelf_life_days=3, shortage_cost_cu=3.0, excess_waste_cost_co=1.0)
    # Day 0 order (qty 5) has LT=3 -> arrives day 3
    # Day 1 order (qty 2) has LT=1 -> arrives day 2
    # Day 2 order (qty 1) has LT=1 -> arrives day 3 (crosses with day 0 order -> total 6!)
    demand = np.array([0.0, 0.0, 1.0, 4.0, 2.0, 3.0])
    lead_times = np.array([3, 1, 1, 1, 1, 1])
    orders = [5.0, 2.0, 1.0, 0.0, 0.0, 0.0]

    res = simulate_series(
        demand=demand,
        lead_times=lead_times,
        policy_fn=lambda t, on_hand, on_order, age: orders[t],
        config=cfg,
        initial_stock_by_age=np.zeros(3),
    )
    assert list(res.daily["arriving"]) == pytest.approx([0.0, 0.0, 2.0, 6.0, 0.0, 0.0])
    # Day 2: 2 arrive, 1 sold -> 1 survives (age 1 on day 3)
    # Day 3: 6 arrive (age 0), 1 age-1. Demand 4 -> sell 1 age-1 + 3 age-0 -> 3 age-0 left
    # Day 4: 3 age-1. Demand 2 -> 1 age-1 left -> becomes age-2 on day 5
    # Day 5: 1 age-2. Demand 3 -> sell 1, short 2
    assert list(res.daily["shortage"]) == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.0, 2.0])
    assert list(res.daily["waste"]) == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


def test_fixed_rop_policy_respects_on_order_pipeline() -> None:
    # Forecast = 2/day, L=1, R=1 -> cover = 2 days -> target = 4.0 (z=0)
    forecasts = np.array([2.0, 2.0, 2.0, 2.0])
    policy = make_fixed_rop_policy(
        daily_forecasts=forecasts,
        daily_std=1.0,
        fixed_lead_time_days=1,
        review_period_days=1,
        service_z=0.0,
    )
    assert policy(0, usable_on_hand=1.0, on_order=1.5, stock_by_age=np.zeros(3)) == pytest.approx(1.5)
    assert policy(0, usable_on_hand=3.0, on_order=2.0, stock_by_age=np.zeros(3)) == pytest.approx(0.0)


def test_simulator_rejects_invalid_inputs() -> None:
    cfg = SimConfig(shelf_life_days=2)
    with pytest.raises(ValueError):
        simulate_series(np.array([-1.0]), np.array([1]), lambda *a: 0.0, cfg)
    with pytest.raises(ValueError):
        simulate_series(np.array([1.0]), np.array([0]), lambda *a: 0.0, cfg)
    with pytest.raises(ValueError):
        simulate_series(np.array([1.0, 2.0]), np.array([1]), lambda *a: 0.0, cfg)


def test_review_period_only_orders_on_review_days() -> None:
    cfg = SimConfig(shelf_life_days=3, review_period_days=2)
    res = simulate_series(
        demand=np.array([1.0, 1.0, 1.0, 1.0]),
        lead_times=np.array([1, 1, 1, 1]),
        policy_fn=lambda t, on_hand, on_order, age: 5.0,
        config=cfg,
    )
    assert list(res.daily["order_qty"]) == pytest.approx([5.0, 0.0, 5.0, 0.0])
