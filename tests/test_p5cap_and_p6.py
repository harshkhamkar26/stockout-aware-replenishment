"""Unit tests for P5+ perishable-aware order cap and P6 MILP constrained allocator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from replenishment.allocation import (
    AllocationConfig,
    solve_greedy_priority_allocation,
    solve_milp_allocation,
)
from replenishment.policies import make_age_aware_mc_order_up_to_policy


def test_age_aware_mc_policy_caps_batch_by_shelf_life() -> None:
    # Target S = 10, on hand = 1, on order = 0 -> raw order = 9
    # With shelf_life = 2, daily_cap_base = 1.5, cap_multiplier = 1.0 -> max batch = 3.0!
    pol = make_age_aware_mc_order_up_to_policy(
        target_levels=np.array([10.0, 10.0, 10.0]),
        daily_demand_cap_base=np.array([1.5, 1.5, 1.5]),
        shelf_life_days=2,
        cap_multiplier=1.0,
    )
    assert pol(0, usable_on_hand=1.0, on_order=0.0, stock_by_age=np.zeros(2)) == pytest.approx(3.0)
    # When raw order < cap (e.g., S=10, inv_pos=8 -> raw=2), return 2 unaffected
    assert pol(0, usable_on_hand=5.0, on_order=3.0, stock_by_age=np.zeros(2)) == pytest.approx(2.0)


def test_p6_milp_respects_budget_space_moq_and_beats_or_ties_greedy() -> None:
    df = pd.DataFrame(
        [
            {"store_id": 1, "product_id": 10, "desired_qty": 4.0, "unit_cost": 2.0, "unit_space": 1.0, "moq": 1.0, "inv_position": 0.5, "q10": 1.0, "q25": 1.5, "q50": 2.0, "q75": 2.6, "q90": 3.2},
            {"store_id": 1, "product_id": 11, "desired_qty": 3.0, "unit_cost": 1.0, "unit_space": 2.0, "moq": 1.0, "inv_position": 0.2, "q10": 0.8, "q25": 1.2, "q50": 1.5, "q75": 2.0, "q90": 2.5},
            {"store_id": 1, "product_id": 12, "desired_qty": 5.0, "unit_cost": 3.0, "unit_space": 1.5, "moq": 1.5, "inv_position": 0.0, "q10": 1.5, "q25": 2.0, "q50": 2.5, "q75": 3.1, "q90": 3.8},
            {"store_id": 1, "product_id": 13, "desired_qty": 0.8, "unit_cost": 1.5, "unit_space": 0.5, "moq": 1.0, "inv_position": 0.0, "q10": 0.1, "q25": 0.2, "q50": 0.4, "q75": 0.6, "q90": 0.9},  # desired < MOQ -> must be 0
        ]
    )
    cfg = AllocationConfig(total_budget=9.0, total_space=6.5, cu_default=3.0, co_default=1.0, n_segments=5)
    milp_out, milp_meta = solve_milp_allocation(df, cfg)
    greedy_out, greedy_meta = solve_greedy_priority_allocation(
        df, cfg, milp_meta["_step_values"], milp_meta["_step_sizes"]
    )

    assert milp_meta["budget_used"] <= cfg.total_budget + 1e-6
    assert milp_meta["space_used"] <= cfg.total_space + 1e-6
    # MOQ constraint: every positive order >= moq, and SKU 13 (desired < MOQ) is strictly 0
    for r in milp_out.itertuples():
        if r.alloc_qty > 1e-6:
            assert r.alloc_qty >= r.moq - 1e-6
            assert r.alloc_qty <= r.desired_qty + 1e-6
    assert float(milp_out.loc[milp_out["product_id"] == 13, "alloc_qty"].iloc[0]) == 0.0

    # MILP optimality: must achieve >= greedy benefit on the exact same objective!
    assert milp_meta["expected_net_benefit"] >= greedy_meta["expected_net_benefit"] - 1e-6
