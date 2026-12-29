"""Unit tests for Phase 7 industry extensions: P8 markdown, P9 ESG, P10 case-pack rounding."""

from __future__ import annotations

import pytest

from replenishment.industry_extensions import (
    MarkdownPolicy,
    compute_waste_emissions,
    evaluate_markdown_rescue,
    round_to_case_pack,
)


def test_markdown_rescue_hand_worked_math() -> None:
    pol = MarkdownPolicy(salvage_fraction_of_co=0.5, clearance_sell_through_rate=0.6)
    res = evaluate_markdown_rescue(expiring_units=10.0, waste_cost_co=2.0, policy=pol)
    # 6 rescued at net cost 2*(1-0.5)=1 -> 6.0; 4 dumped at 2.0 -> 8.0; total = 14.0 vs 20.0 baseline
    assert res["rescued_units"] == pytest.approx(6.0)
    assert res["dumped_units"] == pytest.approx(4.0)
    assert res["baseline_waste_cost"] == pytest.approx(20.0)
    assert res["markdown_net_cost"] == pytest.approx(14.0)
    assert res["cost_saved"] == pytest.approx(6.0)


def test_waste_emissions_scales_linearly() -> None:
    em = compute_waste_emissions(dumped_units=10.0, co2e_kg_per_unit=1.6, water_l_per_unit=180.0)
    assert em["co2e_kg"] == pytest.approx(16.0)
    assert em["water_liters"] == pytest.approx(1800.0)


def test_case_pack_rounding_behavior() -> None:
    assert round_to_case_pack(0.0, case_pack_size=0.5) == pytest.approx(0.0)
    # 0.65 -> 1.3 packs; frac 0.30 < 0.35 -> floor 1 pack = 0.5
    assert round_to_case_pack(0.65, case_pack_size=0.5, round_up_threshold=0.35) == pytest.approx(0.5)
    # 0.70 -> 1.4 packs; frac 0.40 >= 0.35 -> ceil 2 packs = 1.0
    assert round_to_case_pack(0.70, case_pack_size=0.5, round_up_threshold=0.35) == pytest.approx(1.0)
