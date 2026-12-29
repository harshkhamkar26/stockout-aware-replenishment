"""Phase 7: Industry-readiness extensions addressing 2026-2030 perishable retail realities.

  - P8: Dynamic End-of-Day Markdown Rescue (salvage fraction on expiring stock vs full dump)
  - P9: Embodied Food-Waste Carbon Accounting (Scope 3 CO2e intensity per wasted unit — labeled assumption)
  - P10: Supplier Case-Pack Rounding (discrete shipping multiples vs continuous optimal orders)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MarkdownPolicy:
    """Simulated end-of-day clearance markdown rule for expiring stock."""

    salvage_fraction_of_co: float = 0.55   # Fraction of waste cost recovered via markdown sale
    clearance_sell_through_rate: float = 0.65  # Share of expiring stock bought at markdown price

    def __post_init__(self) -> None:
        if not (0.0 <= self.salvage_fraction_of_co <= 1.0):
            raise ValueError("salvage_fraction_of_co must be in [0, 1]")
        if not (0.0 <= self.clearance_sell_through_rate <= 1.0):
            raise ValueError("clearance_sell_through_rate must be in [0, 1]")


def evaluate_markdown_rescue(
    expiring_units: float,
    waste_cost_co: float,
    policy: MarkdownPolicy,
) -> dict[str, float]:
    """Compare full disposal vs end-of-day markdown clearance on expiring inventory.

    Returns units rescued (sold at discount instead of trashed), units physically dumped,
    net effective waste cost, and cost saved vs dumping everything at `Co`.
    """
    exp = max(0.0, float(expiring_units))
    baseline_cost = exp * float(waste_cost_co)
    rescued = exp * policy.clearance_sell_through_rate
    dumped = exp - rescued
    # Dumped units cost full Co; rescued units incur only (1 - salvage_fraction) * Co
    markdown_net_cost = (
        dumped * waste_cost_co
        + rescued * waste_cost_co * (1.0 - policy.salvage_fraction_of_co)
    )
    return {
        "expiring_units": exp,
        "rescued_units": rescued,
        "dumped_units": dumped,
        "baseline_waste_cost": baseline_cost,
        "markdown_net_cost": markdown_net_cost,
        "cost_saved": baseline_cost - markdown_net_cost,
    }


def compute_waste_emissions(
    dumped_units: float,
    co2e_kg_per_unit: float = 1.6,
    water_l_per_unit: float = 180.0,
) -> dict[str, float]:
    """Estimate embodied Scope 3 food-waste footprint (EXPLICIT ILLUSTRATIVE ASSUMPTION).

    Defaults reflect rounded illustrative produce-average intensities per normalized unit;
    never cite as audited company ESG disclosures.
    """
    u = max(0.0, float(dumped_units))
    return {
        "dumped_units": u,
        "co2e_kg": u * float(co2e_kg_per_unit),
        "water_liters": u * float(water_l_per_unit),
    }


def round_to_case_pack(
    qty: float,
    case_pack_size: float = 0.5,
    round_up_threshold: float = 0.35,
) -> float:
    """Round continuous order quantity to a discrete supplier case-pack multiple.

    Uses a shortage-aware threshold (`round_up_threshold < 0.5` when shortage cost Cu > waste cost Co)
    so small fractional gaps round up rather than starving shelves.
    """
    if case_pack_size <= 0:
        raise ValueError("case_pack_size must be > 0")
    q = max(0.0, float(qty))
    if q <= 1e-12:
        return 0.0
    packs = q / float(case_pack_size)
    floor_p = float(np.floor(packs))
    frac = packs - floor_p
    chosen_packs = floor_p + 1.0 if frac >= round_up_threshold else floor_p
    return max(0.0, chosen_packs * float(case_pack_size))


def make_case_pack_policy(base_policy_fn, case_pack_size: float, round_up_threshold: float = 0.35):
    """Wrap any replenishment policy with discrete supplier case-pack rounding."""
    def _wrapped(t: int, usable_on_hand: float, on_order: float, stock_by_age: np.ndarray) -> float:
        raw = base_policy_fn(t, usable_on_hand, on_order, stock_by_age)
        return round_to_case_pack(raw, case_pack_size=case_pack_size, round_up_threshold=round_up_threshold)
    return _wrapped


def summarize_industry_comparison(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows)
