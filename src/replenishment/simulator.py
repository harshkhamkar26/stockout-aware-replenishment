"""FIFO/FEFO age-tracked perishable inventory simulator.

Daily event sequence for day t = 0, 1, ..., T-1:
  1. Receive arriving orders scheduled for arrival_day == t as fresh stock (age = 0).
  2. Fulfill realized demand[t] oldest-first (age = shelf_life - 1 down to age = 0).
     Unmet demand is lost sales (no backorders; realistic for fresh grocery retail).
  3. Expire any remaining stock in the oldest bucket (age = shelf_life - 1).
  4. Age surviving stock by +1 day (age -> age + 1) so tomorrow starts with age 0 empty.
  5. Record daily costs:
       shortage_cost = Cu * shortage
       waste_cost    = Co * waste
       holding_cost  = h  * ending_on_hand   (non-expired stock carried overnight)
  6. If day t is a review day (t % review_period == 0), invoke the ordering policy
     and schedule the returned order_qty >= 0 to arrive at day t + lead_time[t].

Mass balance invariant (holds exactly up to floating-point rounding):
  sum(initial_on_hand) + sum(arrivals) == sum(fulfilled) + sum(waste) + sum(final_on_hand)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SimConfig:
    """Explicit simulation economics and perishability parameters."""

    shelf_life_days: int = 3
    shortage_cost_cu: float = 3.0
    excess_waste_cost_co: float = 1.0
    holding_cost_per_day: float = 0.05
    review_period_days: int = 1

    def __post_init__(self) -> None:
        if self.shelf_life_days < 1:
            raise ValueError("shelf_life_days must be >= 1")
        if self.review_period_days < 1:
            raise ValueError("review_period_days must be >= 1")
        if self.shortage_cost_cu < 0 or self.excess_waste_cost_co < 0 or self.holding_cost_per_day < 0:
            raise ValueError("costs must be non-negative")


@dataclass
class SimResult:
    """Daily simulation trace and summary decision metrics."""

    daily: pd.DataFrame
    summary: dict[str, float]


PolicyFn = Callable[[int, float, float, np.ndarray], float]
"""Signature: policy(day_idx, usable_on_hand, on_order, stock_by_age) -> order_qty."""


def simulate_series(
    demand: np.ndarray,
    lead_times: np.ndarray,
    policy_fn: PolicyFn,
    config: SimConfig,
    initial_stock_by_age: np.ndarray | None = None,
    initial_pipeline: dict[int, float] | None = None,
    score_start_idx: int = 0,
    round_tol: float = 1e-12,
) -> SimResult:
    """Simulate a single store-product series with FIFO perishable aging.

    Args:
        demand: Non-negative array of realized daily demand of length T.
        lead_times: Integer array of realized lead times (>= 1 day) for orders placed
            at day t, length T.
        policy_fn: Callable returning non-negative order quantity at end of review day t.
        config: Simulation parameters (shelf life, costs, review period).
        initial_stock_by_age: Optional length-`shelf_life_days` array giving starting
            inventory by age (index 0 = freshest, index shelf_life-1 = expires tonight).
        initial_pipeline: Optional mapping {arrival_day_idx: qty} for pre-existing open orders.
        score_start_idx: Index from which summary metrics are aggregated (allows warm-up).
        round_tol: Floating-point tolerance used for mass-balance check and zero clamping.
    """
    demand = np.asarray(demand, dtype=np.float64)
    lead_times = np.asarray(lead_times, dtype=np.int64)
    n_days = len(demand)

    if n_days == 0:
        raise ValueError("demand array must be non-empty")
    if len(lead_times) != n_days:
        raise ValueError("lead_times must have the same length as demand")
    if np.any(demand < 0):
        raise ValueError("demand must be non-negative")
    if np.any(lead_times < 1):
        raise ValueError("lead_times must be >= 1 day")
    if not (0 <= score_start_idx < n_days):
        raise ValueError("score_start_idx must satisfy 0 <= score_start_idx < len(demand)")

    life = config.shelf_life_days
    if initial_stock_by_age is None:
        stock = np.zeros(life, dtype=np.float64)
    else:
        stock = np.asarray(initial_stock_by_age, dtype=np.float64).copy()
        if stock.shape != (life,) or np.any(stock < 0):
            raise ValueError(f"initial_stock_by_age must have shape ({life},) and be non-negative")

    initial_total = float(stock.sum())
    pipeline: dict[int, float] = {}
    if initial_pipeline:
        for arr_day, qty in initial_pipeline.items():
            if qty > 0:
                pipeline[int(arr_day)] = pipeline.get(int(arr_day), 0.0) + float(qty)

    rows: list[dict[str, float | int]] = []
    total_arrivals = 0.0
    total_fulfilled = 0.0
    total_waste = 0.0

    for t in range(n_days):
        # 1. Receive arriving orders
        arriving = pipeline.pop(t, 0.0)
        stock[0] += arriving
        total_arrivals += arriving
        available = float(stock.sum())

        # 2. Fulfill demand oldest-first (FIFO / FEFO)
        d_t = float(demand[t])
        remaining = d_t
        fulfilled = 0.0
        for age in range(life - 1, -1, -1):
            if remaining <= 0.0:
                break
            take = min(stock[age], remaining)
            stock[age] -= take
            if stock[age] < round_tol:
                stock[age] = 0.0
            remaining -= take
            fulfilled += take

        shortage = max(0.0, remaining)
        if shortage < round_tol:
            shortage = 0.0
        total_fulfilled += fulfilled

        # 3. Expire oldest age bucket remaining at end of day
        waste = float(stock[life - 1])
        stock[life - 1] = 0.0
        total_waste += waste

        # 4. Age surviving stock by +1 day
        if life > 1:
            stock[1:] = stock[:-1]
            stock[0] = 0.0

        ending_on_hand = float(stock.sum())

        # 5. Accrue daily costs
        shortage_cost = config.shortage_cost_cu * shortage
        waste_cost = config.excess_waste_cost_co * waste
        holding_cost = config.holding_cost_per_day * ending_on_hand
        day_total_cost = shortage_cost + waste_cost + holding_cost

        # 6. Review & place replenishment order
        on_order = float(sum(pipeline.values()))
        order_qty = 0.0
        if t % config.review_period_days == 0:
            raw_order = float(policy_fn(t, ending_on_hand, on_order, stock.copy()))
            order_qty = max(0.0, raw_order)
            if order_qty > 0.0:
                arr_day = t + int(lead_times[t])
                pipeline[arr_day] = pipeline.get(arr_day, 0.0) + order_qty

        rows.append(
            {
                "day_idx": t,
                "demand": d_t,
                "arriving": arriving,
                "available": available,
                "fulfilled": fulfilled,
                "shortage": shortage,
                "waste": waste,
                "ending_on_hand": ending_on_hand,
                "on_order_before": on_order,
                "order_qty": order_qty,
                "lead_time": int(lead_times[t]),
                "shortage_cost": shortage_cost,
                "waste_cost": waste_cost,
                "holding_cost": holding_cost,
                "total_cost": day_total_cost,
            }
        )

    # Mass balance assertion over full horizon
    final_on_hand = float(stock.sum())
    lhs = initial_total + total_arrivals
    rhs = total_fulfilled + total_waste + final_on_hand
    if abs(lhs - rhs) > max(1e-7, 1e-7 * lhs):
        raise AssertionError(f"Mass balance violated: lhs={lhs:.10f}, rhs={rhs:.10f}")

    daily = pd.DataFrame(rows)
    scored = daily.iloc[score_start_idx:]
    tot_demand = float(scored["demand"].sum())
    tot_fulfilled = float(scored["fulfilled"].sum())
    tot_shortage = float(scored["shortage"].sum())
    tot_waste = float(scored["waste"].sum())
    tot_holding = float(scored["ending_on_hand"].sum())
    tot_ordered = float(scored["order_qty"].sum())
    tot_short_cost = float(scored["shortage_cost"].sum())
    tot_waste_cost = float(scored["waste_cost"].sum())
    tot_hold_cost = float(scored["holding_cost"].sum())
    tot_cost = float(scored["total_cost"].sum())

    summary = {
        "n_scored_days": float(len(scored)),
        "total_demand": tot_demand,
        "total_fulfilled": tot_fulfilled,
        "total_shortage": tot_shortage,
        "total_waste": tot_waste,
        "total_ending_on_hand": tot_holding,
        "total_ordered": tot_ordered,
        "fill_rate": float(tot_fulfilled / tot_demand) if tot_demand > 0 else 1.0,
        "stockout_day_rate": float((scored["shortage"] > 1e-9).mean()),
        "waste_rate": float(tot_waste / tot_fulfilled) if tot_fulfilled > 0 else 0.0,
        "waste_share_of_arrivals": (
            float(tot_waste / scored["arriving"].sum()) if float(scored["arriving"].sum()) > 0 else 0.0
        ),
        "shortage_cost": tot_short_cost,
        "waste_cost": tot_waste_cost,
        "holding_cost": tot_hold_cost,
        "total_cost": tot_cost,
        "cost_per_unit_demand": float(tot_cost / tot_demand) if tot_demand > 0 else 0.0,
    }
    return SimResult(daily=daily, summary=summary)


def make_fixed_rop_policy(
    daily_forecasts: np.ndarray,
    daily_std: float,
    fixed_lead_time_days: int = 1,
    review_period_days: int = 1,
    service_z: float = 0.0,
) -> PolicyFn:
    """Standard baseline order-up-to policy assuming fixed lead time L.

    At end of day t (for replenishment covering t+1 .. t+L+R):
      S(t) = sum_{h=1}^{L+R} yhat(t + h) + service_z * daily_std * sqrt(L + R)
      order_qty = max(0, S(t) - (usable_on_hand + on_order))

    Note: `daily_forecasts` holds causal 1-step-ahead forecasts aligned by target day
    index (so forecast for day k is at index k). For multi-day cover, we hold the
    latest available day-t forecast or read precomputed horizon sums up to len-1.
    """
    forecasts = np.asarray(daily_forecasts, dtype=np.float64)
    cover_days = fixed_lead_time_days + review_period_days
    safety_stock = max(0.0, service_z) * max(0.0, float(daily_std)) * float(np.sqrt(cover_days))

    def _policy(t: int, usable_on_hand: float, on_order: float, stock_by_age: np.ndarray) -> float:
        del stock_by_age  # Baseline ROP ignores age composition of stock
        # Causal baseline: use forecast for next day (t+1), projected flat across L+R
        # when future-day forecasts are not explicitly provided as a matrix.
        next_idx = min(t + 1, len(forecasts) - 1)
        expected_cover_demand = max(0.0, float(forecasts[next_idx])) * cover_days
        target_level = expected_cover_demand + safety_stock
        inv_position = usable_on_hand + on_order
        return max(0.0, target_level - inv_position)

    return _policy
