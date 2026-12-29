"""P2/P3: Uncertainty-aware replenishment policy via joint demand & lead-time simulation.

Crucially, this policy does NOT add up daily quantiles. Instead it simulates joint
paths of (lead_time ~ p(L), daily_demand[1..L+R] ~ predicted quantile distribution),
sums cumulative demand over L+R for each path, and takes the `target_q = Cu/(Cu+Co)`
quantile of that cumulative demand distribution minus usable stock and open orders.
"""

from __future__ import annotations

import numpy as np

from replenishment.simulator import PolicyFn


def _build_piecewise_cdf_knots(
    q_probs: np.ndarray,
    q_vals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extend sorted quantile predictions [q10..q90] smoothly to probability [0, 1]."""
    probs = np.asarray(q_probs, dtype=np.float64)
    vals = np.maximum(np.sort(np.asarray(q_vals, dtype=np.float64)), 0.0)

    # Lower tail linear extrapolation to p=0 (clamped at 0)
    lo_slope = (vals[1] - vals[0]) / max(probs[1] - probs[0], 1e-6)
    v0 = max(0.0, vals[0] - lo_slope * probs[0])

    # Upper tail linear extrapolation to p=1
    hi_slope = (vals[-1] - vals[-2]) / max(probs[-1] - probs[-2], 1e-6)
    v1 = vals[-1] + max(0.0, hi_slope) * (1.0 - probs[-1])

    knot_p = np.concatenate(([0.0], probs, [1.0]))
    knot_v = np.concatenate(([v0], vals, [v1]))
    knot_v = np.maximum.accumulate(knot_v)
    return knot_p, knot_v


def sample_from_quantiles(
    rng: np.random.Generator,
    q_probs: np.ndarray,
    q_vals: np.ndarray,
    size: int | tuple[int, ...],
) -> np.ndarray:
    """Inverse-CDF sample non-negative daily demands from predicted quantiles."""
    knot_p, knot_v = _build_piecewise_cdf_knots(q_probs, q_vals)
    u = rng.random(size=size)
    return np.interp(u, knot_p, knot_v)


def compute_joint_order_up_to(
    q_probs: np.ndarray,
    q_vals: np.ndarray,
    lead_time_values: np.ndarray,
    lead_time_probs: np.ndarray,
    review_period_days: int,
    target_quantile: float,
    n_sims: int = 500,
    seed: int = 42,
    max_shelf_life_cover_days: int | None = None,
) -> float:
    """Monte Carlo target quantile of cumulative demand over (lead_time + review_period).

    If `max_shelf_life_cover_days` is provided, caps the effective target demand cover
    at `min(L + R, max_shelf_life_cover_days + L_excess)`? Actually, when stock expires
    in `shelf_life` days, any single order arriving at `t + L` can only be sold during
    `[t + L, t + L + shelf_life - 1]`, so we expose an optional cap on *post-arrival*
    cover via `shelf_life` in sensitivity experiments without distorting the base formula.
    """
    del max_shelf_life_cover_days  # Reserved for explicit perishable cap experiments
    if not (0.0 < target_quantile < 1.0):
        raise ValueError("target_quantile must be in (0, 1)")
    lt_vals = np.asarray(lead_time_values, dtype=np.int64)
    lt_p = np.asarray(lead_time_probs, dtype=np.float64)
    lt_p = lt_p / lt_p.sum()

    rng = np.random.default_rng(seed)
    sampled_lt = rng.choice(lt_vals, size=n_sims, p=lt_p)
    horizons = sampled_lt + int(review_period_days)
    max_h = int(horizons.max())

    # Draw [n_sims, max_h] daily demand samples and mask beyond each path's horizon
    daily_draws = sample_from_quantiles(rng, q_probs, q_vals, size=(n_sims, max_h))
    col_idx = np.arange(max_h)[None, :]
    active = (col_idx < horizons[:, None]).astype(np.float64)
    cum_demand = (daily_draws * active).sum(axis=1)

    return max(0.0, float(np.quantile(cum_demand, target_quantile)))


def make_joint_mc_order_up_to_policy(
    target_levels: np.ndarray,
) -> PolicyFn:
    """Order-up-to policy using precomputed joint Monte Carlo target levels S(t)."""
    targets = np.asarray(target_levels, dtype=np.float64)

    def _policy(t: int, usable_on_hand: float, on_order: float, stock_by_age: np.ndarray) -> float:
        del stock_by_age
        next_idx = min(t + 1, len(targets) - 1)
        inv_position = usable_on_hand + on_order
        return max(0.0, float(targets[next_idx]) - inv_position)

    return _policy


def make_age_aware_mc_order_up_to_policy(
    target_levels: np.ndarray,
    daily_demand_cap_base: np.ndarray,
    shelf_life_days: int,
    cap_multiplier: float = 1.0,
) -> PolicyFn:
    """Joint MC order-up-to with a per-batch perishable sellability cap (P5+ fix).

    Phase 4 showed uncapped multi-day order-up-to buffers lose +28% to +52% cost
    when shelf_life <= 2 days under variable lead times because a single large order
    arriving on a short lead time expires before it can sell.

    This policy caps each single replenishment batch at:
        max_batch(t) = cap_multiplier * shelf_life_days * daily_demand_cap_base[t+1]
    allowing staggered replenishments without single-batch expiration pileups.
    """
    if shelf_life_days < 1:
        raise ValueError("shelf_life_days must be >= 1")
    if cap_multiplier <= 0:
        raise ValueError("cap_multiplier must be > 0")
    targets = np.asarray(target_levels, dtype=np.float64)
    caps = np.asarray(daily_demand_cap_base, dtype=np.float64)

    def _policy(t: int, usable_on_hand: float, on_order: float, stock_by_age: np.ndarray) -> float:
        del stock_by_age
        next_idx = min(t + 1, len(targets) - 1)
        inv_position = usable_on_hand + on_order
        raw_order = max(0.0, float(targets[next_idx]) - inv_position)
        max_batch = max(0.0, float(cap_multiplier) * float(shelf_life_days) * float(caps[next_idx]))
        return min(raw_order, max_batch)

    return _policy


def make_direct_quantile_rop_policy(
    daily_q_forecasts: np.ndarray,
    fixed_lead_time_days: int = 1,
    review_period_days: int = 1,
) -> PolicyFn:
    """Naive baseline ROP using a daily quantile forecast multiplied by (L + R).

    Used in Exp 3 of the central ablation to isolate the value of quantile forecasts
    BEFORE adding joint lead-time & demand simulation (Exp 4).
    """
    q_fc = np.asarray(daily_q_forecasts, dtype=np.float64)
    cover_days = fixed_lead_time_days + review_period_days

    def _policy(t: int, usable_on_hand: float, on_order: float, stock_by_age: np.ndarray) -> float:
        del stock_by_age
        next_idx = min(t + 1, len(q_fc) - 1)
        target_level = max(0.0, float(q_fc[next_idx])) * cover_days
        inv_position = usable_on_hand + on_order
        return max(0.0, target_level - inv_position)

    return _policy
