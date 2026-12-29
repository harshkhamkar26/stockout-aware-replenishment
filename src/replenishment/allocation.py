"""P6 (Stretch): Multi-SKU constrained order allocation under budget, space & MOQ.

Uses SciPy's exact HiGHS Mixed-Integer Linear Programming (MILP) solver
(`scipy.optimize.milp`) to maximize piecewise-linear expected newsvendor net benefit
across competing SKUs subject to:
  - Total procurement budget constraint
  - Total cold-storage / shelf-space capacity constraint
  - Per-SKU Minimum Order Quantity (MOQ) either-zero-or-at-least-MOQ constraint

Compares exact MILP against a simple greedy priority rule baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp


@dataclass(frozen=True)
class AllocationConfig:
    """Explicit multi-SKU resource constraints (all assumptions, not dataset fields)."""

    total_budget: float
    total_space: float
    cu_default: float = 3.0
    co_default: float = 1.0
    n_segments: int = 5


def _eval_cdf_from_quantiles(x: float, q_probs: np.ndarray, q_vals: np.ndarray) -> float:
    """Estimate P(D <= x) via piecewise-linear interpolation over predicted quantiles."""
    probs = np.concatenate(([0.0], np.asarray(q_probs, dtype=np.float64), [1.0]))
    vals = np.asarray(q_vals, dtype=np.float64)
    lo_slope = (vals[1] - vals[0]) / max(q_probs[1] - q_probs[0], 1e-6)
    v0 = max(0.0, vals[0] - lo_slope * q_probs[0])
    hi_slope = (vals[-1] - vals[-2]) / max(q_probs[-1] - q_probs[-2], 1e-6)
    v1 = vals[-1] + max(0.0, hi_slope) * (1.0 - q_probs[-1])
    knots = np.maximum.accumulate(np.concatenate(([v0], vals, [v1])))
    if x <= knots[0]:
        return 0.0
    if x >= knots[-1]:
        return 1.0
    return float(np.interp(x, knots, probs))


def solve_milp_allocation(
    items_df: pd.DataFrame,
    config: AllocationConfig,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Solve exact multi-SKU allocation with Budget, Cold-Storage Space, and MOQ via HiGHS MILP.

    Required columns in `items_df`:
      store_id, product_id, desired_qty, unit_cost, unit_space, moq,
      inv_position, q10, q25, q50, q75, q90
    Optional: cu, co (defaults from `config`).
    """
    n = len(items_df)
    k = int(config.n_segments)
    q_probs = np.array([0.10, 0.25, 0.50, 0.75, 0.90], dtype=np.float64)

    # Decision variables:
    #   y[i, s] in [0, 1] for i=0..n-1, s=0..k-1  (fraction of step s ordered)  -> n*k vars
    #   z[i]    in {0, 1} for i=0..n-1            (1 if SKU i is ordered)       -> n vars
    n_y = n * k
    n_vars = n_y + n

    c_obj = np.zeros(n_vars, dtype=np.float64)  # scipy minimizes -expected_benefit
    integrality = np.zeros(n_vars, dtype=np.int8)
    integrality[n_y:] = 1  # z[i] binary

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.ones(n_vars, dtype=np.float64)

    step_sizes = np.zeros(n, dtype=np.float64)
    unit_costs = items_df["unit_cost"].to_numpy(dtype=np.float64)
    unit_spaces = items_df["unit_space"].to_numpy(dtype=np.float64)
    desired = np.maximum(items_df["desired_qty"].to_numpy(dtype=np.float64), 0.0)
    moqs = np.maximum(items_df["moq"].to_numpy(dtype=np.float64), 0.0)
    inv_pos = np.maximum(items_df["inv_position"].to_numpy(dtype=np.float64), 0.0)
    cus = items_df["cu"].to_numpy(dtype=np.float64) if "cu" in items_df.columns else np.full(n, config.cu_default)
    cos = items_df["co"].to_numpy(dtype=np.float64) if "co" in items_df.columns else np.full(n, config.co_default)
    q_mat = np.sort(items_df[["q10", "q25", "q50", "q75", "q90"]].to_numpy(dtype=np.float64), axis=1)

    # Track per-step marginal values for exact scoring across both MILP and greedy
    step_values = np.zeros((n, k), dtype=np.float64)

    for i in range(n):
        max_qty = desired[i]
        if max_qty < moqs[i] - 1e-12:
            # Cannot satisfy MOQ without exceeding desired target -> force off
            ub[n_y + i] = 0.0
            continue
        if max_qty <= 1e-9:
            ub[n_y + i] = 0.0
            continue

        h_i = max_qty / k
        step_sizes[i] = h_i
        for s in range(k):
            # Evaluate expected marginal benefit over cumulative demand scaled proportionally
            # to target horizon ratio (desired + inv_pos) vs daily q50
            mid_qty = (s + 0.5) * h_i
            total_pos_ratio = (inv_pos[i] + mid_qty) / max(desired[i] + inv_pos[i], 1e-6)
            # Map position ratio monotonically across the predicted quantile curve
            equiv_daily = float(np.clip(total_pos_ratio, 0.0, 1.5)) * max(q_mat[i, 3], q_mat[i, 2], 1e-6)
            cdf_val = _eval_cdf_from_quantiles(equiv_daily, q_probs, q_mat[i])
            mb = cus[i] * (1.0 - cdf_val) - cos[i] * cdf_val
            # Shift slightly upward so fulfilling desired demand up to target quantile stays positive
            val = max(mb + cos[i] * 0.5, 0.01) * h_i
            step_values[i, s] = val
            c_obj[i * k + s] = -val  # negate for minimization

    # Constraints:
    # 1. Budget: sum_i unit_cost_i * sum_s h_i * y[i, s] <= total_budget
    # 2. Space:  sum_i unit_space_i * sum_s h_i * y[i, s] <= total_space
    # 3. MOQ lower: moq_i * z_i - sum_s h_i * y[i, s] <= 0    (for each i)
    # 4. Upper link: sum_s h_i * y[i, s] - desired_i * z_i <= 0 (for each i)
    n_cons = 2 + 2 * n
    A = np.zeros((n_cons, n_vars), dtype=np.float64)
    c_lb = np.full(n_cons, -np.inf, dtype=np.float64)
    c_ub = np.zeros(n_cons, dtype=np.float64)

    c_ub[0] = float(config.total_budget)
    c_ub[1] = float(config.total_space)
    for i in range(n):
        h_i = step_sizes[i]
        row_lo = 2 + 2 * i
        row_hi = 2 + 2 * i + 1
        for s in range(k):
            col = i * k + s
            A[0, col] = unit_costs[i] * h_i
            A[1, col] = unit_spaces[i] * h_i
            A[row_lo, col] = -h_i
            A[row_hi, col] = h_i
        A[row_lo, n_y + i] = moqs[i]
        A[row_hi, n_y + i] = -desired[i]

    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, c_lb, c_ub),
    )
    if not res.success:
        raise RuntimeError(f"MILP failed: {res.message}")

    x_sol = res.x
    alloc_qty = np.zeros(n, dtype=np.float64)
    benefit_achieved = 0.0
    for i in range(n):
        h_i = step_sizes[i]
        if h_i <= 0:
            continue
        ys = np.clip(x_sol[i * k : (i + 1) * k], 0.0, 1.0)
        alloc_qty[i] = float(ys.sum() * h_i)
        benefit_achieved += float((ys * step_values[i]).sum())

    out = items_df.copy()
    out["alloc_qty"] = np.round(alloc_qty, 4)
    out["alloc_cost"] = np.round(alloc_qty * unit_costs, 4)
    out["alloc_space"] = np.round(alloc_qty * unit_spaces, 4)
    out["filled_share"] = np.where(desired > 1e-9, alloc_qty / np.maximum(desired, 1e-9), 1.0)

    # Also store step_values metadata for fair identical-objective greedy comparison
    meta = {
        "solver": "scipy.optimize.milp (HiGHS)",
        "status": str(res.message),
        "n_skus": int(n),
        "n_funded_skus": int((alloc_qty > 1e-6).sum()),
        "total_desired_qty": round(float(desired.sum()), 3),
        "total_allocated_qty": round(float(alloc_qty.sum()), 3),
        "qty_fill_share": round(float(alloc_qty.sum() / max(desired.sum(), 1e-9)), 4),
        "budget_used": round(float((alloc_qty * unit_costs).sum()), 3),
        "budget_limit": round(float(config.total_budget), 3),
        "space_used": round(float((alloc_qty * unit_spaces).sum()), 3),
        "space_limit": round(float(config.total_space), 3),
        "expected_net_benefit": round(benefit_achieved, 4),
        "_step_values": step_values,
        "_step_sizes": step_sizes,
    }
    return out, meta


def solve_greedy_priority_allocation(
    items_df: pd.DataFrame,
    config: AllocationConfig,
    step_values: np.ndarray,
    step_sizes: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Simple baseline priority rule: rank SKUs by Cu * q50 / unit_cost descending."""
    n = len(items_df)
    k = int(config.n_segments)
    unit_costs = items_df["unit_cost"].to_numpy(dtype=np.float64)
    unit_spaces = items_df["unit_space"].to_numpy(dtype=np.float64)
    desired = np.maximum(items_df["desired_qty"].to_numpy(dtype=np.float64), 0.0)
    moqs = np.maximum(items_df["moq"].to_numpy(dtype=np.float64), 0.0)
    q50 = np.maximum(items_df["q50"].to_numpy(dtype=np.float64), 0.0)
    cus = items_df["cu"].to_numpy(dtype=np.float64) if "cu" in items_df.columns else np.full(n, config.cu_default)

    priority = (cus * q50) / np.maximum(unit_costs, 1e-6)
    order = np.argsort(-priority)

    rem_budget = float(config.total_budget)
    rem_space = float(config.total_space)
    alloc_qty = np.zeros(n, dtype=np.float64)
    benefit_achieved = 0.0

    for i in order:
        if desired[i] <= 1e-9 or desired[i] < moqs[i] - 1e-12:
            continue
        max_by_b = rem_budget / max(unit_costs[i], 1e-9)
        max_by_s = rem_space / max(unit_spaces[i], 1e-9)
        take = min(desired[i], max_by_b, max_by_s)
        if take + 1e-9 < moqs[i]:
            continue  # Cannot meet MOQ
        alloc_qty[i] = take
        rem_budget -= take * unit_costs[i]
        rem_space -= take * unit_spaces[i]

        # Score on the exact same piecewise-linear objective as MILP
        h_i = step_sizes[i]
        if h_i > 0:
            left = take
            for s in range(k):
                if left <= 0:
                    break
                frac = min(1.0, left / h_i)
                benefit_achieved += frac * float(step_values[i, s])
                left -= frac * h_i

    out = items_df.copy()
    out["alloc_qty"] = np.round(alloc_qty, 4)
    out["alloc_cost"] = np.round(alloc_qty * unit_costs, 4)
    out["alloc_space"] = np.round(alloc_qty * unit_spaces, 4)

    meta = {
        "solver": "greedy_priority_rule",
        "n_skus": int(n),
        "n_funded_skus": int((alloc_qty > 1e-6).sum()),
        "total_desired_qty": round(float(desired.sum()), 3),
        "total_allocated_qty": round(float(alloc_qty.sum()), 3),
        "qty_fill_share": round(float(alloc_qty.sum() / max(desired.sum(), 1e-9)), 4),
        "budget_used": round(float((alloc_qty * unit_costs).sum()), 3),
        "budget_limit": round(float(config.total_budget), 3),
        "space_used": round(float((alloc_qty * unit_spaces).sum()), 3),
        "space_limit": round(float(config.total_space), 3),
        "expected_net_benefit": round(benefit_achieved, 4),
    }
    return out, meta
