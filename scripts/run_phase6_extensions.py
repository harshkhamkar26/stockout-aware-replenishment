"""Phase 6 Extensions:
  1. P5+ Perishable-Aware Order Cap sweep (shelf_life in {1, 2, 3, 5, 7} days)
     verifying whether capping single-batch orders fixes the Phase 4 1-2d failure mode.
  2. P6 Multi-SKU Constrained Allocation benchmark (exact HiGHS MILP vs greedy priority rule)
     under relaxed, moderate, and tight Budget + Cold-Storage Space + MOQ constraints
     across our real 400-series recommendation snapshot.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from replenishment.allocation import (
    AllocationConfig,
    solve_greedy_priority_allocation,
    solve_milp_allocation,
)
from replenishment.baselines import rolling_one_step_forecasts
from replenishment.forecasting import QUANTILES
from replenishment.policies import (
    compute_joint_order_up_to,
    make_age_aware_mc_order_up_to_policy,
    make_joint_mc_order_up_to_policy,
)
from replenishment.simulator import SimConfig, make_fixed_rop_policy, simulate_series

PROCESSED_DIR = ROOT / "data" / "processed"
AUDIT_DIR = ROOT / "data" / "audits"
CONFIG_PATH = ROOT / "configs" / "assumptions.yaml"


def run_p5_perishable_cap_benchmark(cfg: dict) -> list[dict[str, object]]:
    """Test uncapped joint MC vs per-batch capped joint MC across shelf lives 1..7d."""
    rec_train = pd.read_parquet(PROCESSED_DIR / "frn50k_subset_recovered_train.parquet")
    rec_train = rec_train.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)
    val_q = pd.read_parquet(PROCESSED_DIR / "phase4_val_quantile_preds.parquet")
    val_q = val_q.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)

    # Use Fold 3 (last 7 val days) + Fold 2 (7 warm-up days) = 14 clean out-of-sample days!
    all_dates = sorted(val_q["dt"].unique().tolist())
    assert len(all_dates) == 21
    warmup_days = 7
    window_dates = all_dates[7:]  # 2024-06-12 .. 2024-06-25 (7d warmup + 7d scored)
    panel = val_q[val_q["dt"].isin(window_dates)].copy().reset_index(drop=True)

    # Build baseline raw MA-7 aligned with window_dates (using full 90d raw history strictly causal)
    full_dates = sorted(rec_train["dt"].unique().tolist())
    start_idx = full_dates.index(window_dates[0])
    ma7_map: dict[tuple[int, int], np.ndarray] = {}
    for (sid, pid), g in rec_train.groupby(["store_id", "product_id"], sort=True):
        s_arr = g["sale_amount"].to_numpy(dtype=np.float64)
        ma7_map[(int(sid), int(pid))] = rolling_one_step_forecasts(
            s_arr, "moving_average", window=7, start_idx=start_idx
        )[start_idx : start_idx + len(window_dates)]

    scen_cfg = cfg["lead_time_scenarios"]["variable"]
    lt_vals = np.array(scen_cfg["values_days"], dtype=np.int64)
    lt_probs = np.array(scen_cfg["probabilities"], dtype=np.float64)
    q_probs = np.array(QUANTILES, dtype=np.float64)
    q_cols = [f"q{int(q * 100)}" for q in QUANTILES]
    target_q = 3.0 / 4.0

    # Precompute common random lead times & MC target levels per series
    series_data = []
    for s_idx, ((sid, pid), g) in enumerate(panel.groupby(["store_id", "product_id"], sort=True)):
        key = (int(sid), int(pid))
        rng = np.random.default_rng(420_000 + 17 * s_idx)
        lts = rng.choice(lt_vals, size=len(g), p=lt_probs)
        q_mat = g[q_cols].to_numpy(dtype=np.float64)
        mc_targets = np.array(
            [
                compute_joint_order_up_to(
                    q_probs, q_mat[i], lt_vals, lt_probs, 1, target_q, n_sims=250, seed=80000 + 20 * s_idx + i
                )
                for i in range(len(g))
            ]
        )
        series_data.append(
            (key, g["sale_amount"].to_numpy(dtype=np.float64), lts, ma7_map[key], mc_targets, g["q50"].to_numpy(), g["q75"].to_numpy())
        )

    variants = [
        ("exp1_raw_baseline", "base", None),
        ("exp4_mc_uncapped", "uncapped", None),
        ("exp4_mc_cap_1x_sl_q75", "cap_q75", 1.0),
        ("exp4_mc_cap_1x_sl_q50", "cap_q50", 1.0),
        ("exp4_mc_cap_0.75x_sl_q50", "cap_q50", 0.75),
    ]

    rows: list[dict[str, object]] = []
    for sl in cfg["shelf_life_days"]["sensitivity_values"]:
        sc = SimConfig(shelf_life_days=int(sl), shortage_cost_cu=3.0, excess_waste_cost_co=1.0, holding_cost_per_day=0.05)
        for v_name, mode, mult in variants:
            tot_d = tot_f = tot_w = tot_cost = 0.0
            for _, demand, lts, ma7, mc_t, q50, q75 in series_data:
                if mode == "base":
                    pol = make_fixed_rop_policy(ma7, 0.0, 1, 1, 0.0)
                    init_lvl = max(0.0, float(ma7[0]))
                elif mode == "uncapped":
                    pol = make_joint_mc_order_up_to_policy(mc_t)
                    init_lvl = max(0.0, float(mc_t[0]) * 0.5)
                elif mode == "cap_q75":
                    pol = make_age_aware_mc_order_up_to_policy(mc_t, q75, int(sl), float(mult))
                    init_lvl = max(0.0, min(float(mc_t[0]) * 0.5, float(q75[0]) * int(sl)))
                else:
                    pol = make_age_aware_mc_order_up_to_policy(mc_t, q50, int(sl), float(mult))
                    init_lvl = max(0.0, min(float(mc_t[0]) * 0.5, float(q50[0]) * int(sl)))

                init_age = np.zeros(int(sl), dtype=np.float64)
                init_age[0] = init_lvl
                res = simulate_series(demand, lts, pol, sc, initial_stock_by_age=init_age, score_start_idx=warmup_days)
                sm = res.summary
                tot_d += sm["total_demand"]
                tot_f += sm["total_fulfilled"]
                tot_w += sm["total_waste"]
                tot_cost += sm["total_cost"]

            rows.append(
                {
                    "shelf_life_days": int(sl),
                    "policy": v_name,
                    "fill_rate": round(tot_f / tot_d, 4) if tot_d else 1.0,
                    "waste_rate": round(tot_w / tot_f, 4) if tot_f else 0.0,
                    "cost_per_unit": round(tot_cost / tot_d, 4) if tot_d else 0.0,
                    "total_cost": round(tot_cost, 2),
                }
            )
    return rows


def run_p6_constrained_benchmark() -> list[dict[str, object]]:
    """Benchmark exact HiGHS MILP vs greedy priority rule on real 400-series recommendations."""
    recs = pd.read_parquet(PROCESSED_DIR / "phase5_recommendations.parquet")
    val_q = pd.read_parquet(PROCESSED_DIR / "phase4_val_quantile_preds.parquet")
    latest_dt = str(recs["date"].iloc[0])

    # Merge inner quantiles q25/q75 from latest validation day
    inner_q = val_q[val_q["dt"] == latest_dt][["store_id", "product_id", "q25", "q75"]].drop_duplicates()
    sub = recs[recs["scenario"] == "variable"].merge(inner_q, on=["store_id", "product_id"], how="left")

    # Attach explicitly labeled simulated unit cost, cold-storage space, and MOQ assumptions
    rng = np.random.default_rng(2026)
    items = pd.DataFrame(
        {
            "store_id": sub["store_id"].to_numpy(),
            "product_id": sub["product_id"].to_numpy(),
            "desired_qty": sub["recommended_order_qty"].to_numpy(dtype=np.float64),
            "unit_cost": np.round(rng.uniform(0.8, 3.5, size=len(sub)), 3),
            "unit_space": np.round(rng.uniform(0.5, 2.0, size=len(sub)), 3),
            "moq": np.where(sub["recommended_order_qty"].to_numpy() >= 0.4, 0.4, 0.0),
            "inv_position": sub["inventory_position"].to_numpy(dtype=np.float64),
            "q10": sub["demand_q10"].to_numpy(dtype=np.float64),
            "q25": sub["q25"].to_numpy(dtype=np.float64),
            "q50": sub["demand_q50"].to_numpy(dtype=np.float64),
            "q75": sub["q75"].to_numpy(dtype=np.float64),
            "q90": sub["demand_q90"].to_numpy(dtype=np.float64),
        }
    )
    unconstrained_budget = float((items["desired_qty"] * items["unit_cost"]).sum())
    unconstrained_space = float((items["desired_qty"] * items["unit_space"]).sum())

    tightness_levels = [
        ("relaxed_100pct", 1.00, 1.00),
        ("moderate_70b_75s", 0.70, 0.75),
        ("tight_45b_50s", 0.45, 0.50),
        ("crisis_30b_35s", 0.30, 0.35),
    ]

    results: list[dict[str, object]] = []
    for label, b_frac, s_frac in tightness_levels:
        cfg = AllocationConfig(
            total_budget=unconstrained_budget * b_frac,
            total_space=unconstrained_space * s_frac,
            cu_default=3.0,
            co_default=1.0,
            n_segments=5,
        )
        _, m_meta = solve_milp_allocation(items, cfg)
        _, g_meta = solve_greedy_priority_allocation(items, cfg, m_meta["_step_values"], m_meta["_step_sizes"])

        milp_ben = float(m_meta["expected_net_benefit"])
        greedy_ben = float(g_meta["expected_net_benefit"])
        lift_pct = ((milp_ben / greedy_ben) - 1.0) * 100.0 if greedy_ben > 0 else 0.0

        for meta in (g_meta, m_meta):
            results.append(
                {
                    "constraint_regime": label,
                    "solver": meta["solver"],
                    "n_funded_skus": meta["n_funded_skus"],
                    "qty_fill_share": meta["qty_fill_share"],
                    "budget_used": meta["budget_used"],
                    "budget_limit": meta["budget_limit"],
                    "space_used": meta["space_used"],
                    "space_limit": meta["space_limit"],
                    "expected_net_benefit": meta["expected_net_benefit"],
                    "milp_lift_vs_greedy_pct": round(lift_pct, 2) if "milp" in str(meta["solver"]) else 0.0,
                }
            )
    return results


def main() -> int:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))

    print("[Phase 6] 1/2 Running P5+ perishable-aware order-cap sweep (variable supply, Fold 3)...")
    p5_rows = run_p5_perishable_cap_benchmark(cfg)
    p5_df = pd.DataFrame(p5_rows)
    p5_df.to_csv(AUDIT_DIR / "phase6_p5_cap_sweep.csv", index=False)

    print("[Phase 6] 2/2 Running P6 multi-SKU constrained allocation (HiGHS MILP vs greedy priority)...")
    p6_rows = run_p6_constrained_benchmark()
    p6_df = pd.DataFrame(p6_rows)
    p6_df.to_csv(AUDIT_DIR / "phase6_p6_allocation.csv", index=False)

    summary = {"p5_perishable_cap_sweep": p5_rows, "p6_constrained_allocation": p6_rows}
    (AUDIT_DIR / "phase6_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== P5+ Perishable-Aware Order Cap (variable supply, shelf life 1..7d) ===")
    print(p5_df.to_string(index=False))
    print("\n=== P6 Multi-SKU Constrained Allocation (400 SKUs, Budget + Space + MOQ) ===")
    print(p6_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
