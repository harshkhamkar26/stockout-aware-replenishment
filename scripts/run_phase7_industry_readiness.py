"""Phase 7: Industry-readiness benchmark (P8 markdown rescue, P9 ESG waste footprint, P10 case-pack rounding).

Builds directly on our Phase 4/6 clean 400-series panel (`variable` supply, Fold 3, 7d warm-up).
Every monetary, markdown, emissions, and case-pack value is an EXPLICIT simulation assumption.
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

from replenishment.baselines import rolling_one_step_forecasts
from replenishment.forecasting import QUANTILES
from replenishment.industry_extensions import (
    MarkdownPolicy,
    compute_waste_emissions,
    evaluate_markdown_rescue,
    make_case_pack_policy,
)
from replenishment.policies import (
    compute_joint_order_up_to,
    make_age_aware_mc_order_up_to_policy,
)
from replenishment.simulator import SimConfig, make_fixed_rop_policy, simulate_series

PROCESSED_DIR = ROOT / "data" / "processed"
AUDIT_DIR = ROOT / "data" / "audits"
CONFIG_PATH = ROOT / "configs" / "assumptions.yaml"


def main() -> int:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))

    rec_train = pd.read_parquet(PROCESSED_DIR / "frn50k_subset_recovered_train.parquet").sort_values(
        ["store_id", "product_id", "dt"]
    ).reset_index(drop=True)
    val_q = pd.read_parquet(PROCESSED_DIR / "phase4_val_quantile_preds.parquet").sort_values(
        ["store_id", "product_id", "dt"]
    ).reset_index(drop=True)

    all_dates = sorted(val_q["dt"].unique().tolist())
    window_dates = all_dates[7:]  # 7d warm-up + 7d scored (Fold 3)
    warmup_days = 7
    panel = val_q[val_q["dt"].isin(window_dates)].copy().reset_index(drop=True)

    full_dates = sorted(rec_train["dt"].unique().tolist())
    start_idx = full_dates.index(window_dates[0])
    ma7_map = {}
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

    series_data = []
    for s_idx, ((sid, pid), g) in enumerate(panel.groupby(["store_id", "product_id"], sort=True)):
        key = (int(sid), int(pid))
        rng = np.random.default_rng(420_000 + 17 * s_idx)
        lts = rng.choice(lt_vals, size=len(g), p=lt_probs)
        q_mat = g[q_cols].to_numpy(dtype=np.float64)
        mc_t = np.array(
            [
                compute_joint_order_up_to(
                    q_probs, q_mat[i], lt_vals, lt_probs, 1, 0.75, n_sims=250, seed=80000 + 20 * s_idx + i
                )
                for i in range(len(g))
            ]
        )
        series_data.append((key, g["sale_amount"].to_numpy(dtype=np.float64), lts, ma7_map[key], mc_t, g["q50"].to_numpy()))

    md_pol = MarkdownPolicy(salvage_fraction_of_co=0.55, clearance_sell_through_rate=0.65)
    rows: list[dict[str, object]] = []

    for sl in [1, 2, 3]:
        sc = SimConfig(shelf_life_days=sl, shortage_cost_cu=3.0, excess_waste_cost_co=1.0, holding_cost_per_day=0.05)
        variants = [
            ("baseline_ma7", "base", None, False),
            ("smart_capped_continuous", "cap", None, False),
            ("smart_capped_casepack_0.5", "cap", 0.5, False),
            ("smart_capped_casepack_1.0", "cap", 1.0, False),
            ("smart_capped_plus_markdown", "cap", None, True),
        ]
        for label, mode, pack_sz, use_md in variants:
            tot_d = tot_f = tot_w = tot_cost = tot_md_save = 0.0
            for _, demand, lts, ma7, mc_t, q50 in series_data:
                if mode == "base":
                    pol = make_fixed_rop_policy(ma7, 0.0, 1, 1, 0.0)
                    init_lvl = max(0.0, float(ma7[0]))
                else:
                    pol = make_age_aware_mc_order_up_to_policy(mc_t, q50, sl, 1.0)
                    init_lvl = max(0.0, min(float(mc_t[0]) * 0.5, float(q50[0]) * sl))
                if pack_sz is not None:
                    pol = make_case_pack_policy(pol, case_pack_size=pack_sz, round_up_threshold=0.35)
                init_age = np.zeros(sl, dtype=np.float64)
                init_age[0] = init_lvl
                res = simulate_series(demand, lts, pol, sc, initial_stock_by_age=init_age, score_start_idx=warmup_days)
                sm = res.summary
                tot_d += sm["total_demand"]
                tot_f += sm["total_fulfilled"]
                tot_w += sm["total_waste"]
                tot_cost += sm["total_cost"]
                if use_md:
                    md_res = evaluate_markdown_rescue(sm["total_waste"], sc.excess_waste_cost_co, md_pol)
                    tot_md_save += md_res["cost_saved"]

            dumped = tot_w * (1.0 - md_pol.clearance_sell_through_rate) if use_md else tot_w
            em = compute_waste_emissions(dumped)
            adj_cost = tot_cost - tot_md_save
            rows.append(
                {
                    "shelf_life_days": sl,
                    "policy": label,
                    "fill_rate": round(tot_f / tot_d, 4) if tot_d else 1.0,
                    "expiring_units": round(tot_w, 2),
                    "dumped_units": round(dumped, 2),
                    "co2e_kg_est": round(em["co2e_kg"], 1),
                    "water_liters_est": round(em["water_liters"], 0),
                    "total_cost": round(adj_cost, 2),
                    "markdown_saving": round(tot_md_save, 2),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(AUDIT_DIR / "phase7_industry_readiness.csv", index=False)
    (AUDIT_DIR / "phase7_summary.json").write_text(
        json.dumps(
            {
                "assumptions_note": (
                    "All markdown salvage (55% of Co, 65% sell-through), CO2e (1.6 kg/unit), "
                    "water (180 L/unit), and case-pack (0.5 / 1.0) values are illustrative simulation assumptions."
                ),
                "results": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("=== Phase 7 Industry Readiness (P8 Markdown · P9 ESG · P10 Case Packs) ===")
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
