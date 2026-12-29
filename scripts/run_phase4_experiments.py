"""Phase 4: Central 4-step ablation experiment (P2, P3, P5) + sensitivity + final holdout.

Central experiment (changes ONE layer at a time):
  1. exp1_raw_baseline             : Raw sales + MA-7 + fixed-LT ROP (L=1, z=0)
  2. exp2_rec_baseline             : Recovered demand + MA-7 + fixed-LT ROP (L=1, z=0)
  3. exp3_rec_quantile_baseline    : Recovered demand + LGBM q75 + fixed-LT ROP (L=1)
     (plus exp3b_rec_lgbm_point    : Recovered demand + LGBM Tweedie point + fixed-LT ROP)
  4. exp4_rec_quantile_uncertainty : Recovered demand + LGBM quantiles + joint (D, L) MC order-up-to

Evaluation discipline:
  - 3 rolling 7-day validation folds inside train (`idx 69..89`).
  - Forecast accuracy & quantile metrics scored STRICTLY on uncensored days.
  - Inventory simulation scored BOTH on all 400 series (vs observed sales, conservative)
    AND on completely uncensored 7-day series-fold windows (zero circularity!).
  - Sensitivity sweeps: Cu/Co in {2, 3, 5, 9} and shelf_life in {1, 2, 3, 5, 7} days.
  - Final out-of-time evaluation run ONCE on untouched `frn50k_subset_eval.parquet`.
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
from replenishment.forecasting import (
    QUANTILES,
    build_daily_features,
    fit_and_predict_lgbm_quantiles,
)
from replenishment.metrics import (
    compute_point_metrics,
    interval_coverage,
    pinball_loss,
)
from replenishment.policies import (
    compute_joint_order_up_to,
    make_direct_quantile_rop_policy,
    make_joint_mc_order_up_to_policy,
)
from replenishment.simulator import SimConfig, make_fixed_rop_policy, simulate_series

PROCESSED_DIR = ROOT / "data" / "processed"
AUDIT_DIR = ROOT / "data" / "audits"
CONFIG_PATH = ROOT / "configs" / "assumptions.yaml"


def _sample_lt(rng: np.random.Generator, n: int, vals: list[int], probs: list[float]) -> np.ndarray:
    return rng.choice(np.array(vals, dtype=np.int64), size=n, p=np.array(probs, dtype=np.float64))


def _precompute_mc_targets(
    q_mat: np.ndarray,
    lt_vals: list[int],
    lt_probs: list[float],
    review_period: int,
    target_q: float,
    n_sims: int = 300,
    seed_offset: int = 0,
) -> np.ndarray:
    q_probs = np.array(QUANTILES, dtype=np.float64)
    lt_v = np.array(lt_vals, dtype=np.int64)
    lt_p = np.array(lt_probs, dtype=np.float64)
    out = np.zeros(len(q_mat), dtype=np.float64)
    for i in range(len(q_mat)):
        out[i] = compute_joint_order_up_to(
            q_probs=q_probs,
            q_vals=q_mat[i],
            lead_time_values=lt_v,
            lead_time_probs=lt_p,
            review_period_days=review_period,
            target_quantile=target_q,
            n_sims=n_sims,
            seed=seed_offset + i,
        )
    return out


def _run_policy_across_panel(
    panel_df: pd.DataFrame,
    series_keys: list[tuple[int, int]],
    target_array_map: dict[tuple[int, int], np.ndarray],
    lt_map: dict[tuple[int, int], np.ndarray],
    policy_mode: str,
    sim_cfg: SimConfig,
    warmup_days: int,
    filter_keys: set[tuple[int, int]] | None = None,
) -> dict[str, float]:
    """Run one policy across all series (with warm-up) and aggregate decision metrics."""
    tot_demand = tot_fulfilled = tot_shortage = tot_waste = 0.0
    tot_short_c = tot_waste_c = tot_hold_c = tot_cost = 0.0
    oos_days = scored_days = 0

    grouped = {k: g for k, g in panel_df.groupby(["store_id", "product_id"], sort=True)}
    for key in series_keys:
        if filter_keys is not None and key not in filter_keys:
            continue
        g = grouped[key]
        demand = g["sale_amount"].to_numpy(dtype=np.float64)
        vals = target_array_map[key]
        lts = lt_map[key]

        if policy_mode == "rop_point":
            policy = make_fixed_rop_policy(
                vals, daily_std=0.0, fixed_lead_time_days=1,
                review_period_days=sim_cfg.review_period_days, service_z=0.0,
            )
            init_lvl = max(0.0, float(vals[0]))
        elif policy_mode == "rop_quantile":
            policy = make_direct_quantile_rop_policy(
                vals, fixed_lead_time_days=1, review_period_days=sim_cfg.review_period_days,
            )
            init_lvl = max(0.0, float(vals[0]))
        elif policy_mode == "joint_mc":
            policy = make_joint_mc_order_up_to_policy(vals)
            init_lvl = max(0.0, float(vals[0]) * 0.5)
        else:
            raise ValueError(policy_mode)

        init_age = np.zeros(sim_cfg.shelf_life_days, dtype=np.float64)
        init_age[0] = init_lvl

        res = simulate_series(
            demand=demand,
            lead_times=lts,
            policy_fn=policy,
            config=sim_cfg,
            initial_stock_by_age=init_age,
            score_start_idx=warmup_days,
        )
        sm = res.summary
        tot_demand += sm["total_demand"]
        tot_fulfilled += sm["total_fulfilled"]
        tot_shortage += sm["total_shortage"]
        tot_waste += sm["total_waste"]
        tot_short_c += sm["shortage_cost"]
        tot_waste_c += sm["waste_cost"]
        tot_hold_c += sm["holding_cost"]
        tot_cost += sm["total_cost"]
        scored_days += int(sm["n_scored_days"])
        oos_days += int((res.daily.iloc[warmup_days:]["shortage"] > 1e-9).sum())

    return {
        "n_scored_days": scored_days,
        "total_demand": tot_demand,
        "fill_rate": (tot_fulfilled / tot_demand) if tot_demand > 0 else 1.0,
        "stockout_day_rate": (oos_days / scored_days) if scored_days > 0 else 0.0,
        "waste_rate": (tot_waste / tot_fulfilled) if tot_fulfilled > 0 else 0.0,
        "waste_units": tot_waste,
        "shortage_units": tot_shortage,
        "shortage_cost": tot_short_c,
        "waste_cost": tot_waste_c,
        "holding_cost": tot_hold_c,
        "total_cost": tot_cost,
        "cost_per_unit_demand": (tot_cost / tot_demand) if tot_demand > 0 else 0.0,
    }


def _aggregate_fold_metrics(fold_results: list[dict[str, float]]) -> dict[str, float]:
    keys_sum = [
        "n_scored_days", "total_demand", "waste_units", "shortage_units",
        "shortage_cost", "waste_cost", "holding_cost", "total_cost",
    ]
    agg = {k: sum(r[k] for r in fold_results) for k in keys_sum}
    tot_d = agg["total_demand"]
    tot_ful = tot_d - agg["shortage_units"]
    agg["fill_rate"] = (tot_ful / tot_d) if tot_d > 0 else 1.0
    agg["waste_rate"] = (agg["waste_units"] / tot_ful) if tot_ful > 0 else 0.0
    agg["stockout_day_rate"] = sum(r["stockout_day_rate"] * r["n_scored_days"] for r in fold_results) / max(agg["n_scored_days"], 1)
    agg["cost_per_unit_demand"] = (agg["total_cost"] / tot_d) if tot_d > 0 else 0.0
    return agg


def _score_forecast_bundle(
    name: str,
    df: pd.DataFrame,
    point_pred: np.ndarray,
    q_mat: np.ndarray | None,
) -> dict[str, object]:
    unc = df["stock_hour6_22_cnt"].to_numpy() == 0
    y_unc = df["sale_amount"].to_numpy(dtype=np.float64)[unc]
    pt_unc = point_pred[unc]
    m = compute_point_metrics(y_unc, pt_unc)
    row: dict[str, object] = {
        "model": name,
        "n_uncensored_obs": int(unc.sum()),
        "wape": round(m["wape"], 4),
        "bias": round(m["bias"], 4),
        "mae": round(m["mae"], 4),
        "rmse": round(m["rmse"], 4),
    }
    if q_mat is not None:
        qu = q_mat[unc]
        for j, q in enumerate(QUANTILES):
            row[f"pinball_q{int(q * 100)}"] = round(pinball_loss(y_unc, qu[:, j], q), 4)
        row["coverage_80pct"] = round(interval_coverage(y_unc, qu[:, 0], qu[:, 4]), 4)
    return row


def main() -> int:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))

    rec_train = pd.read_parquet(PROCESSED_DIR / "frn50k_subset_recovered_train.parquet")
    rec_train = rec_train.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)
    eval_raw = pd.read_parquet(PROCESSED_DIR / "frn50k_subset_eval.parquet")
    eval_raw = eval_raw.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)

    all_dates = sorted(rec_train["dt"].unique().tolist())
    assert len(all_dates) == 90
    val_len = int(cfg["splits"]["validation_fold_days"])
    n_folds = int(cfg["splits"]["num_rolling_folds"])
    warmup_days = 7

    folds = []
    for k in range(n_folds, 0, -1):
        end_idx = len(all_dates) - (k - 1) * val_len
        start_idx = end_idx - val_len
        folds.append((start_idx, end_idx, all_dates[start_idx], all_dates[end_idx - 1]))

    sim_cfg = SimConfig(
        shelf_life_days=int(cfg["shelf_life_days"]["default"]),
        shortage_cost_cu=float(cfg["costs"]["shortage_cost_cu"]),
        excess_waste_cost_co=float(cfg["costs"]["excess_waste_cost_co"]),
        holding_cost_per_day=float(cfg["costs"]["holding_cost_per_day"]),
        review_period_days=int(cfg["review_period_days"]),
    )
    target_q = sim_cfg.shortage_cost_cu / (sim_cfg.shortage_cost_cu + sim_cfg.excess_waste_cost_co)
    q75_idx = QUANTILES.index(0.75)
    q50_idx = QUANTILES.index(0.50)

    print(f"[Phase 4] Default target quantile Cu/(Cu+Co) = {target_q:.4f}, shelf_life = {sim_cfg.shelf_life_days}d")

    # Build causal feature tables for RAW and RECOVERED targets (strictly shift(1)!)
    feat_raw = build_daily_features(rec_train, "sale_amount")
    feat_rec = build_daily_features(rec_train, "recovered_sale_amount")

    series_keys = sorted(
        [(int(s), int(p)) for s, p in rec_train[["store_id", "product_id"]].drop_duplicates().to_numpy()]
    )

    # Precompute rolling MA-7 predictions (raw and recovered) across entire 90d timeline
    ma7_raw_map: dict[tuple[int, int], np.ndarray] = {}
    ma7_rec_map: dict[tuple[int, int], np.ndarray] = {}
    for (sid, pid), g in rec_train.groupby(["store_id", "product_id"], sort=True):
        k = (int(sid), int(pid))
        ma7_raw_map[k] = rolling_one_step_forecasts(
            g["sale_amount"].to_numpy(dtype=np.float64), "moving_average", window=7, start_idx=1
        )
        ma7_rec_map[k] = rolling_one_step_forecasts(
            g["recovered_sale_amount"].to_numpy(dtype=np.float64), "moving_average", window=7, start_idx=1
        )
        ma7_raw_map[k][0] = float(g["sale_amount"].iloc[0])
        ma7_rec_map[k][0] = float(g["recovered_sale_amount"].iloc[0])

    # Train rolling LightGBM quantile + point models for each fold (strictly date < val_start)
    print("[Phase 4] Training rolling-origin LightGBM quantile & point models (raw & recovered)...")
    fold_preds_store: list[pd.DataFrame] = []
    q_rec_all_rows: list[pd.DataFrame] = []
    q_raw_all_rows: list[pd.DataFrame] = []

    for f_idx, (s, e, d0, d1) in enumerate(folds):
        w_start = s - warmup_days
        w_dt = all_dates[w_start]
        e_dt = all_dates[e - 1]
        print(f"  Fold {f_idx + 1}: train < {d0}, val {d0} .. {d1} (warm-up from {w_dt})")

        # Strictly train on dates < val_start (or < warm-up start so warm-up predictions are out-of-sample!)
        tr_rec = feat_rec[feat_rec["dt"] < w_dt]
        pr_rec = feat_rec[(feat_rec["dt"] >= w_dt) & (feat_rec["dt"] <= e_dt)].copy().reset_index(drop=True)
        q_rec, pt_rec = fit_and_predict_lgbm_quantiles(tr_rec, pr_rec, "recovered_sale_amount", random_state=42 + f_idx * 10)

        tr_raw = feat_raw[feat_raw["dt"] < w_dt]
        pr_raw = feat_raw[(feat_raw["dt"] >= w_dt) & (feat_raw["dt"] <= e_dt)].copy().reset_index(drop=True)
        q_raw, pt_raw = fit_and_predict_lgbm_quantiles(tr_raw, pr_raw, "sale_amount", random_state=142 + f_idx * 10)

        for j, q in enumerate(QUANTILES):
            pr_rec[f"q{int(q * 100)}"] = q_rec[:, j]
            pr_raw[f"q{int(q * 100)}"] = q_raw[:, j]
        pr_rec["lgbm_point"] = pt_rec
        pr_rec["fold"] = f_idx + 1
        pr_rec["is_val"] = (pr_rec["dt"] >= d0).astype(np.int8)

        pr_raw["lgbm_point"] = pt_raw
        pr_raw["fold"] = f_idx + 1
        pr_raw["is_val"] = (pr_raw["dt"] >= d0).astype(np.int8)

        q_rec_all_rows.append(pr_rec)
        q_raw_all_rows.append(pr_raw)

        # Save val-only slice for Phase 5 (drift monitoring + conformal calibration + dashboard)
        fold_preds_store.append(pr_rec[pr_rec["is_val"] == 1].copy())

    val_q_rec_df = pd.concat(fold_preds_store, ignore_index=True)
    val_q_rec_df.to_parquet(PROCESSED_DIR / "phase4_val_quantile_preds.parquet", index=False)

    # 1. Forecast comparison on uncensored validation days across ALL 3 rolling folds
    val_raw_all = pd.concat([d[d["is_val"] == 1] for d in q_raw_all_rows], ignore_index=True)
    val_rec_all = val_q_rec_df

    ma7_raw_val = np.array(
        [
            ma7_raw_map[(int(r.store_id), int(r.product_id))][all_dates.index(r.dt)]
            for r in val_raw_all.itertuples()
        ]
    )
    ma7_rec_val = np.array(
        [
            ma7_rec_map[(int(r.store_id), int(r.product_id))][all_dates.index(r.dt)]
            for r in val_rec_all.itertuples()
        ]
    )
    q_cols = [f"q{int(q * 100)}" for q in QUANTILES]

    forecast_rows = [
        _score_forecast_bundle("ma7_raw", val_raw_all, ma7_raw_val, None),
        _score_forecast_bundle("ma7_recovered", val_rec_all, ma7_rec_val, None),
        _score_forecast_bundle("lgbm_point_raw", val_raw_all, val_raw_all["lgbm_point"].to_numpy(), None),
        _score_forecast_bundle("lgbm_point_recovered", val_rec_all, val_rec_all["lgbm_point"].to_numpy(), None),
        _score_forecast_bundle("lgbm_q50_raw", val_raw_all, val_raw_all["q50"].to_numpy(), val_raw_all[q_cols].to_numpy()),
        _score_forecast_bundle("lgbm_q50_recovered", val_rec_all, val_rec_all["q50"].to_numpy(), val_rec_all[q_cols].to_numpy()),
        _score_forecast_bundle("lgbm_q75_recovered", val_rec_all, val_rec_all["q75"].to_numpy(), val_rec_all[q_cols].to_numpy()),
    ]
    fc_df = pd.DataFrame(forecast_rows)
    fc_df.to_csv(AUDIT_DIR / "phase4_forecast_metrics.csv", index=False)

    # 2. Central 4-step ablation across calm, variable, disrupted lead-time scenarios
    print("[Phase 4] Running central 4-step ablation across calm / variable / disrupted...")
    scenarios = cfg["lead_time_scenarios"]
    scen_seeds = {"calm": 0, "variable": 1000, "disrupted": 2000}

    # Build common random lead times per (scenario, fold, series)
    common_lts: dict[tuple[str, int], dict[tuple[int, int], np.ndarray]] = {}
    for scen_name, scen_cfg in scenarios.items():
        lt_vals = [int(v) for v in scen_cfg["values_days"]]
        lt_probs = [float(p) for p in scen_cfg["probabilities"]]
        for f_idx, (s, e, _, _) in enumerate(folds):
            span = e - (s - warmup_days)
            lt_map: dict[tuple[int, int], np.ndarray] = {}
            for s_idx, key in enumerate(series_keys):
                rng = np.random.default_rng(100_000 * f_idx + 17 * s_idx + scen_seeds[scen_name])
                lt_map[key] = _sample_lt(rng, span, lt_vals, lt_probs)
            common_lts[(scen_name, f_idx)] = lt_map

    # Identify completely uncensored 7-day series-fold windows (zero circularity!)
    clean_fold_keys: list[set[tuple[int, int]]] = []
    for f_idx, (s, e, d0, d1) in enumerate(folds):
        f_df = rec_train[(rec_train["dt"] >= d0) & (rec_train["dt"] <= d1)]
        ck = {
            (int(sid), int(pid))
            for (sid, pid), g in f_df.groupby(["store_id", "product_id"])
            if (g["stock_hour6_22_cnt"] == 0).all()
        }
        clean_fold_keys.append(ck)
    print(f"  Clean 7d fully in-stock series-folds: {[len(c) for c in clean_fold_keys]} (total {sum(len(c) for c in clean_fold_keys)} / 1,200)")

    ablation_rows: list[dict[str, object]] = []
    mc_targets_cache: dict[tuple[str, int, float], dict[tuple[int, int], np.ndarray]] = {}

    for scen_name, scen_cfg in scenarios.items():
        lt_vals = [int(v) for v in scen_cfg["values_days"]]
        lt_probs = [float(p) for p in scen_cfg["probabilities"]]

        exps = [
            "exp1_raw_baseline",
            "exp2_rec_baseline",
            "exp3a_rec_lgbm_point_rop",
            "exp3_rec_quantile_baseline",
            "exp4_rec_quantile_uncertainty",
            "exp4_raw_quantile_uncertainty",
        ]
        for exp_name in exps:
            fold_all_res = []
            fold_clean_res = []
            for f_idx, (s, e, _, _) in enumerate(folds):
                w_start = s - warmup_days
                pr_rec = q_rec_all_rows[f_idx]
                pr_raw = q_raw_all_rows[f_idx]
                lt_map = common_lts[(scen_name, f_idx)]

                if exp_name == "exp1_raw_baseline":
                    t_map = {k: ma7_raw_map[k][w_start:e] for k in series_keys}
                    mode, panel = "rop_point", pr_raw
                elif exp_name == "exp2_rec_baseline":
                    t_map = {k: ma7_rec_map[k][w_start:e] for k in series_keys}
                    mode, panel = "rop_point", pr_rec
                elif exp_name == "exp3a_rec_lgbm_point_rop":
                    t_map = {(int(sid), int(pid)): g["lgbm_point"].to_numpy() for (sid, pid), g in pr_rec.groupby(["store_id", "product_id"])}
                    mode, panel = "rop_point", pr_rec
                elif exp_name == "exp3_rec_quantile_baseline":
                    t_map = {(int(sid), int(pid)): g["q75"].to_numpy() for (sid, pid), g in pr_rec.groupby(["store_id", "product_id"])}
                    mode, panel = "rop_quantile", pr_rec
                elif exp_name == "exp4_rec_quantile_uncertainty":
                    t_map = {}
                    for s_idx, ((sid, pid), g) in enumerate(pr_rec.groupby(["store_id", "product_id"], sort=True)):
                        t_map[(int(sid), int(pid))] = _precompute_mc_targets(
                            g[q_cols].to_numpy(), lt_vals, lt_probs, sim_cfg.review_period_days,
                            target_q, n_sims=300, seed_offset=50000 * f_idx + 100 * s_idx,
                        )
                    mc_targets_cache[(scen_name, f_idx, target_q)] = t_map
                    mode, panel = "joint_mc", pr_rec
                elif exp_name == "exp4_raw_quantile_uncertainty":
                    t_map = {}
                    for s_idx, ((sid, pid), g) in enumerate(pr_raw.groupby(["store_id", "product_id"], sort=True)):
                        t_map[(int(sid), int(pid))] = _precompute_mc_targets(
                            g[q_cols].to_numpy(), lt_vals, lt_probs, sim_cfg.review_period_days,
                            target_q, n_sims=300, seed_offset=50000 * f_idx + 100 * s_idx,
                        )
                    mode, panel = "joint_mc", pr_raw
                else:
                    raise ValueError(exp_name)

                fold_all_res.append(_run_policy_across_panel(panel, series_keys, t_map, lt_map, mode, sim_cfg, warmup_days))
                fold_clean_res.append(_run_policy_across_panel(panel, series_keys, t_map, lt_map, mode, sim_cfg, warmup_days, filter_keys=clean_fold_keys[f_idx]))

            agg_all = _aggregate_fold_metrics(fold_all_res)
            agg_clean = _aggregate_fold_metrics(fold_clean_res)
            for lens_name, agg in [("all_series_observed_sales", agg_all), ("clean_7d_uncensored_only", agg_clean)]:
                ablation_rows.append(
                    {
                        "scenario": scen_name,
                        "experiment": exp_name,
                        "eval_lens": lens_name,
                        "n_scored_days": int(agg["n_scored_days"]),
                        "fill_rate": round(agg["fill_rate"], 4),
                        "stockout_day_rate": round(agg["stockout_day_rate"], 4),
                        "waste_rate": round(agg["waste_rate"], 4),
                        "shortage_cost": round(agg["shortage_cost"], 2),
                        "waste_cost": round(agg["waste_cost"], 2),
                        "holding_cost": round(agg["holding_cost"], 2),
                        "total_cost": round(agg["total_cost"], 2),
                        "cost_per_unit_demand": round(agg["cost_per_unit_demand"], 4),
                    }
                )

    ab_df = pd.DataFrame(ablation_rows)
    ab_df.to_csv(AUDIT_DIR / "phase4_central_ablation.csv", index=False)

    # 3. Sensitivity analysis (P2 Cu/Co ratio & P5 shelf life) on variable supply scenario
    print("[Phase 4] Running sensitivity sweeps (Cu/Co ratio & shelf life)...")
    sens_rows: list[dict[str, object]] = []
    scen_name = "variable"
    lt_vals = [int(v) for v in scenarios[scen_name]["values_days"]]
    lt_probs = [float(p) for p in scenarios[scen_name]["probabilities"]]

    for ratio in cfg["costs"]["sensitivity_cu_co_ratios"]:
        cu_val = float(ratio)
        tq = cu_val / (cu_val + 1.0)
        sc = SimConfig(shelf_life_days=3, shortage_cost_cu=cu_val, excess_waste_cost_co=1.0, holding_cost_per_day=0.05)
        f_base, f_mc = [], []
        for f_idx, (s, e, _, _) in enumerate(folds):
            w_start = s - warmup_days
            pr_rec = q_rec_all_rows[f_idx]
            lt_map = common_lts[(scen_name, f_idx)]
            t_base = {k: ma7_raw_map[k][w_start:e] for k in series_keys}
            t_mc = {
                (int(sid), int(pid)): _precompute_mc_targets(
                    g[q_cols].to_numpy(), lt_vals, lt_probs, 1, tq, n_sims=250, seed_offset=70000 * f_idx + 100 * s_idx
                )
                for s_idx, ((sid, pid), g) in enumerate(pr_rec.groupby(["store_id", "product_id"], sort=True))
            }
            f_base.append(_run_policy_across_panel(pr_rec, series_keys, t_base, lt_map, "rop_point", sc, warmup_days))
            f_mc.append(_run_policy_across_panel(pr_rec, series_keys, t_mc, lt_map, "joint_mc", sc, warmup_days))
        for pol, fr in [("exp1_raw_baseline", f_base), ("exp4_rec_quantile_uncertainty", f_mc)]:
            ag = _aggregate_fold_metrics(fr)
            sens_rows.append({
                "sweep": "cu_co_ratio", "param_value": cu_val, "target_quantile": round(tq, 4),
                "policy": pol, "fill_rate": round(ag["fill_rate"], 4), "waste_rate": round(ag["waste_rate"], 4),
                "cost_per_unit_demand": round(ag["cost_per_unit_demand"], 4), "total_cost": round(ag["total_cost"], 2),
            })

    for sl in cfg["shelf_life_days"]["sensitivity_values"]:
        sc = SimConfig(shelf_life_days=int(sl), shortage_cost_cu=3.0, excess_waste_cost_co=1.0, holding_cost_per_day=0.05)
        f_base, f_mc = [], []
        for f_idx, (s, e, _, _) in enumerate(folds):
            w_start = s - warmup_days
            pr_rec = q_rec_all_rows[f_idx]
            lt_map = common_lts[(scen_name, f_idx)]
            t_base = {k: ma7_raw_map[k][w_start:e] for k in series_keys}
            t_mc = mc_targets_cache[(scen_name, f_idx, target_q)]
            f_base.append(_run_policy_across_panel(pr_rec, series_keys, t_base, lt_map, "rop_point", sc, warmup_days))
            f_mc.append(_run_policy_across_panel(pr_rec, series_keys, t_mc, lt_map, "joint_mc", sc, warmup_days))
        for pol, fr in [("exp1_raw_baseline", f_base), ("exp4_rec_quantile_uncertainty", f_mc)]:
            ag = _aggregate_fold_metrics(fr)
            sens_rows.append({
                "sweep": "shelf_life_days", "param_value": float(sl), "target_quantile": round(target_q, 4),
                "policy": pol, "fill_rate": round(ag["fill_rate"], 4), "waste_rate": round(ag["waste_rate"], 4),
                "cost_per_unit_demand": round(ag["cost_per_unit_demand"], 4), "total_cost": round(ag["total_cost"], 2),
            })

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(AUDIT_DIR / "phase4_sensitivity.csv", index=False)

    # 4. FINAL UNTOUCHED HOLDOUT CHECK (`eval.parquet`: 2024-06-26 .. 2024-07-02)
    print("[Phase 4] Running ONE final evaluation on untouched eval.parquet holdout (2024-06-26 .. 2024-07-02)...")
    # Concatenate last 28 days of train (for causal lags & 7d warm-up) + eval (7 days)
    common_cols = [c for c in eval_raw.columns if c in rec_train.columns]
    eval_ext = eval_raw[common_cols].copy()
    eval_ext["recovered_sale_amount"] = np.nan  # Never peek at eval stockouts to recover eval target!
    combined_raw = pd.concat([rec_train[common_cols], eval_ext[common_cols]], ignore_index=True)
    feat_eval_raw = build_daily_features(combined_raw, "sale_amount")

    eval_start_dt = str(eval_raw["dt"].min())
    warmup_start_dt = all_dates[-warmup_days]
    tr_final_raw = feat_eval_raw[feat_eval_raw["dt"] < warmup_start_dt]
    pr_final_raw = feat_eval_raw[feat_eval_raw["dt"] >= warmup_start_dt].copy().reset_index(drop=True)
    q_hold_raw, pt_hold_raw = fit_and_predict_lgbm_quantiles(tr_final_raw, pr_final_raw, "sale_amount", random_state=777)
    for j, q in enumerate(QUANTILES):
        pr_final_raw[f"q{int(q * 100)}"] = q_hold_raw[:, j]
    pr_final_raw["lgbm_point"] = pt_hold_raw

    # Also build causal recovered-train model predicting eval using raw historical lags strictly available at end of train
    # (for eval days 2..7, substitute raw observed sale_amount as prior-day lag — NO future stockout recovery!)
    comb_rec = combined_raw.copy()
    comb_rec["recovered_sale_amount"] = np.where(
        comb_rec["dt"] < eval_start_dt,
        pd.concat([rec_train["recovered_sale_amount"], pd.Series([0.0] * len(eval_ext))], ignore_index=True).to_numpy(),
        comb_rec["sale_amount"].to_numpy(),
    )
    feat_eval_rec = build_daily_features(comb_rec, "recovered_sale_amount")
    tr_final_rec = feat_eval_rec[feat_eval_rec["dt"] < warmup_start_dt]
    pr_final_rec = feat_eval_rec[feat_eval_rec["dt"] >= warmup_start_dt].copy().reset_index(drop=True)
    q_hold_rec, pt_hold_rec = fit_and_predict_lgbm_quantiles(tr_final_rec, pr_final_rec, "recovered_sale_amount", random_state=888)
    for j, q in enumerate(QUANTILES):
        pr_final_rec[f"q{int(q * 100)}"] = q_hold_rec[:, j]
    pr_final_rec["lgbm_point"] = pt_hold_rec

    eval_only_raw = pr_final_raw[pr_final_raw["dt"] >= eval_start_dt].reset_index(drop=True)
    eval_only_rec = pr_final_rec[pr_final_rec["dt"] >= eval_start_dt].reset_index(drop=True)
    # Causal MA-7 on holdout
    comb_raw_sorted = combined_raw.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)
    eval_ma7_map = {}
    for (sid, pid), g in comb_raw_sorted.groupby(["store_id", "product_id"], sort=True):
        s_arr = g["sale_amount"].to_numpy(dtype=np.float64)
        preds = rolling_one_step_forecasts(s_arr, "moving_average", window=7, start_idx=90 - warmup_days)
        eval_ma7_map[(int(sid), int(pid))] = preds[90 - warmup_days :]

    eval_ma7_only = np.array([eval_ma7_map[(int(r.store_id), int(r.product_id))][warmup_days + (pd.Timestamp(r.dt) - pd.Timestamp(eval_start_dt)).days] for r in eval_only_raw.itertuples()])
    eval_fc_rows = [
        _score_forecast_bundle("holdout_ma7_raw", eval_only_raw, eval_ma7_only, None),
        _score_forecast_bundle("holdout_lgbm_point_raw", eval_only_raw, eval_only_raw["lgbm_point"].to_numpy(), None),
        _score_forecast_bundle("holdout_lgbm_q50_raw", eval_only_raw, eval_only_raw["q50"].to_numpy(), eval_only_raw[q_cols].to_numpy()),
        _score_forecast_bundle("holdout_lgbm_q50_recovered", eval_only_rec, eval_only_rec["q50"].to_numpy(), eval_only_rec[q_cols].to_numpy()),
    ]

    eval_inv_rows = []
    for scen_name, scen_cfg in scenarios.items():
        lt_vals = [int(v) for v in scen_cfg["values_days"]]
        lt_probs = [float(p) for p in scen_cfg["probabilities"]]
        lt_map = {}
        for s_idx, key in enumerate(series_keys):
            rng = np.random.default_rng(900_000 + 17 * s_idx + scen_seeds[scen_name])
            lt_map[key] = _sample_lt(rng, warmup_days + 7, lt_vals, lt_probs)

        t_ma7 = eval_ma7_map
        t_mc_raw = {
            (int(sid), int(pid)): _precompute_mc_targets(g[q_cols].to_numpy(), lt_vals, lt_probs, 1, target_q, n_sims=300, seed_offset=950000 + 100 * s_idx)
            for s_idx, ((sid, pid), g) in enumerate(pr_final_raw.groupby(["store_id", "product_id"], sort=True))
        }
        t_mc_rec = {
            (int(sid), int(pid)): _precompute_mc_targets(g[q_cols].to_numpy(), lt_vals, lt_probs, 1, target_q, n_sims=300, seed_offset=950000 + 100 * s_idx)
            for s_idx, ((sid, pid), g) in enumerate(pr_final_rec.groupby(["store_id", "product_id"], sort=True))
        }
        for label, pmode, tmap, pnl in [
            ("exp1_raw_baseline", "rop_point", t_ma7, pr_final_raw),
            ("exp4_raw_quantile_uncertainty", "joint_mc", t_mc_raw, pr_final_raw),
            ("exp4_rec_quantile_uncertainty", "joint_mc", t_mc_rec, pr_final_rec),
        ]:
            ag = _run_policy_across_panel(pnl, series_keys, tmap, lt_map, pmode, sim_cfg, warmup_days)
            eval_inv_rows.append({
                "scenario": scen_name, "experiment": label,
                "fill_rate": round(ag["fill_rate"], 4), "stockout_day_rate": round(ag["stockout_day_rate"], 4),
                "waste_rate": round(ag["waste_rate"], 4), "cost_per_unit_demand": round(ag["cost_per_unit_demand"], 4),
                "total_cost": round(ag["total_cost"], 2),
            })

    pd.DataFrame(eval_inv_rows).to_csv(AUDIT_DIR / "phase4_eval_holdout.csv", index=False)

    summary = {
        "target_quantile_default": target_q,
        "folds": [{"fold": i + 1, "date_start": d0, "date_end": d1} for i, (_, _, d0, d1) in enumerate(folds)],
        "clean_7d_series_folds": [len(c) for c in clean_fold_keys],
        "forecast_metrics": forecast_rows,
        "central_ablation": ablation_rows,
        "sensitivity": sens_rows,
        "holdout_forecast_metrics": eval_fc_rows,
        "holdout_inventory_metrics": eval_inv_rows,
    }
    (AUDIT_DIR / "phase4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Forecast Metrics (Uncensored Validation Days) ===")
    print(fc_df.to_string(index=False))
    print("\n=== Central 4-Step Ablation (All Series, Observed Sales) ===")
    print(ab_df[ab_df["eval_lens"] == "all_series_observed_sales"][["scenario", "experiment", "fill_rate", "waste_rate", "cost_per_unit_demand", "total_cost"]].to_string(index=False))
    print("\n=== Central 4-Step Ablation (Clean 7d Uncensored Windows ONLY) ===")
    print(ab_df[ab_df["eval_lens"] == "clean_7d_uncensored_only"][["scenario", "experiment", "fill_rate", "waste_rate", "cost_per_unit_demand", "total_cost"]].to_string(index=False))
    print("\n=== Final Holdout (eval.parquet, 2024-06-26..2024-07-02, +19.5% shift) ===")
    print(pd.DataFrame(eval_fc_rows).to_string(index=False))
    print(pd.DataFrame(eval_inv_rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
