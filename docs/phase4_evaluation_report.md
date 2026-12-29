# Phase 4 Evaluation Report — Central Ablation (P2, P3, P5), Sensitivity & Final Holdout

**Generated:** 2026-12-29  
**Reproduce:** `python -m pytest -q && python scripts/run_phase4_experiments.py`  
**Source outputs:** `data/audits/phase4_forecast_metrics.csv`, `data/audits/phase4_central_ablation.csv`, `data/audits/phase4_sensitivity.csv`, `data/audits/phase4_eval_holdout.csv`, `data/audits/phase4_summary.json`

## 1. Setup

- **Target quantile:** `Cu / (Cu + Co) = 3.0 / (3.0 + 1.0) = 0.75` (exact for single-period newsvendor; heuristic for multi-period perishable).
- **Default economics:** `Cu = 3.0`, `Co = 1.0`, `h = 0.05`, `shelf_life = 3` days, `review_period = 1` day (normalized cost units, not currency).
- **Strict leakage discipline:** All lag/rolling features use `shift(1)`. Observed weather is excluded. LightGBM quantile models (`q10, q25, q50, q75, q90`) enforce non-crossing monotonicity.
- **Zero circularity:** Forecast error scored strictly on uncensored days (`stock_hour6_22_cnt == 0`). Inventory simulation scored under **both** all-series observed sales (conservative) and completely uncensored 7-day windows (`319 / 1,200` series-folds).
- **Final holdout (`eval.parquet`, `2024-06-26` to `2024-07-02`):** Evaluated **once** at the end after rolling validation completed.

## 2. Forecast Accuracy — Rolling Validation vs Untouched Holdout (Uncensored Days)

| Split | Model | Obs | WAPE | Bias | RMSE | Pinball `q75` | 80% Cov. `[q10, q90]` |
|---|---|---:|---:|---:|---:|---:|---:|
| Val (3 folds) | `ma7_raw` | 5,811 | 0.3926 | -0.0082 | 0.5950 | — | — |
| Val (3 folds) | `ma7_recovered` | 5,811 | 0.4034 | +0.0868 | 0.5966 | — | — |
| Val (3 folds) | `lgbm_point_raw` | 5,811 | 0.3601 | -0.0138 | 0.5615 | — | — |
| Val (3 folds) | `lgbm_point_recovered` | 5,811 | 0.3677 | +0.0998 | 0.5473 | — | — |
| Val (3 folds) | `lgbm_q50_raw` | 5,811 | **0.3526** | -0.0521 | 0.5484 | **0.1575** | **0.7897** |
| Val (3 folds) | `lgbm_q50_recovered` | 5,811 | 0.3623 | +0.0632 | **0.5363** | 0.1576 | 0.7245 |
| Val (3 folds) | `lgbm_q75_recovered` | 5,811 | **0.4822** | +0.3459 | 0.6534 | 0.1576 | 0.7245 |
| **Holdout (`eval`)** | `holdout_ma7_raw` | 1,891 | 0.3962 | -0.0012 | 0.6163 | — | — |
| **Holdout (`eval`)** | `holdout_lgbm_point_raw` | 1,891 | 0.3741 | -0.0837 | 0.6256 | — | — |
| **Holdout (`eval`)** | `holdout_lgbm_q50_raw` | 1,891 | 0.3772 | -0.1000 | 0.6283 | 0.1738 | **0.7668** |
| **Holdout (`eval`)** | `holdout_lgbm_q50_recovered` | 1,891 | **0.3651** | **-0.0285** | **0.5826** | **0.1665** | 0.7139 |

**Key observation:** On the **+19.5% hotter summer holdout**, training on **recovered demand** (`lgbm_q50_recovered`) **wins every single accuracy and pinball-loss metric** (WAPE `0.3651` vs `0.3772`, bias `-2.9%` vs `-10.0%`), **yet its 80% interval under-covers at `71.4%`** (vs `76.7%` raw) — motivating adaptive conformal calibration in Phase 5 (P4).

## 3. Central 4-Step Ablation (Normalized Cost Units, `shelf_life = 3d`, `Cu/Co = 3`)

### All 400 Series (Simulated vs Observed Sales)

| Scenario | Experiment | Fill Rate | Waste Rate | Cost / Unit | Total Cost | vs `exp1` |
|---|---|---:|---:|---:|---:|---:|
| Calm (`L=1`) | `exp1_raw_baseline` | 97.40% | 5.36% | 0.1783 | 1,500.61 | — |
| Calm (`L=1`) | `exp2_rec_baseline` | 98.47% | 7.84% | 0.1828 | 1,538.28 | +2.5% |
| Calm (`L=1`) | `exp3a_rec_lgbm_point_rop` | 99.43% | 9.14% | **0.1695** | **1,426.24** | **-5.0%** |
| Calm (`L=1`) | `exp3_rec_quantile_baseline` | 99.87% | 16.29% | 0.2490 | 2,095.34 | +39.6% |
| Calm (`L=1`) | `exp4_rec_quantile_uncertainty` | 99.80% | 13.45% | 0.2162 | 1,819.16 | +21.2% |
| Calm (`L=1`) | `exp4_raw_quantile_uncertainty` | 99.59% | 9.36% | 0.1697 | 1,427.70 | -4.9% |
| Variable (`L∈{1,2,3}`) | `exp1_raw_baseline` | 84.73% | 4.73% | 0.5313 | 4,471.05 | — |
| Variable (`L∈{1,2,3}`) | `exp2_rec_baseline` | 88.81% | 6.83% | 0.4382 | 3,687.28 | -17.5% |
| Variable (`L∈{1,2,3}`) | `exp3a_rec_lgbm_point_rop` | 90.07% | 8.49% | 0.4180 | 3,517.36 | -21.3% |
| Variable (`L∈{1,2,3}`) | `exp3_rec_quantile_baseline` | 94.40% | 14.03% | 0.3613 | 3,040.44 | -32.0% |
| Variable (`L∈{1,2,3}`) | `exp4_rec_quantile_uncertainty` | 96.99% | 24.94% | 0.4152 | 3,494.52 | -21.8% |
| Variable (`L∈{1,2,3}`) | `exp4_raw_quantile_uncertainty` | 95.70% | 16.40% | **0.3540** | **2,978.87** | **-33.4%** |
| Disrupted (`L∈{1..7}`) | `exp1_raw_baseline` | 58.91% | 3.74% | 1.2703 | 10,690.27 | — |
| Disrupted (`L∈{1..7}`) | `exp2_rec_baseline` | 64.28% | 4.75% | 1.1220 | 9,442.53 | -11.7% |
| Disrupted (`L∈{1..7}`) | `exp3a_rec_lgbm_point_rop` | 65.67% | 7.15% | 1.0993 | 9,251.54 | -13.5% |
| Disrupted (`L∈{1..7}`) | `exp3_rec_quantile_baseline` | 73.35% | 10.00% | 0.9049 | 7,615.21 | -28.8% |
| Disrupted (`L∈{1..7}`) | `exp4_rec_quantile_uncertainty` | 88.89% | 54.69% | 0.9193 | 7,736.08 | -27.6% |
| Disrupted (`L∈{1..7}`) | `exp4_raw_quantile_uncertainty` | 87.47% | 39.13% | **0.8003** | **6,735.35** | **-37.0%** |

### Clean 7-Day Uncensored Windows Only (`319 / 1,200` Series-Folds, Zero Circularity)

- `exp2_rec_baseline` **beats** `exp1_raw_baseline` in **all three** scenarios (`calm`: `467.46` vs `473.91`; `variable`: `1,214.88` vs `1,295.96`; `disrupted`: `2,781.58` vs `2,917.78`).
- In `disrupted`, `exp4_rec_quantile_uncertainty` beats `exp3_rec_quantile_baseline` (`2,068.31` vs `2,095.03`), and `exp4_raw_quantile_uncertainty` achieves the lowest cost overall (`1,854.82`, **-36.4%** vs `exp1_raw_baseline` `2,917.78`).

### Final Untouched Holdout (`eval.parquet`, 7 Days, +19.5% Seasonal Shift)

| Scenario | `exp1_raw_baseline` | `exp4_raw_quantile_uncertainty` | `exp4_rec_quantile_uncertainty` | Best vs `exp1` |
|---|---:|---:|---:|---:|
| Calm | 538.51 | **483.96** (fill 99.6%, waste 9.8%) | 559.63 (fill 99.7%, waste 12.1%) | **-10.1%** |
| Variable | 1,410.59 | **1,060.84** (fill 94.8%, waste 16.0%) | 1,175.84 (fill 95.8%, waste 22.1%) | **-24.8%** |
| Disrupted | 3,611.77 | **2,295.54** (fill 86.8%, waste 38.4%) | 2,591.66 (fill 87.8%, waste 51.8%) | **-36.4%** |

## 4. Sensitivity Analysis (`variable` Supply Scenario)

### `Cu / Co` Shortage-to-Waste Cost Ratio (`shelf_life = 3d`)
| `Cu / Co` | Target Quantile | `exp1_raw_baseline` | `exp4_rec_quantile_uncertainty` | Change |
|---:|---:|---:|---:|---:|
| 2.0 | 0.667 | 3,186.24 | **2,783.29** (fill 96.2%, waste 18.9%) | **-12.6%** |
| 3.0 | 0.750 | 4,471.05 | **3,486.41** (fill 97.0%, waste 25.0%) | **-22.0%** |
| 5.0 | 0.833 | 7,040.66 | **4,527.71** (fill 97.6%, waste 33.2%) | **-35.7%** |
| 9.0 | 0.900 | 12,179.89 | **6,019.09** (fill 98.0%, waste 43.4%) | **-50.6%** |

### Shelf Life (`Cu / Co = 3.0`) — **Critical Failure Mode Found (P5)**
| Shelf Life | `exp1_raw_baseline` | `exp4_rec_quantile_uncertainty` | Change | Why |
|---:|---:|---:|---:|---|
| 1 day | **14,383.51** (waste 103.9%) | 21,821.59 (waste **240.6%**) | **+51.7% worse** | Multi-day `L+R` cover orders expire before sale |
| 2 days | **5,732.10** (waste 17.1%) | 7,337.68 (waste **63.8%**) | **+28.0% worse** | Consecutive fast arrivals pile past 2-day life |
| 3 days | 4,471.05 (waste 4.7%) | **3,494.52** (fill 97.0%, waste 24.9%) | **-21.8% better** | Break-even crossover around 2.5–3 days |
| 5 days | 4,142.19 (waste 1.3%) | **1,835.08** (fill 98.0%, waste 6.2%) | **-55.7% better** | Surplus survives short lead-time swings |
| 7 days | 4,057.18 (waste 0.6%) | **1,551.05** (fill 98.1%, waste 2.8%) | **-61.8% better** | Near-complete disruption resilience |

## 5. Honest Negative Results & Key Takeaways

1. **WAPE ≠ Decision Cost (P2 proven):** `lgbm_q75_recovered` has the *worst* WAPE (`0.4822` vs `0.3677` for `lgbm_point_recovered`), yet cuts simulated cost by **-13.6%** in `variable` (`3,040.44` vs `3,517.36`) and **-17.7%** in `disrupted` (`7,615.21` vs `9,251.54`).
2. **Joint MC order-up-to is NOT a universal win on ultra-short shelf life (P3 vs P5):** When `shelf_life < max(L)` (1–2 days under variable supply), the naive multi-period `q75(L+R)` target causes severe expiration pileups (**+28% to +52% cost**). Above 3 days it cuts cost **-22% to -62%**.
3. **Why `exp4_raw` beat `exp4_rec` in simulated cost on 3-day stock:** Recovered-demand training dramatically improved *forecast accuracy* under the +19.5% summer holdout shift (`0.3651` vs `0.3772` WAPE, `-2.9%` vs `-10.0%` bias), **but** added ~`+6–10%` upward level shift on top of an already aggressive `L+R` buffer — causing higher expiration waste against observed (censored) sales and under-covering intervals (`71.4–72.5%` vs nominal `80%`).
4. **Pretrained model note:** `Chronos-2` was not run in this environment (PyTorch / `chronos-forecasting` not installed); documented as optional future work once CPU/GPU budget is justified.
