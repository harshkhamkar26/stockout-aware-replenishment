# Phase 6 Extensions Report — Perishable-Aware Cap (P5+) & Constrained Allocation (P6)

**Generated:** 2026-12-29  
**Reproduce:** `python -m pytest -q && python scripts/run_phase6_extensions.py`  
**Source outputs:** `data/audits/phase6_p5_cap_sweep.csv`, `data/audits/phase6_p6_allocation.csv`, `data/audits/phase6_summary.json`

## 1. P5+ Perishable-Aware Batch Cap (Fixing the Phase 4 `1–2d` Failure Mode)

Phase 4 showed that uncapped multi-day `L+R` order-up-to buffers lose `+28% to +52%` cost when `shelf_life <= 2d` under variable lead times. Capping each individual batch at `max_batch(t) = cap_multiplier * shelf_life_days * daily_demand_cap_base[t+1]` prevents single-batch expiration pileups while allowing staggered pipeline replenishments.

*Evaluated on Fold 3 (`2024-06-19` to `2024-06-25`, 7d warm-up), `variable` supply (`L ∈ {1,2,3}`), `Cu/Co = 3.0`:*

| Shelf Life | Baseline `exp1` | Uncapped `exp4` | `cap_1x_sl_q50` | `cap_0.75x_sl_q50` | Best Cap vs Baseline | Best Cap vs Uncapped |
|---:|---:|---:|---:|---:|---:|---:|
| **1 day** | 4,973.21 | 7,237.85 (waste 219.4%) | **4,092.98** (waste 57.6%) | 4,307.35 | **-17.7%** | **-43.5%** |
| **2 days** | **1,881.51** | 2,362.02 (waste 56.9%) | 2,192.00 | 2,003.58 (fill 92.7%, waste 44.6%) | +6.5% | **-15.2%** |
| **3 days** | 1,456.24 | 1,169.48 | 1,159.64 | **1,140.45** (fill 96.4%) | **-21.7%** | **-2.5%** |
| **5 days** | 1,338.82 | 632.89 | 632.86 | **632.31** (fill 97.5%) | **-52.8%** | -0.1% |
| **7 days** | 1,326.32 | 534.51 | 534.46 | **534.45** (fill 97.7%) | **-59.7%** | 0.0% |

**Takeaway:** A single physically grounded batch-size cap flips `shelf_life = 1d` from **+45.5% worse** to **-17.7% better** than baseline (cutting waste nearly 4×), cuts `2d` loss from +25.5% to +6.5% (while keeping fill rate `92.7%` vs `84.1%`), and causes **zero degradation** at `3–7d`.

## 2. P6 Multi-SKU Constrained Allocation (Budget + Cold-Storage Space + MOQ)

Implemented in [allocation.py](../src/replenishment/allocation.py) using **SciPy's exact HiGHS MILP solver (`scipy.optimize.milp`)** — equivalent mixed-integer formulation to OR-Tools with zero extra package dependency — maximizing 5-segment piecewise-linear expected newsvendor net benefit across all `400` store-product series subject to total procurement budget, total cold-storage space, and binary per-SKU MOQ constraints (`moq = 0.4` normalized units when `desired >= 0.4`).

> **Note:** `unit_cost`, `unit_space`, and `moq` are explicitly simulated assumptions (not in `FreshRetailNet-50K`).

| Regime (Budget / Space) | Greedy Priority (`funded SKUs` / Benefit) | Exact HiGHS MILP (`funded SKUs` / Benefit) | Qty Fill Share (Greedy vs MILP) | MILP Lift vs Greedy |
|---|---:|---:|---:|---:|
| `relaxed` (100% / 100%) | 400 / 1,725.89 | 400 / 1,725.89 | 100.0% vs 100.0% | 0.00% |
| `moderate` (70% / 75%) | 225 / 1,367.68 | **379 / 1,514.59** | 75.2% vs 75.2% | **+10.74%** |
| `tight` (45% / 50%) | 112 / 977.77 | **284 / 1,174.59** | 51.3% vs 51.7% | **+20.13%** |
| `crisis` (30% / 35%) | 57 / 697.62 | **208 / 891.47** | 34.9% vs 37.0% | **+27.79%** |

**Why MILP wins so decisively:** Greedy fills the top-priority SKUs all the way to their flat diminishing-returns tail (`q75`), starving 200–340 competing SKUs whose *first* units deliver far higher marginal shortage reduction per dollar and per cubic unit. Under tight/crisis constraints, exact optimization achieves **+20% to +28% more expected net benefit** AND funds **2.5×–3.6× more SKUs** — directly addressing the fairness/under-service risk in Section 11 of the proposal.
