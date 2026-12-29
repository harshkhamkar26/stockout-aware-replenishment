# Phase 2 Baseline Report — Causal Forecasters & FIFO Perishable Simulator

**Generated:** 2026-12-28  
**Reproduce:** `python -m pytest -q && python scripts/run_phase2_baselines.py`  
**Source outputs:** `data/audits/phase2_forecast_metrics.csv`, `data/audits/phase2_inventory_metrics.csv`, `data/audits/phase2_summary.json`

## 1. Setup & Verification

- **Clean working subset:** `400` balanced 90-day series (`36,000` train rows, `308` stores, `198` products, `25` level-1 categories; **0** `discount <= 0` sentinel rows). Strata: `67` / `66` across 3 volume tiers × 2 censoring tiers (`66.45%` fully in-stock train days).
- **Strict time-based splits (untouched `eval.parquet`):**
  - Fold 1: `2024-06-05` to `2024-06-11` (idx `69..75`)
  - Fold 2: `2024-06-12` to `2024-06-18` (idx `76..82`)
  - Fold 3: `2024-06-19` to `2024-06-25` (idx `83..89`)
  - Final holdout (`data/raw/frn50k/eval.parquet`, `2024-06-26` to `2024-07-02`): **UNTOUCHED**.
- **FIFO/FEFO perishable simulator ([simulator.py](../src/replenishment/simulator.py)):**
  - Explicit 6-step daily loop: receive arrivals → fulfill oldest-first (lost sales) → expire oldest bucket → age surviving stock → accrue shortage/waste/holding costs → place order (`review_period = 1` day).
  - Enforces exact mass-balance invariant (`initial + arrivals == fulfilled + waste + final`).
  - Simulation economics ([assumptions.yaml](../configs/assumptions.yaml)): `Cu = 3.0`, `Co = 1.0`, `h = 0.05`, `shelf_life = 3` days, 7-day warm-up before each fold, **common random lead times** across policies per `(scenario, fold, series)`. All costs are in **normalized cost units** (not currency).
- **Automated tests:** `12 passed` (hand-worked FIFO 4-day trace, explicit expiration waste trace, order crossing + mass balance, pipeline subtraction, review period, input validation, strict causality, hand-checked WAPE/bias/pinball/coverage).

## 2. Forecast Accuracy (Raw Sales, 3 Rolling 7-Day Folds)

| Forecaster | Subset | Obs | WAPE | Bias | MAE | RMSE |
|---|---|---:|---:|---:|---:|---:|
| `moving_avg_7d` | **Uncensored days only** | 5,811 | **0.3926** | -0.0082 | 0.4002 | 0.5950 |
| `moving_avg_14d` | **Uncensored days only** | 5,811 | 0.4021 | -0.0174 | 0.4098 | 0.6183 |
| `seasonal_naive_7d` | **Uncensored days only** | 5,811 | 0.5189 | -0.0169 | 0.5289 | 0.8088 |
| `moving_avg_7d` | All days (incl. censored) | 8,400 | 0.4117 | -0.0094 | 0.4125 | 0.6341 |
| `moving_avg_14d` | All days (incl. censored) | 8,400 | 0.4219 | -0.0188 | 0.4227 | 0.6521 |
| `seasonal_naive_7d` | All days (incl. censored) | 8,400 | 0.5301 | -0.0209 | 0.5311 | 0.8389 |

Note: Scoring on all days including censored observations inflates WAPE by ~1.9–2.0 pp for moving averages.

## 3. Baseline Inventory Simulation (`fixed_rop`, L=1 assumed)

| Scenario | Forecaster | Policy | Fill Rate | Stockout Days | Waste Rate | Cost / Unit Demand | Total Cost |
|---|---|---|---:|---:|---:|---:|---:|
| Calm (`L=1`) | `moving_avg_14d` | `rop_z0` | 97.40% | 6.64% | 5.30% | **0.1767** | **1,487.41** |
| Calm (`L=1`) | `moving_avg_7d` | `rop_z0` | 97.42% | 7.06% | 5.46% | 0.1790 | 1,506.71 |
| Calm (`L=1`) | `moving_avg_14d` | `rop_z0674` | 99.24% | 1.70% | 10.87% | 0.1995 | 1,678.80 |
| Calm (`L=1`) | `moving_avg_7d` | `rop_z0674` | 99.32% | 1.69% | 11.04% | 0.2001 | 1,683.79 |
| Calm (`L=1`) | `seasonal_naive_7d` | `rop_z0674` | 97.56% | 5.12% | 20.91% | 0.3508 | 2,952.14 |
| Calm (`L=1`) | `seasonal_naive_7d` | `rop_z0` | 93.31% | 11.51% | 13.99% | 0.3858 | 3,247.08 |
| Variable (`L∈{1,2,3}`) | `moving_avg_7d` | `rop_z0674` | 91.70% | 14.42% | 9.48% | **0.3860** | **3,248.82** |
| Variable (`L∈{1,2,3}`) | `moving_avg_14d` | `rop_z0674` | 91.25% | 14.35% | 9.52% | 0.3983 | 3,352.27 |
| Variable (`L∈{1,2,3}`) | `moving_avg_7d` | `rop_z0` | 84.67% | 25.43% | 4.83% | 0.5341 | 4,494.53 |
| Variable (`L∈{1,2,3}`) | `moving_avg_14d` | `rop_z0` | 84.05% | 25.50% | 4.80% | 0.5512 | 4,638.45 |
| Variable (`L∈{1,2,3}`) | `seasonal_naive_7d` | `rop_z0674` | 87.86% | 17.52% | 18.07% | 0.5795 | 4,876.68 |
| Variable (`L∈{1,2,3}`) | `seasonal_naive_7d` | `rop_z0` | 80.92% | 25.23% | 12.58% | 0.7160 | 6,025.53 |
| Disrupted (`L∈{1..7}`) | `moving_avg_7d` | `rop_z0674` | 68.57% | 41.05% | 6.42% | **1.0116** | **8,513.18** |
| Disrupted (`L∈{1..7}`) | `moving_avg_14d` | `rop_z0674` | 67.78% | 41.38% | 6.39% | 1.0340 | 8,701.74 |
| Disrupted (`L∈{1..7}`) | `seasonal_naive_7d` | `rop_z0674` | 68.10% | 38.00% | 14.05% | 1.0871 | 9,148.16 |
| Disrupted (`L∈{1..7}`) | `moving_avg_7d` | `rop_z0` | 59.04% | 53.02% | 3.62% | 1.2655 | 10,649.82 |
| Disrupted (`L∈{1..7}`) | `moving_avg_14d` | `rop_z0` | 58.21% | 53.40% | 3.47% | 1.2889 | 10,846.73 |
| Disrupted (`L∈{1..7}`) | `seasonal_naive_7d` | `rop_z0` | 60.59% | 45.82% | 10.51% | 1.2716 | 10,701.19 |

## 4. Early Evidence Supporting Project 03 Hypotheses

1. **WAPE ≠ Decision Cost (P2 preview):** Under `calm` + `rop_z0`, `moving_avg_14d` has *worse* WAPE than `moving_avg_7d` (`0.4021` vs `0.3926`) yet *lower* simulated cost (`1,487.41` vs `1,506.71`), lower waste (`5.30%` vs `5.46%`), and fewer stockout days (`6.64%` vs `7.06%`) because smoother forecasts reduce perishable over-ordering spikes.
2. **Naive safety stock can over-order on short-shelf-life goods (P2/P5):** Adding the textbook normal newsvendor buffer (`z = 0.674`) *increases* cost by **+11.8%** in `calm` (`1,506.71` → `1,683.79`) by doubling waste (`5.46%` → `11.04%`).
3. **Fixed-lead-time ROP breaks severely under supply swings (P3 preview):** For `moving_avg_7d` (`rop_z0`), moving from `calm` → `variable` → `disrupted` drops fill rate from **97.4% → 84.7% → 59.0%** and multiplies total cost **7.1×** (`1,506.71` → `10,649.82`).
4. **Important caveat:** All Phase 2 simulations evaluate against **observed `sale_amount`** (which is still right-censored during stockout hours). Phase 3 builds P1 demand recovery and evaluates it non-circularly via artificial censoring on fully in-stock day windows.
