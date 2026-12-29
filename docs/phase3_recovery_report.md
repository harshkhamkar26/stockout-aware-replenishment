# Phase 3 Report — Hidden Demand Recovery (P1) & Non-Circular Validation

**Generated:** 2026-12-28  
**Reproduce:** `python -m pytest -q && python scripts/run_phase3_recovery.py`  
**Source outputs:** `data/audits/phase3_recovery_overall.csv`, `data/audits/phase3_recovery_segments.csv`, `data/audits/phase3_summary.json`

## 1. Anti-Circularity & Leakage Design

- **Strict temporal split:** All imputers are fitted strictly on pre-validation days (`2024-03-28` to `2024-06-04`, `27,600` rows). `eval.parquet` (`2024-06-26` to `2024-07-02`) remains **untouched**.
- **Ground truth:** Only **all-24-hour fully in-stock days** in the validation block (`2024-06-05` to `2024-06-25`, **`n = 4,696`** days) are masked and scored against their true recorded sales.
- **Realistic censoring masks:** Each test day receives a real empirical 24-hour stockout pattern sampled from censored days in the fit window (`2,425` moderate `1–7h`, `1,419` severe `8–15h`, `852` full-day `16h`).
- **Invariants enforced & unit-tested ([test_demand_recovery.py](../tests/test_demand_recovery.py)):**
  - Uncensored hours (`status == 0`) remain untouched.
  - Censored hours (`status == 1`) satisfy `recovered >= observed` (partial-hour sales are preserved as floors, never erased).
- **No weather leakage:** Observed weather covariates are excluded from the LightGBM imputer.

## 2. Selection Bias Disclosure (Required)

Artificial censoring can only be scored on fully in-stock days, which differ systematically from real stockout days:

| Attribute | Fully In-Stock 24h Test Days (`n = 4,696`) | Real Stockout Days (`n = 3,704`) |
|---|---:|---:|
| Mean daily sale | `1.038` | `0.957` (observed, censored) |
| Discount `< 1.0` share | `61.8%` | `57.2%` |
| Activity flag share | `40.6%` | `43.1%` |

Artificial masking cannot reproduce unobserved drivers of real stockouts (e.g., sudden replenishment misses, shelf-cap failures, or correlated demand surges).

## 3. Overall Recovery Performance (`n = 4,696` Artificially Censored Days)

| Method | Daily WAPE | Daily Bias | Daily MAE | Daily RMSE | Hidden-Hour WAPE | Hidden-Hour Bias |
|---|---:|---:|---:|---:|---:|---:|
| `raw_sales` (baseline) | 0.5016 | **-0.5016** | 0.5204 | 0.8880 | 1.0000 | -1.0000 |
| `intraday_profile` | 0.3013 | -0.0275 | 0.3126 | 0.5223 | 1.2159 | -0.0548 |
| `lgbm_direct` (**winner**) | **0.2639** | +0.0356 | **0.2739** | **0.4471** | 1.2465 | +0.0710 |
| `lgbm_hybrid` | 0.2642 | **+0.0216** | 0.2741 | 0.4478 | 1.2280 | +0.0430 |

### Why Hidden-Hour WAPE > 1.0 While Daily WAPE Halves
Individual hourly cells are sparse (many exact zeros). Under L1 error, predicting `0` everywhere beats any smooth mean estimator at the single-hour cell level (`raw_sales = 1.000`). **When aggregated to the daily replenishment decision horizon**, hourly noise cancels out: daily WAPE drops **47%** (`0.5016` → `0.2639`) and systematic under-estimation collapses from **−50.2% to +2.2–3.6%**.

## 4. Segmented Performance & Failure Modes

### By Stockout Severity (Daily WAPE / Bias)
| Severity | `n` | `raw_sales` | `intraday_profile` | `lgbm_direct` | `lgbm_hybrid` |
|---|---:|---:|---:|---:|---:|
| Moderate (`1–7h` OOS) | 2,425 | 0.2379 / -0.238 | 0.1782 / -0.007 | **0.1662** / +0.018 | 0.1673 / **+0.004** |
| Severe (`8–15h` OOS) | 1,419 | 0.6478 / -0.648 | 0.4159 / -0.019 | 0.3244 / +0.049 | **0.3240** / +0.026 |
| Full day (`16h` OOS) | 852 | 0.9994 / -0.999 | 0.4540 / -0.101 | 0.4377 / +0.063 | **0.4368** / +0.063 |

### By Volume Tier (Daily WAPE / Bias)
| Volume Tier | `n` | `raw_sales` | `intraday_profile` | `lgbm_direct` | `lgbm_hybrid` |
|---|---:|---:|---:|---:|---:|
| Low | 1,576 | 0.5167 / -0.517 | 0.3913 / -0.045 | **0.3277** / **+0.009** | 0.3444 / +0.011 |
| Mid | 1,486 | 0.4904 / -0.490 | 0.3569 / -0.018 | **0.3037** / +0.072 | 0.3125 / +0.044 |
| High | 1,634 | 0.5012 / -0.501 | 0.2543 / -0.026 | 0.2305 / +0.030 | **0.2228** / **+0.017** |

**Actionable nuance:** `lgbm_hybrid` wins on **high-volume** items (`0.2228` vs `0.2305`) and **severe/full-day** stockouts because same-day unmasked sales contain real signal. On **low-volume** items, sparse morning sales make same-day scaling noisy, so **`lgbm_direct`** wins (`0.3277` vs `0.3444`). This supports keeping all three recovered columns saved for Phase 4 sensitivity checks.

## 5. Informational Uplift on Real Censored Train Days

Saved to `data/processed/frn50k_subset_recovered_train.parquet` (raw columns preserved untouched alongside `recovered_sale_intraday`, `recovered_sale_lgbm_direct`, `recovered_sale_lgbm_hybrid`, and `recovered_sale_amount = recovered_sale_lgbm_direct`):

- Censored days (`stock_hour6_22_cnt > 0`): **`12,079` / `36,000`** (`33.6%`)
- Mean sale on censored days: raw **`0.868`** → `lgbm_direct` **`1.385`** (**+59.5%**; `lgbm_hybrid` `1.476`, `intraday_profile` `1.497`)
- Overall train demand uplift (`lgbm_direct` vs raw): **+19.1%**

> **Important:** Uplift numbers are *not* treated as ground truth in Phase 4 evaluation (no circular testing).
