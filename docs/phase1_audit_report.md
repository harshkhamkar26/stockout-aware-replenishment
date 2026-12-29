# Phase 1 Audit Report — FreshRetailNet-50K & LT Metadata

**Generated:** 2026-12-28  
**Source data:** `data/audits/phase1_audit_summary.json` and `data/audits/download_manifest.json`  
**Status:** Phase 1 complete (ready to lock cleaning rules and start Phase 2).

## 1. Automated Validation Summary

| Check | FRN-50K Train (4.50M rows) | FRN-50K Eval (350K rows) | FRN-LT Eval (70K rows) |
|---|---|---|---|
| Schema (19 cols) | PASS | PASS | PASS |
| Nulls | PASS (0) | PASS (0) | PASS (0) |
| Primary-key duplicates `(store_id, product_id, dt)` | PASS (0) | PASS (0) | PASS (0) |
| `sale_amount < 0` | PASS (0) | PASS (0) | PASS (0) |
| `stock_hour6_22_cnt` in `[0, 16]` | PASS (0 out) | PASS (0 out) | PASS (0 out) |
| Hourly sequence length = 24 | PASS | PASS | PASS |
| `hours_stock_status[6:22].sum() == stock_hour6_22_cnt` | PASS (0 mismatches) | PASS (0 mismatches) | PASS (0 mismatches) |
| `hours_sale.sum() ≈ sale_amount` (max diff) | PASS (`7.1e-15`) | PASS (`7.1e-15`) | PASS (`1.8e-15`) |
| `discount <= 0` | **FAIL (16,039 rows)** | **FAIL (1,300 rows)** | PASS (0) |
| `discount > 1.0` | **INFO (34 rows, max 1.088)** | PASS (0) | PASS (0) |
| Temporal separation (`train max < eval min`) | PASS (`2024-06-25 < 2024-06-26`) | — | — |

## 2. Key Empirical Findings

### Finding A — `discount == 0.0` Sentinel Products (Must Handle Before Phase 2)
- 16,039 train rows (0.36%) and 1,300 eval rows (0.37%) have `discount == 0.0`.
- **15,918 of 16,039 (99.2%)** come from just two SKUs: `product_id = 267` (11,422 rows) and `product_id = 589` (4,496 rows), both in `management_group_id = 6`, `first_category_id = 21`.
- These rows average **`sale_amount = 14.48`** vs **`0.95`** for normal `[0.01, 1.0]` rows (**15.2× higher**), with **0% zero-sale days** and **0% full-OOS days**.
- Two such series entered our initial 400-series subset (including `(574, 267)` at `17.05`/day — nearly 4× larger than the #2 series at `4.44`/day).
- **Action for Phase 2:** Exclude `discount == 0.0` sentinel products (`267`, `589`, or any series with `discount == 0.0`) from the main modeling/cost subset — or report them separately — so they do not dominate WAPE or total cost.

### Finding B — Zero Completely Stockout-Free Series
- Across all 50,000 series in FRN-50K train:
  - Minimum `stockout_day_rate` = **`5.56%`** (5/90 days)
  - Median `stockout_day_rate` = **`42.22%`** (38/90 days)
  - 90th percentile = **`64.44%`** (58/90 days)
  - Max = **`100%`**
- **Action:** The `< 5%` (`low_censoring`) bin in subset stratification is empty. Our 400-series subset (`data/audits/subset_series_ids.csv`) balances **200 `moderate_censoring` (5–25%)** and **200 `heavy_censoring` (≥ 25%)** across low/mid/high volume tiers (`36,000` train rows, `2,800` eval rows; `66.7%` fully in-stock train days).
- Within those 400 subset series, there are plenty of clean windows for non-circular artificial-censoring tests:
  - **7-day** consecutive fully in-stock windows: **354 / 400** series (`7,785` overlapping windows)
  - **14-day** consecutive fully in-stock windows: **225 / 400** series (`3,273` overlapping windows)
  - **21-day** consecutive fully in-stock windows: **131 / 400** series (`1,468` overlapping windows)

### Finding C — Intraday Demand & Stockout Anatomy
From the 50,000-row sample of FRN-50K train:
- **Two clear demand peaks** (in-stock mean sales/hour): morning **8:00–10:00** (peak `0.113` at 09:00) and late afternoon **15:00–17:00** (peak `0.104` at 16:00).
- **Cumulative stockout buildup:** `5.1%` at 07:00 → `14.9%` at 12:00 → `20.0%` at 15:00 → `29.6%` at 17:00 → `41.3%` at 21:00.
- **Partial-hour censoring:** `2.88%` of `hours_stock_status == 1` cells (train) and `3.13%` (eval) still record `hours_sale > 0` (`median = 0.10`, `mean = 0.153` vs `0.187` in-stock). P1 recovery must treat observed sales in an OOS hour as a *floor*, never erasing them.

### Finding D — Real Distribution Shift & Disruption Shock Already in Train/Eval
- **Built-in disruption spike:** On **`2024-04-08`** (Monday following Qingming Festival weekend), **73.8%** of all 50,000 series had at least one stockout hour (vs daily median `43.6%`, min `32.3%`).
- **Train → Eval regime shift:** Eval week (`2024-06-26` to `2024-07-02`) averages **`29.01°C`** (vs `22.28°C` train) and **`1.193`** mean daily sales (**+19.5%** vs `0.999` train). This will be a strong test of forecasting drift & calibration in Phases 4–5!

### Finding E — Normalized Scale & Covariate Caution
- `sale_amount` train mean is `0.9986` (`min_positive = 0.06`, `zero_share = 4.46%`). Consistent with a global multiplier scaling average daily demand ≈ `1.0`.
- `precpt` is `> 0` on `99.81%` of train rows (`100%` of eval rows), median `2.30` — not raw zero-inflated rainfall.

## 3. Clean Phase 1 Subset Snapshot (`data/processed/frn50k_subset_*.parquet`)

*Updated after locking the `discount <= 0.0` sentinel exclusion rule (`exclude_non_positive_discount_series: true` in `configs/assumptions.yaml`).*

| Metric | Value |
|---|---|
| Series count | `400` (seed `42`, stratified 3 volume × 2 observed censoring buckets, `0` sentinel rows) |
| Train / Eval rows | `36,000` / `2,800` |
| Unique stores / products / level-1 categories | `308` / `198` / `25` |
| Fully in-stock day share (train / eval) | `66.45%` / `67.54%` |
| Mean daily sale (train) | `0.9191` |
| Zero-sale day share (train) | `7.20%` |
| Strata counts | High/Heavy: 67 · High/Mod: 66 · Mid/Heavy: 67 · Mid/Mod: 66 · Low/Heavy: 67 · Low/Mod: 67 |

## 4. Phase 1 Decisions Locked

1. **Primary dataset:** `FRN-50K` locked for Phases 2–4 (`FRN-LT` optional in Phase 5 for longer-horizon robustness).
2. **Sentinel cleanup:** Series containing `discount <= 0.0` excluded; clean 400-series subset re-frozen.
3. **Provisional economics:** `Cu = 3.0`, `Co = 1.0`, `h = 0.05`, `shelf_life = 3` days locked in [configs/assumptions.yaml](../configs/assumptions.yaml).
