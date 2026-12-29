# Explicit Assumptions & Working Hypotheses (Phase 1)

Every item in this document is **NOT observed in FreshRetailNet-50K** and must be labeled clearly in reports, API responses, and the dashboard. Machine-readable defaults live in [configs/assumptions.yaml](../configs/assumptions.yaml).

## 1. Demand & Units

| Assumption | Value / Rule | Rationale & Sensitivity Plan |
|---|---|---|
| Quantity units | Normalized demand units (undisclosed global scale factor) | Train mean daily sale ≈ `1.0` (`0.9986`). Never attach real currency symbols (`$`, `₹`, `¥`) to simulated costs. |
| Cost denominator | All costs expressed per normalized unit | Scale-invariant for policy comparisons (ratios `Cu/Co` matter most). |
| Observed `sale_amount` during stockouts | Treated as right-censored lower bound on true demand | `hours_stock_status == 1` marks stockout hours; partial-hour sales (`2.88%` of OOS cells) are preserved as lower bounds, not discarded. |
| `discount == 0.0` anomaly products | Flagged for exclusion (or separate segment) in Phase 2+ | 99.2% of `discount == 0.0` rows are `product_id` `267` and `589` (15× normal volume, 0% full stockouts). Likely free/accessory/sentinel SKUs that would distort cost totals. |

## 2. Inventory Simulator Economics (Provisional)

| Parameter | Baseline Default | Sensitivity Grid (Phase 4) | Notes |
|---|---|---|---|
| Shortage cost `Cu` | `3.0` cost units / normalized unit | `Cu/Co` ∈ `{2, 3, 5, 9}` | Lost margin + goodwill penalty for unmet demand |
| Excess / waste cost `Co` | `1.0` cost units / normalized unit | Fixed at `1.0` while varying `Cu` | Disposal + unit cost of expired inventory |
| Holding cost `h` | `0.05` cost units / unit / day | To test `0.0, 0.05, 0.15` | Refrigeration & storage cost |
| Implied newsvendor target quantile | `Cu / (Cu + Co) = 0.75` | `0.67, 0.75, 0.83, 0.90` | Exact only for single-period non-perishable; starting heuristic for multi-period perishable |
| Shelf life | `3` days (FIFO/FEFO batch aging) | `{1, 2, 3, 5, 7}` days | Typical fresh produce / short-life chilled SKU archetype |
| Review period `R` | `1` day | Fixed | Daily store replenishment cycle |
| Initial stock on hand | Simulated warm-up (e.g., 7 days prior to scoring window) | Verify sensitivity | Avoids cold-start bias |

## 3. Supply Lead-Time Scenarios ("What-If", Not Forecasts)

| Scenario | Discrete Lead Time (days) | Probabilities | Mean LT | Purpose |
|---|---|---|---|---|
| **Calm** | `[1]` | `[1.0]` | `1.00` | Fixed-lead-time benchmark |
| **Variable** | `[1, 2, 3]` | `[0.60, 0.30, 0.10]` | `1.50` | Routine supplier & routing variability |
| **Disrupted** | `[1, 2, 3, 5, 7]` | `[0.30, 0.25, 0.20, 0.15, 0.10]` | `2.80` | Stress-test tail delays (what-if only) |

## 4. Intended User & Decision (Working Hypothesis — To Be Validated)

- **Working assumption:** A perishable-goods replenishment planner who reviews daily store-product recommendations each morning/evening and decides how many units to order for each store.
- **Key workflow requirements to validate with target users in Phase 5 (P7):**
  - What forecast horizon matters most (`1` day, `3` days, `7` days)?
  - Do planners prefer order quantity + confidence band, or stock-risk tier + reason code?
  - Which override reasons occur in practice (local event, display space, supplier cap, weather)?
  - What acceptable trade-off between fill rate and waste applies across categories?

## 5. Evaluation Design Decisions

- **Rolling-origin splits (in time order):** 3 rolling 7-day validation folds within the 90-day train period; `data/eval.parquet` (`2024-06-26` to `2024-07-02`) remains untouched until final reporting.
- **No circular testing:** P1 recovery methods are evaluated on *fully in-stock day windows* inside `train` with realistic artificial censoring patterns, not on the model's own imputed demand.
- **Documented bias of in-stock backtest:** Because stockouts correlate with higher-demand/harder items, the fully in-stock subset is biased toward calmer days and must be reported alongside full-subset behavior.
