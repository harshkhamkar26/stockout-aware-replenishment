# Project 03: Stockout-Aware, Disruption-Ready Replenishment

**Domain:** Forecasting / Operations Research
**Status:** Phase 1 — Discovery and data audit
**Primary objective:** Build a reproducible prototype that recommends *what to order, and how much*, when sales data hides true demand and supply is unreliable.

## 1. Problem statement

A shop sells out of strawberries at 11 AM. The system records the units sold, not the units customers wanted. A model trained on those sales forecasts too low, the shop orders too little, and it sells out again.

Supply is uncertain too. Lead times move, routes get disrupted and costs change. In Netstock's 2026 planning benchmark, supplier lead-time swings ranked as the top inventory planning challenge.

**Core question:** Can a replenishment system that corrects for hidden demand and plans for uncertain lead times make lower-cost decisions than a standard forecast plus reorder point?

## 2. What makes this different

| Typical project | This project |
|---|---|
| Treats sales as demand | Treats sales during stockouts as incomplete |
| Picks the model with the lowest error | Picks the model with the lowest decision cost |
| Assumes a fixed lead time | Samples lead times and stress-tests them |
| Gives one forecast number | Gives a demand range and an order quantity |
| Reports average performance | Shows where and when the system fails |

## 3. Complex problems and proposed solutions

### P1. Stockouts hide true demand
- **Solution:** Estimate demand in out-of-stock hours from in-stock hours, time of day, product, store and promotion. Start with a simple intraday profile, then try an ML imputer.
- **Proof:** Hide sales in fully in-stock days using realistic stockout patterns, then measure how well each method recovers them.
- **Limit:** Artificial hiding cannot fully reproduce why real stockouts happen.

### P2. A more accurate forecast may not give a better order
- **Solution:** Forecast quantiles and set the target from the cost of running short (Cu) against the cost of excess (Co): `target quantile = Cu / (Cu + Co)`. This is exact for the single-period newsvendor case and only a starting heuristic here.
- **Proof:** Compare model rankings by WAPE and by simulated cost.

### P3. Lead times are unstable
- **Solution:** Simulate demand paths and lead times together. Order up to the chosen quantile of demand over lead time plus review period, minus usable stock and open orders. Do not add up daily quantiles.
- **Proof:** Compare against a fixed-lead-time reorder point under calm, variable and disrupted supply.

### P4. Conditions change suddenly
- **Solution:** Monitor forecast bias and interval coverage. When they drift, widen ranges with adaptive conformal calibration and flag the items for review.
- **Proof:** Inject demand spikes and supplier delays, then measure detection delay, false alarms and recovery.

### P5. Fresh products expire
- **Solution:** Track stock by age, sell oldest first and count waste as a cost.
- **Proof:** Report the trade-off between availability and waste.

### P6. Products compete for limited budget and space (stretch)
- **Solution:** Use OR-Tools to allocate orders under capacity, budget and minimum-order constraints.
- **Proof:** Compare with a simple priority rule.

### P7. Users may not trust a black box
- **Solution:** Show the demand range, stock position, lead-time assumption and reason for each order. Allow overrides and log them.
- **Proof:** Ask a few target users to explain and challenge sample recommendations.

## 4. Intended user and decision

Working assumption, to be validated: a replenishment planner for perishable goods who decides each day how much of each product each store should receive.

## 5. Data strategy

**Primary candidate:** [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K), released under CC BY 4.0. It has 50,000 store-product series of hourly sales from 898 stores, with stockout annotations and about 20% stockout data.

Check these before committing:
- History is short (about 90 days in the original release), so annual seasonality cannot be learned. A longer variant, FreshRetailNet-LT, is worth inspecting.
- Confirm units and any scaling before attaching money to quantities.
- Do not assume supplier lead times, costs, shelf life or stock on hand are available. State each as a simulation assumption.
- It describes one platform, not retail in general.

**Leakage rules:**
- Never use future stockout flags.
- Use future weather only if it was a forecast available at the time, not the observed value.
- Use future discounts or activities only if they would have been planned in advance.

**Splits:** Use rolling-origin validation in time order. Keep the last period untouched. Score forecast error on uncensored observations.

Also record source, access date, license, fields, a data dictionary and validation checks.

## 6. Methods

| Layer | Baseline | Advanced |
|---|---|---|
| Demand recovery | None (raw sales) | Intraday profile, ML imputer |
| Forecasting | Weekly seasonal-naive, moving average | LightGBM quantile; one pretrained model such as Chronos-2 |
| Inventory | Fixed reorder point | Quantile order-up-to with lead-time simulation |

Add complexity only if it improves on the baseline. Check each pretrained model's license and compute needs.

## 7. Evaluation

**The central experiment** changes one thing at a time:

1. Raw sales + baseline policy
2. Recovered demand + baseline policy
3. Recovered demand + quantile forecast + baseline policy
4. Recovered demand + quantile forecast + uncertainty-aware policy

This shows which part creates any improvement.

**Avoid circular testing:** Do not treat the model's own recovered demand as the truth. Backtest on fully in-stock periods, hiding some sales from the model. Report that this subset may be biased toward easier items.

**Metrics:**
- Forecast: WAPE, bias, pinball loss, interval coverage.
- Decision: fill rate, stockout rate, waste, holding cost, total simulated cost.
- Robustness: results by product segment, sales volume and disruption scenario.
- Sensitivity: cost ratio, shelf life and lead-time distribution.

A negative result counts, if it is reproducible and explained.

## 8. Architecture

```text
Hourly sales + stockout flags
  -> Validation and leakage checks
  -> Demand recovery
  -> Quantile forecasting
  -> Inventory simulator <- lead-time, cost and shelf-life assumptions
  -> Order recommendation
  -> API and dashboard -> planner override
  -> Logs and drift monitoring
```

**Technology:** Python, Pandas, DuckDB or PostgreSQL, statsmodels, LightGBM, FastAPI, Streamlit or Plotly. OR-Tools only for P6.

An optional language model may explain a recommendation in plain words. It must not calculate or change order quantities.

## 9. Delivery phases

| Phase | Work | Move on when |
|---|---|---|
| 1. Discovery | Audit data, choose a subset of a few hundred series, validate the user | Data gaps and assumptions are written down |
| 2. Baselines | Simple forecasts and inventory simulator | Simulator passes hand-checked tests |
| 3. Hidden demand | P1 and artificial-censoring test | Recovery is compared with raw sales |
| 4. Decisions | P2, P3 and P5 | Central experiment is reproducible |
| 5. Stress and demo | P4, P7, dashboard | Failure cases are documented |

**Minimum viable version:** P1, P2, P3 and P5. Add P4 and P7 next. P6 is a stretch goal.

## 10. Non-goals

- Claiming real savings from simulated results.
- Claiming to predict wars, tariffs or other disruptions.
- Connecting to a real ordering system.
- Using future information in features.
- Adding deep learning or agents without a measured need.

## 11. Risks and responsible use

- Label every assumed value in the dashboard.
- Keep a human in control of orders.
- Watch for low-volume items being consistently under-served.
- Present disruption scenarios as "what if", not predictions.

## 12. Deliverables

- Problem statement, data card and data dictionary.
- Reproducible scripts, tests and setup instructions.
- Demand-recovery and model comparisons.
- Evaluation report with failure analysis.
- Working API and dashboard.
- Architecture diagram, limitations and future work.
- Short demo video and portfolio summary.

## 13. Suggested target roles

Data Scientist, Forecasting Analyst, Supply Chain Analyst, Decision Scientist

## 14. Completion criteria

The evaluation can be reproduced, the main workflow runs, limitations are documented, and every portfolio claim is supported by repository evidence.

## 15. Current status

- **Implemented & Verified:** **ShelfPulse** — all problems **P1–P10** (Phases 1–7) complete, reproducible, visually audited in Chrome across all 5 tabs, and verified with **`29 passed`** unit & API tests.
- **Deployment:** Localhost only (`http://localhost:8501` Streamlit UI, `http://127.0.0.1:8008/docs` FastAPI) — intentionally not deployed to Vercel.
- **Reports:** [phase1_audit_report.md](docs/phase1_audit_report.md) through [phase7_industry_readiness_report.md](docs/phase7_industry_readiness_report.md), [architecture_and_portfolio_summary.md](docs/architecture_and_portfolio_summary.md), [frontend_design_prompt.md](docs/frontend_design_prompt.md), and [portfolio_and_profile_kit.md](docs/portfolio_and_profile_kit.md).
- **Future enterprise roadmap (requires external data/systems):** Cross-SKU substitution, multi-echelon DC transfers, live ERP/WMS & weather APIs, `FRN-LT` / `Chronos-2` benchmarks, and live planner interviews.

## Sources

- Netstock 2026 benchmark, as reported by Yahoo Finance: https://finance.yahoo.com/small-business/articles/china-lead-time-concerns-surge-171743334.html
- FreshRetailNet-50K paper: https://arxiv.org/abs/2505.16319
- Chronos-2 paper: https://arxiv.org/abs/2510.15821
