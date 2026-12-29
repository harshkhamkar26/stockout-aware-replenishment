# Architecture, Limitations & Portfolio Summary

## 1. System Architecture

```mermaid
flowchart LR
    A["FreshRetailNet-50K\n(Hourly Sales + Stockout Flags)"] --> B["Validation & Leakage Guards\n(data_loader.py)"]
    B --> C["P1 Demand Recovery\n(Intraday Profile / LGBM)"]
    C --> D["Causal Quantile Forecasting\n(LightGBM q10..q90)"]
    D --> E["P4 Online ACI & Drift Monitor\n(monitoring.py)"]
    E --> F["P2/P3 Joint (D, L) MC Policy\n(policies.py)"]
    G["Explicit Assumptions\n(Cu, Co, h, shelf_life, L scenarios)"] --> F
    G --> H["P5 FIFO Perishable Simulator\n(simulator.py)"]
    F --> H
    F --> I["Deterministic Explanations\n(explain.py)"]
    I --> J["FastAPI + Streamlit UI\n(api.py / dashboard.py)"]
    J --> K["Human Planner Override\n(planner_overrides.jsonl)"]
```

## 2. Portfolio Summary (Every Claim Backed by Repository Evidence)

- **Audited 4.5M+ rows of real censored retail demand (`FreshRetailNet-50K`, CC BY 4.0):** Uncovered two sentinel `discount == 0` SKUs driving 99.2% of anomalies (`15.2×` normal sales), zero stockout-free series (median `42.2%` stockout-day rate), a real `+73.8%` cross-sectional stockout spike on `2024-04-08`, and a `+19.5%` summer demand shift in `eval.parquet`. *Evidence:* `docs/phase1_audit_report.md`, `data/audits/phase1_audit_summary.json`.
- **Eliminated systematic censoring bias non-circularly (P1):** On `4,696` all-24-hour in-stock days masked with real empirical stockout patterns, `lgbm_direct` cut daily WAPE **47%** (`0.5016 → 0.2639`) and bias from **`-50.2%` → `+3.6%`** (`lgbm_hybrid` `+2.2%`, winning on high-volume SKUs at `0.2228`). *Evidence:* `docs/phase3_recovery_report.md`, `data/audits/phase3_recovery_overall.csv`.
- **Proved WAPE ≠ Decision Cost (P2) & cut disruption cost up to 37% (P3):** On the untouched summer holdout (`eval.parquet`), the joint `(demand, lead_time)` Monte Carlo policy cut simulated cost by **-10.1%** (`calm`), **-24.8%** (`variable`), and **-36.4%** (`disrupted`, fill rate **`59.1% → 86.8%`**). *Evidence:* `docs/phase4_evaluation_report.md`, `data/audits/phase4_eval_holdout.csv`.
- **Characterized the exact P5 perishability boundary:** Under `variable` supply, joint MC order-up-to **loses** at `1–2d` shelf life (`+51.7%` / `+28.0%` cost from expiration pileups) and dominates at `3d` (`-21.8%`), `5d` (`-55.7%`), and `7d` (`-61.8%`). *Evidence:* `data/audits/phase4_sensitivity.csv`.
- **Restored interval calibration & detected shocks rapidly (P4):** Online Adaptive Conformal Inference raised real validation 80% coverage from **`72.45%` → `80.18%`** (`+14.5%` width), detected an injected `+80%` demand spike in **`2` days** (recovering coverage from **`0% → 80%`**, `3.3%` calm false alarms), and detected a supplier delay shift in **`3` days** (`0%` false alarms). *Evidence:* `docs/phase5_drift_and_failure_report.md`, `data/audits/phase5_summary.json`.
- **Shipped tested, human-in-the-loop serving stack (P7):** FastAPI + Streamlit dashboard with explicit assumption labels, shelf-life risk warnings, deterministic plain-language reasons (no LLM calculates quantities), and JSONL override logging. **`26 passed`** automated tests.
- **Closed the P5 `1–2d` failure mode & solved P6 multi-SKU allocation:** Adding a perishable sellability batch cap flipped `shelf_life = 1d` from **+45.5% worse** to **-17.7% better** than baseline (cutting waste `219.4% → 57.6%`). Exact HiGHS MILP allocation under budget, cold-storage space, and MOQ constraints beat greedy priority by **+10.7% (moderate) / +20.1% (tight) / +27.8% (crisis)** while funding **2.5×–3.6× more SKUs**. *Evidence:* `docs/phase6_extensions_report.md`, `data/audits/phase6_p5_cap_sweep.csv`, `data/audits/phase6_p6_allocation.csv`.

## 3. Limitations & Responsible Use

1. **No real financial savings claimed:** `sale_amount` is globally normalized; costs, lead times, shelf life, and starting stock are simulation assumptions (never labeled as currency).
2. **Short history (90+7 days):** Annual seasonality cannot be learned on `FRN-50K`.
3. **Single platform:** Results describe one fresh-retail fulfillment platform, not general grocery retail.
4. **User validation pending:** P7 usability interviews with real replenishment planners have not yet been conducted (working persona remains an explicit hypothesis).
5. **Artificial censoring ≠ real stockouts:** Backtests on fully in-stock days slightly favor easier, calmer SKU-days (disclosed in `docs/phase3_recovery_report.md`).

## 4. Future Work

- **Longer horizon & foundation models:** Validate on `FreshRetailNet-LT` (`315 MB` train, 1+ year history) and benchmark `Chronos-2` once GPU/PyTorch budget is allocated.
- **P7 user study:** Conduct structured challenge sessions with 3–5 planners using the Streamlit dashboard override log.
- **Short demo video:** Record a 2–3 minute walkthrough of all 4 dashboard tabs and one API `/recommend` + `/overrides` call.
