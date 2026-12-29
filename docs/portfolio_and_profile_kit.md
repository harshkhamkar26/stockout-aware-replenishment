# Portfolio, GitHub Profile & Resume Kit — ShelfPulse

Ready-to-paste, evidence-backed copy matching every number verified in this repository.

## Project Identity
- **Name:** **ShelfPulse** *(formerly Project 03: Stockout-Aware, Disruption-Ready Replenishment)*
- **GitHub Repo:** https://github.com/harshkhamkar26/stockout-aware-replenishment
- **Deployment mode:** Local Python app (`streamlit run app/dashboard.py` + optional FastAPI `uvicorn`) — **not deployed to Vercel** (intentionally local for zero-cost SciPy/LightGBM/Parquet execution).

## One-Line Pitch
> Plain-English perishable replenishment studio that corrects for hidden stockout demand, stress-tests unpredictable delivery lead times, self-adjusts uncertainty ranges, splits tight cash & fridge space with MILP, and evaluates clearance markdowns, case-pack rounding, and waste CO₂e — all with human-in-the-loop approval.

## Resume Bullets (3 Crisp Options)
- **Built ShelfPulse** (`FreshRetailNet-50K`, 4.5M rows, CC BY 4.0): recovered stockout-censored demand non-circularly (`4,696` clean days masked with empirical stockouts), cutting daily WAPE **47%** (`0.5016 → 0.2639`) and under-forecast bias from **`-50.2% → +3.6%`**.
- **Engineered decision-cost optimization & drift safety:** joint `(demand, lead_time)` Monte Carlo order-up-to cut disrupted holdout cost **36.4%** (`eval.parquet`, fill rate **`59.1% → 86.8%`**); added a per-batch Freshness Limit + end-of-day markdown rescue beating baseline across **1d (`-25.8%`), 2d (`-10.4%`), and 3d (`-35.5%`)** shelf lives; restored 80% interval coverage (`72.45% → 80.18%`) via online Adaptive Conformal Inference.
- **Shipped exact MILP allocation & human-first UI:** HiGHS mixed-integer budget/cold-space/MOQ splitter outperformed greedy priority by **`+10.7%` to `+27.8%`** while funding **2.5×–3.6× more SKUs**; delivered FastAPI + native-dark Streamlit workbench (`ShelfPulse`) with 4 custom interactive SVG/JS instruments, JSONL override logging, and **`29 passed`** tests.

## Portfolio Website Card JSON (`harshkhamkar26/portfolio`)
```json
{
  "title": "ShelfPulse",
  "subtitle": "Stockout-Aware Perishable Replenishment Studio",
  "status": "Complete · Local App (29/29 pytest)",
  "repo": "https://github.com/harshkhamkar26/stockout-aware-replenishment",
  "tags": ["Python", "LightGBM", "Operations Research", "HiGHS MILP", "FastAPI", "Streamlit", "Altair"],
  "summary": "Reproducible prototype correcting empty-shelf demand bias, simulating late deliveries, self-adjusting forecast ranges (ACI), splitting limited budget & cold space with MILP, and testing markdown rescue, case-pack rounding, and waste CO2e — with every assumption labeled and no real savings claimed.",
  "highlights": [
    "-47% daily error from missing-sales fix (0.5016 -> 0.2639)",
    "-36.4% disrupted cost on untouched summer holdout",
    "+27.8% extra value from MILP vs greedy under crisis budget",
    "72.5% -> 80.2% coverage via online ACI (2d rush detection)",
    "P8 markdown + P5+ cap beats baseline at 1d, 2d & 3d shelf life"
  ]
}
```
