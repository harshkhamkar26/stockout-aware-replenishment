# Frontend Design Prompt — "The 6 AM Produce Desk"

> Custom UI/UX brief authored for **Project 03: Stockout-Aware, Disruption-Ready Replenishment** before implementing the upgraded interactive frontend.

## 1. The Core Problem with Generic Forecasting Dashboards

A perishable replenishment planner does **not** wake up at 6 AM wanting to inspect a 40-column spreadsheet, a raw WAPE leaderboard, or a dark-neon "AI cockpit." They need to answer **four questions in under 3 minutes**:

1. **What needs my judgment today?** (Drift-flagged SKUs, imminent stockouts, ultra-short shelf-life traps — *not* 400 rows sorted alphabetically.)
2. **How much should I order, and *why*?** (Median demand + honest uncertainty range + lead-time scenario + stock position + deterministic math — *never* a naked point estimate.)
3. **What happens if I tighten budget, cooler space, or shelf life?** (Interactive what-if controls that run the real Monte Carlo + P5+ cap + HiGHS MILP solvers live, not static screenshots.)
4. **Where does this model fail — and how do I override it cleanly?** (Honest warnings *at the moment of decision*, plus a frictionless, auditable human override trail.)

## 2. Design Prompt

> Design and build **The 6 AM Produce Desk**, an **exception-first replenishment workbench** for perishable-goods planners and portfolio reviewers using **Streamlit + Altair** with zero build step and direct access to the live Python simulation, ACI calibration, P5+ batch cap, and HiGHS MILP solvers.
>
> **Aesthetic direction:** Warm, calm, high-contrast **editorial grocery ops** — crisp parchment canvas (`#F6F4EE`), clean ivory cards (`#FFFFFF`) with hairline warm-stone borders (`#E2DDD2`), deep slate-charcoal ink (`#1B2421`), **Forest Pine** (`#1F5C4A`) primary accent for fresh/healthy states, **Persimmon Amber** (`#C26D1F`) for stockout/drift review flags, **Tomato Clay** (`#B53D32`) for waste/critical failure boundaries, and **Slate Mist** (`#64748B`) for baseline comparisons. Typography uses `Plus Jakarta Sans` for UI copy and `JetBrains Mono` with `tabular-nums` for quantities, costs, and metrics. Every **simulated assumption** (normalized units, `Cu/Co`, shelf life, what-if lead times, placeholder stock positions) wears an explicit **sand pill badge** (`#EFE9D8`) directly at the point of use.
>
> **Avoid:** Dark neon gradients, decorative icon clutter, stock photos, hidden footnotes, fake currency symbols (`$`/`₹`), LLM-invented order quantities, and silent failures.
>
> **Information Architecture (5 focused views):**
> 1. **Today's Desk (Exception-First Triage & Live SKU Sandbox):**
>    - Top triage summary strip counting `Needs Review (Drift)`, `High Stockout Risk`, `Order Ready`, and `Covered / Hold`.
>    - Clickable triage filter + searchable Store-SKU queue sorted by urgency score.
>    - **Live SKU Deep-Dive:** Side-by-side **(a) 21-day validation history + observed vs recovered demand + ACI 80% uncertainty band**, and **(b) 24-hour empirical Stockout Clock** showing *exact hours* when demand peaks vs when this dataset runs out of stock.
>    - **Live What-If Controls:** Adjust `Cu/Co`, `Shelf Life`, `Lead-Time Scenario`, `On-Hand / On-Order`, and toggle **P5+ Perishable Batch Cap** — recomputing target `S`, uncapped order, capped order, and deterministic plain-English reason immediately.
>    - **Fast Override Panel:** One-click reason chips/dropdown, delta preview (`+0.40` / `-0.60`), append-only JSONL audit trail with session feedback.
> 2. **Budget & Space Lab (P6 Interactive MILP):**
>    - Live **Budget %** and **Cold-Storage Space %** sliders + **MOQ** toggle solving the **real `scipy.optimize.milp` (HiGHS)** problem vs **Greedy Priority Rule** in real time on all 400 series.
>    - Displays funded-SKU fairness delta (how many neglected SKUs MILP rescues!), expected net benefit lift, and a side-by-side visual comparison chart.
> 3. **Decision Evidence (P1–P5 Ablation & Failure Flip):**
>    - Clean narrative Altair charts: **Stacked Cost Anatomy** (shortage vs waste vs holding across `exp1 → exp4`), **Untouched Holdout (`eval.parquet`)**, **P1 Artificial-Censoring Recovery Bars**, and the **Shelf-Life Crossover Curve** visually proving how P5+ batch capping flips `shelf_life = 1d` from **+45.5% loss to -17.7% savings**.
> 4. **Drift & Calibration (P4 Online ACI):**
>    - Before/after coverage gauges (`72.45% → 80.18%`), **Demand-Spike (+80%) ACI Recovery Band** with shock-day marker line, and **Supplier Delay (1.2d → 4.4d)** rolling threshold chart.
> 5. **Honesty & Failure Log:**
>    - Complete assumption registry, documented failure-case matrix (severity-coded), data-quality discoveries (sentinel SKUs `267`/`589`), and exact reproduction commands.

## 3. Interaction & Accessibility Checklist

- All numbers aligned with `tabular-nums`; no color-only meaning (every status pairs text + tint).
- Contrast ratio ≥ 4.5:1 for all body, badge, and chart label ink against `#F6F4EE` / `#FFFFFF`.
- Every live solver action surfaces exact assumptions and never hides negative results.
- Graceful fallback message when a local parquet file hasn't been generated yet.
