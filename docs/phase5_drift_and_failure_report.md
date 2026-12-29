# Phase 5 Report — Drift Monitoring (P4), Adaptive Conformal Calibration & Failure Catalog

**Generated:** 2026-12-29  
**Reproduce:** `python -m pytest -q && python scripts/run_phase5_drift_stress.py`  
**Source outputs:** `data/audits/phase5_summary.json`, `data/audits/phase5_drift_metrics.csv`, `data/audits/phase5_spike_stress_trace.csv`, `data/audits/phase5_delay_stress_trace.csv`

## 1. Real Validation Stream — Fixing Under-Coverage with Online ACI

Using strictly chronological daily updates on **uncensored observations only** (`n = 5,811`, `2024-06-05` to `2024-06-25`, nominal target **80%**):

| Metric | Uncalibrated `[q10, q90]` | ACI-Calibrated `[cal_q10, cal_q90]` | Change |
|---|---:|---:|---:|
| Coverage — all 21 days | 72.45% | **80.18%** | **+7.73 pp** |
| Coverage — post-3d warm-up | 72.82% | **81.12%** | **+8.30 pp** |
| Coverage — last 7 days | 75.60% | **81.02%** | **+5.42 pp** |
| Mean interval width (post-3d) | 1.0704 | 1.2258 | +14.5% (mean margin `0.079`) |

Censored observations are skipped during conformity-score updates so stockout truncation does not corrupt calibration.

## 2. Injected Shock Stress Tests

| Stress Test | Shock | Detection Delay | Calm False-Alarm Rate | Raw Coverage (Calm → Early 10d → Late 20d) | ACI Coverage (Calm → Early 10d → Late 20d) |
|---|---|---:|---:|---|---|
| Demand spike (`+80%`) | Day 30 (`2.0 → 3.6`) | **2 days** | **3.3%** (`1/30`) | `93.3% → 0.0% → 0.0%` | `96.7% → 20.0% →` **`80.0%`** (margin `+1.372`) |
| Supplier delay | Day 30 (`1.2d → 4.43d`) | **3 days** | **0.0%** (`0/30`) | — | — |

## 3. P7 Recommendation Snapshot & Human-in-the-Loop Controls

- Precomputed `data/processed/phase5_recommendations.parquet`: **`1,200` rows** (`400` series × `3` what-if scenarios) on `2024-06-25`.
- Series flagged for planner review under rolling drift thresholds (`|bias| > 0.25` or `coverage < 0.65`, `min_obs = 5`): **`149 / 400`** (`37.3%`).
- **API (`src/replenishment/api.py`):** `/health`, `/recommendations`, `/recommend`, `/overrides` (`GET`/`POST`), `/metrics/summary` — verified via `TestClient`.
- **Dashboard (`app/dashboard.py`):** Interactive 4-tab Streamlit app labeling every simulated assumption, surfacing P5 shelf-life warnings (`≤ 2d`), deterministic plain-language explanations (no LLM calculates quantities), and persistent JSONL planner override logging.

## 4. Consolidated Failure-Case Catalog (Phases 1–5)

| Phase | Failure / Limitation Observed | Evidence | Practical Mitigation |
|---|---|---|---|
| **1 (Data)** | Sentinel `discount == 0.0` SKUs distort volume & cost | 99.2% of `16,039` train rows in SKUs `267`/`589` (`15.2×` volume) | Exclude series with `discount <= 0` from main benchmark |
| **1 (Data)** | Zero stockout-free series; `precpt > 0` on 99.8% rows | Min series stockout rate `5.56%`; median `42.22%` | Evaluate recovery on clean *day windows*; exclude observed weather |
| **2 (Sim)** | Naive normal safety stock (`z=0.674`) raises cost in calm 3d stock | `+11.8%` cost (`1,506.71 → 1,683.79`), waste doubles | Don't apply static normal buffers blindly to short-life goods |
| **3 (P1)** | Single-hour cell WAPE > 1.0 | `1.22–1.25` vs `1.00` zero baseline | Evaluate at daily replenishment horizon (`0.5016 → 0.2639`) |
| **3 (P1)** | Same-day scaling hurts sparse low-volume SKUs | `lgbm_hybrid` `0.3444` vs `lgbm_direct` `0.3277` | Route low-volume SKUs to direct model, high-volume to hybrid |
| **4 (P5)** | Joint `(D, L)` MC order-up-to fails on `1–2d` shelf life | `+51.7%` cost at `1d`, `+28.0%` at `2d` (`variable`) | Enforce age-aware cap or flag warning whenever `shelf_life <= 2d` |
| **4 (P1/P2)** | Recovered model wins shifted holdout WAPE yet adds waste vs observed sales | Holdout WAPE `0.3651` vs `0.3772`, sim cost `1,175.84` vs `1,060.84` | Report uncensored accuracy & censored sim cost side-by-side |
| **4/5 (P4)** | Uncalibrated quantiles under-cover under regime shift | `72.45%` val / `71.39%` holdout vs `80%` nominal | Apply online ACI (`72.45% → 80.18%` coverage) |
