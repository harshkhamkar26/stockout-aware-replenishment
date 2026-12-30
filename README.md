# ShelfPulse

**Smart perishable replenishment — even when empty shelves hide true demand and trucks run late.**

*Project 03: Stockout-Aware, Disruption-Ready Replenishment · Built by Harsh Khamkar*

> **Local App Notice:** ShelfPulse is designed to run **locally on your computer** (`http://localhost:8501`) — it is **not deployed to Vercel** so the full LightGBM, Monte Carlo, and SciPy HiGHS MILP solvers run fast and free without serverless timeouts or bundle limits.

---

## How to Start the Website on Localhost

### 1. Clone & install dependencies

**Windows (PowerShell):**
```powershell
git clone https://github.com/harshkhamkar26/stockout-aware-replenishment.git
cd stockout-aware-replenishment
python -m pip install -r requirements.txt
```

**macOS / Linux:**
```bash
git clone https://github.com/harshkhamkar26/stockout-aware-replenishment.git
cd stockout-aware-replenishment
python3 -m pip install -r requirements.txt
```

### 2. Download data & generate reproducible artifacts *(first time only, ~3 min)*

```powershell
python scripts/download_data.py
python scripts/audit_phase1.py
python scripts/run_phase2_baselines.py
python scripts/run_phase3_recovery.py
python scripts/run_phase4_experiments.py
python scripts/run_phase5_drift_stress.py
python scripts/run_phase6_extensions.py
python scripts/run_phase7_industry_readiness.py
```

### 3. Launch the ShelfPulse interactive dashboard

```powershell
python -m streamlit run app/dashboard.py --server.port 8501
```

Open **http://localhost:8501** in your browser. *(Tip: press `Ctrl + C` in the terminal to stop it.)*

### 4. *(Optional)* Launch the REST API & Swagger docs

```powershell
python -m uvicorn replenishment.api:app --app-dir src --host 127.0.0.1 --port 8008
```

Open **http://127.0.0.1:8008/docs** to test `/recommend`, `/recommendations`, `/overrides`, and `/metrics/summary`.

*(If port `8501` or `8008` is already in use, simply change the number, e.g. `--server.port 8502`.)*

### 5. Run all automated tests

```powershell
python -m pytest -q
```

---

## What's Inside the App (Plain English)

| Tab | What You Can Do |
|---|---|
| **Today's Orders** | Triage 400 store items (`Needs Check`, `Running Low`, `Order Now`, `All Good`), hover the **24-hour Sell-Out Clock**, drag live stock inputs to watch the **4-step order formula** update, re-roll **400 What-If Futures**, and save human overrides. |
| **Split My Budget** | Drag cash & fridge-space sliders to run the **exact HiGHS MILP Smart Budget Splitter** live across all 400 items and toggle vs. Simple Ranking on the interactive 25×16 tile map. |
| **Why This Beats Guessing** | Explore the step-by-step cost anatomy, the untouched summer holdout, the **1–2 day Freshness Limit crossover**, and the missing-sales recovery charts. |
| **Surprise & Delay Alerts** | Play/scrub the animated **+80% Shopping Rush** movie showing the self-adjusting safety range recovering from `0% → 80%`, plus the late-truck alert chart. |
| **Limits & How It Works** | Honest boundary cards, a Plain-English-to-Technical translator table, and exact reproduction commands. |

---

## Full Problem Matrix (P1–P10 — All Implemented & Tested)

| ID | Plain-English Problem | Technical Method | Verified Result |
|---|---|---|---|
| **P1** | Empty shelves hide true demand | Hierarchical EB profile + LightGBM Tweedie | Daily WAPE **`0.5016 → 0.2639`**, bias **`-50.2% → +3.6%`** |
| **P2** | Lower forecast error ≠ lower cost | Newsvendor quantile target `Cu / (Cu + Co)` | Lower cost even with worse WAPE (`-13.6%` to `-17.7%`) |
| **P3** | Unstable delivery times | Joint `(D, L)` Monte Carlo order-up-to | Disrupted holdout cost **`-36.4%`** (fill `59.1% → 86.8%`) |
| **P4** | Sudden rushes & truck delays | Online Adaptive Conformal Inference (ACI) | Coverage **`72.45% → 80.18%`** · `2d` rush / `3d` delay alert |
| **P5 / P5+** | Food expires & batches pile up | FIFO aging + per-batch Freshness Limit | `1d` shelf life flipped **`+45.5% loss → -17.7% savings`** |
| **P6** | Tight cash, fridge space & MOQ | Exact `scipy.optimize.milp` (HiGHS) | **`+10.7%` to `+27.8%`** vs greedy · `2.5–3.6×` more SKUs |
| **P7** | Users distrust black-box math | Native-dark **ShelfPulse** UI + JSONL override log | Visually audited in Chrome across all 5 tabs |
| **P8** | Expiring food dumped at full loss | End-of-day clearance markdown rescue | Beats baseline at **1d (`-25.8%`), 2d (`-10.4%`), 3d (`-35.5%`)** |
| **P9** | Food-waste carbon & water footprint | Illustrative Scope 3 CO₂e & water accounting | Markdowns cut smart-policy CO₂e by **`65%`** on 3d stock |
| **P10** | Suppliers ship in case packs | Shortage-aware discrete pack rounding | `0.5` packs add only `+1.7%–4.2%`; `1.0` adds `+7.1%–13.7%` |

**Status:** **`29 passed`** automated tests · Visual Chrome audit complete · Zero real-world financial savings claimed (FreshRetailNet-50K quantities are globally normalized; prices, lead times, shelf life, markdowns, emissions, and starting stock are explicitly labeled simulation assumptions).

---

## Documentation

- [docs/portfolio_and_profile_kit.md](docs/portfolio_and_profile_kit.md) — Resume bullets, pitch, and portfolio card JSON.
- [docs/frontend_design_prompt.md](docs/frontend_design_prompt.md) — Custom UI/UX prompt & design system.
- [docs/architecture_and_portfolio_summary.md](docs/architecture_and_portfolio_summary.md) — Mermaid architecture & evidence summary.
- [docs/data_card.md](docs/data_card.md) · [docs/data_dictionary.md](docs/data_dictionary.md) · [docs/assumptions.md](docs/assumptions.md)
- [docs/phase1_audit_report.md](docs/phase1_audit_report.md) · [docs/phase2_baseline_report.md](docs/phase2_baseline_report.md) · [docs/phase3_recovery_report.md](docs/phase3_recovery_report.md) · [docs/phase4_evaluation_report.md](docs/phase4_evaluation_report.md) · [docs/phase5_drift_and_failure_report.md](docs/phase5_drift_and_failure_report.md) · [docs/phase6_extensions_report.md](docs/phase6_extensions_report.md) · [docs/phase7_industry_readiness_report.md](docs/phase7_industry_readiness_report.md)

## Repository Layout

```text
.streamlit/config.toml      # Native dark botanical theme (#0B1210 + #4AF0B3)
app/                        # ShelfPulse Streamlit UI, theme, Altair charts & 4 SVG/JS widgets
configs/assumptions.yaml    # Explicit simulation assumptions
data/audits/                # Committed CSV/JSON audit outputs & SHA-256 download manifest
docs/                       # Data card, phase reports 1-7, UI prompt & portfolio kit
scripts/                    # Reproducible download & phase runner scripts
src/replenishment/          # Core library (validation, recovery, forecasting, ACI, MILP, P8-P10, API)
tests/                      # 29 automated unit & API tests
```

---

*Part of Harsh Khamkar's **Applied AI & Agentic Systems** track — browse [more projects in this topic](https://github.com/harshkhamkar26?tab=repositories&q=topic%3Aapplied-ai) or return to the [GitHub Profile](https://github.com/harshkhamkar26).*
