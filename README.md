# Project 03: Stockout-Aware, Disruption-Ready Replenishment

Reproducible prototype evaluating whether correcting for stockout-censored demand and planning for uncertain lead times produces lower-cost perishable replenishment decisions than a standard forecast + fixed reorder point.

See [Project_03_supply_chain_forecasting_and_optimization.md](Project_03_supply_chain_forecasting_and_optimization.md) for the full proposal.

## Current status

**All planned problems P1–P7 implemented and verified — `26 passed` tests.**

- **Phase 1 (Discovery & audit):** Clean 400-series subset (`0` sentinel `discount <= 0` rows), data card, dictionary, and assumptions.
- **Phase 2 (Baselines & simulator):** Hand-tested FIFO/FEFO perishable simulator + 3-fold rolling-origin baselines.
- **Phase 3 (P1 hidden demand):** Non-circular artificial-censoring benchmark (`lgbm_direct` WAPE `0.5016 → 0.2639`, bias `-50.2% → +3.6%`).
- **Phase 4 (P2, P3, P5 decisions):** Central 4-step ablation, `Cu/Co` & shelf-life sweeps, and untouched `eval.parquet` holdout (`-10.1%` calm, `-24.8%` variable, `-36.4%` disrupted cost vs baseline).
- **Phase 5 (P4 & P7 stress & demo):** Online ACI calibration (`72.45% → 80.18%` coverage), shock stress tests (2d demand spike / 3d supplier delay detection), FastAPI service, Streamlit dashboard, and planner override logging.
- **Phase 6 (P5+ cap & P6 MILP):** Perishable batch cap flips `shelf_life = 1d` to **`-17.7%`** vs baseline (cutting waste `219.4% → 57.6%`); exact HiGHS MILP allocation beats greedy priority by **`+10.7%` to `+27.8%`** while funding 2.5×–3.6× more SKUs.

## Quickstart

```powershell
# 1. Run full test suite
python -m pytest -q

# 2. Reproduce Phases 1-6 from raw data
python scripts/download_data.py
python scripts/audit_phase1.py
python scripts/run_phase2_baselines.py
python scripts/run_phase3_recovery.py
python scripts/run_phase4_experiments.py
python scripts/run_phase5_drift_stress.py
python scripts/run_phase6_extensions.py

# 3. Launch FastAPI service
uvicorn replenishment.api:app --app-dir src --reload

# 4. Launch Streamlit dashboard
streamlit run app/dashboard.py
```

## Documentation

- [docs/architecture_and_portfolio_summary.md](docs/architecture_and_portfolio_summary.md) — Mermaid architecture, evidence-backed portfolio bullets, limitations, future work.
- [docs/frontend_design_prompt.md](docs/frontend_design_prompt.md) — UI/UX design prompt & system tokens behind *The 6 AM Produce Desk* (`app/dashboard.py`, `app/ui_theme.py`, `app/charts.py`).
- [docs/data_card.md](docs/data_card.md) · [docs/data_dictionary.md](docs/data_dictionary.md) · [docs/assumptions.md](docs/assumptions.md)
- [docs/phase1_audit_report.md](docs/phase1_audit_report.md) — Data quality, sentinel SKUs, stockout anatomy.
- [docs/phase2_baseline_report.md](docs/phase2_baseline_report.md) — Baselines & FIFO simulator benchmark.
- [docs/phase3_recovery_report.md](docs/phase3_recovery_report.md) — P1 demand recovery artificial-censoring proof.
- [docs/phase4_evaluation_report.md](docs/phase4_evaluation_report.md) — Central 4-step ablation, sensitivity sweeps, holdout.
- [docs/phase5_drift_and_failure_report.md](docs/phase5_drift_and_failure_report.md) — ACI calibration, shock stress tests, consolidated failure catalog.
- [docs/phase6_extensions_report.md](docs/phase6_extensions_report.md) — P5+ perishable batch cap & P6 HiGHS MILP constrained allocation.

## Repository layout

```text
configs/assumptions.yaml        # Explicit simulation & subset selection configuration
data/raw/                       # Gitignored raw parquet downloads
data/processed/                 # Gitignored curated working subset
data/audits/                    # Committed audit metadata & summary statistics
docs/                           # Data card, dictionary, assumptions, audit report
src/replenishment/              # Core library (validation, subset selection, later phases)
scripts/                        # Reproducible download and audit scripts
tests/                          # Automated tests
```
