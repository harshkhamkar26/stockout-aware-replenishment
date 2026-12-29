"""FastAPI service exposing explainable replenishment recommendations and override logs (P7)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from replenishment.explain import build_recommendation_explanation
from replenishment.override_log import append_override, read_overrides
from replenishment.policies import compute_joint_order_up_to

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "assumptions.yaml"
AUDIT_DIR = ROOT / "data" / "audits"
RECS_PATH = ROOT / "data" / "processed" / "phase5_recommendations.parquet"

app = FastAPI(
    title="Project 03 — Stockout-Aware Replenishment API",
    version="0.1.0",
    description=(
        "Decision-support prototype returning explainable replenishment quantities "
        "with explicit simulation assumptions and planner override logging. "
        "No LLM calculates or alters order quantities."
    ),
)


class RecommendRequest(BaseModel):
    store_id: int
    product_id: int
    scenario: str = Field(default="variable", pattern="^(calm|variable|disrupted)$")
    q10: float = Field(ge=0.0)
    q25: float = Field(ge=0.0)
    q50: float = Field(ge=0.0)
    q75: float = Field(ge=0.0)
    q90: float = Field(ge=0.0)
    usable_on_hand: float = Field(ge=0.0)
    on_order_pipeline: float = Field(default=0.0, ge=0.0)
    shortage_cost_cu: float | None = Field(default=None, gt=0.0)
    excess_waste_cost_co: float | None = Field(default=None, gt=0.0)
    shelf_life_days: int | None = Field(default=None, ge=1)


class OverrideRequest(BaseModel):
    store_id: int
    product_id: int
    scenario: str = Field(default="variable")
    recommended_qty: float = Field(ge=0.0)
    override_qty: float = Field(ge=0.0)
    reason_code: str = Field(min_length=2, max_length=64)
    note: str = Field(default="", max_length=500)
    planner_id: str = Field(default="planner", max_length=64)


def _load_cfg() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def _override_log_path() -> Path:
    custom = os.environ.get("REPLENISHMENT_OVERRIDE_LOG")
    return Path(custom) if custom else AUDIT_DIR / "planner_overrides.jsonl"


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "recommendations_snapshot_available": RECS_PATH.exists(),
        "note": "All monetary/lead-time/shelf-life figures are labeled simulation assumptions.",
    }


@app.get("/recommendations")
def list_recommendations(
    scenario: str = Query(default="variable", pattern="^(calm|variable|disrupted)$"),
    store_id: int | None = None,
    product_id: int | None = None,
    drift_only: bool = False,
    limit: int = Query(default=50, ge=1, le=500),
) -> dict[str, object]:
    if not RECS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Recommendation snapshot not generated yet. Run scripts/run_phase5_drift_stress.py.",
        )
    df = pd.read_parquet(RECS_PATH)
    sub = df[df["scenario"] == scenario]
    if store_id is not None:
        sub = sub[sub["store_id"] == store_id]
    if product_id is not None:
        sub = sub[sub["product_id"] == product_id]
    if drift_only:
        sub = sub[sub["drift_flagged"] == True]  # noqa: E712
    records = sub.head(limit).to_dict(orient="records")
    return {"count": len(records), "scenario": scenario, "items": records}


@app.post("/recommend")
def recommend_single(req: RecommendRequest) -> dict[str, object]:
    cfg = _load_cfg()
    scen_cfg = cfg["lead_time_scenarios"][req.scenario]
    lt_vals = np.array(scen_cfg["values_days"], dtype=np.int64)
    lt_probs = np.array(scen_cfg["probabilities"], dtype=np.float64)
    lt_mean = float(np.sum(lt_vals * lt_probs))

    cu = req.shortage_cost_cu if req.shortage_cost_cu is not None else float(cfg["costs"]["shortage_cost_cu"])
    co = req.excess_waste_cost_co if req.excess_waste_cost_co is not None else float(cfg["costs"]["excess_waste_cost_co"])
    shelf_life = req.shelf_life_days if req.shelf_life_days is not None else int(cfg["shelf_life_days"]["default"])
    target_q = cu / (cu + co)

    q_probs = np.array([0.10, 0.25, 0.50, 0.75, 0.90], dtype=np.float64)
    q_vals = np.sort(np.array([req.q10, req.q25, req.q50, req.q75, req.q90], dtype=np.float64))
    target_s = compute_joint_order_up_to(
        q_probs=q_probs,
        q_vals=q_vals,
        lead_time_values=lt_vals,
        lead_time_probs=lt_probs,
        review_period_days=int(cfg["review_period_days"]),
        target_quantile=target_q,
        n_sims=500,
        seed=42,
    )
    order_qty = max(0.0, target_s - (req.usable_on_hand + req.on_order_pipeline))

    return build_recommendation_explanation(
        store_id=req.store_id,
        product_id=req.product_id,
        scenario=req.scenario,
        lead_time_mean_days=lt_mean,
        shelf_life_days=shelf_life,
        cu=cu,
        co=co,
        q10=float(q_vals[0]),
        q50=float(q_vals[2]),
        q90=float(q_vals[4]),
        target_order_up_to=target_s,
        usable_on_hand=req.usable_on_hand,
        on_order_pipeline=req.on_order_pipeline,
        recommended_order_qty=order_qty,
    )


@app.post("/overrides")
def create_override(req: OverrideRequest) -> dict[str, object]:
    event = append_override(
        store_id=req.store_id,
        product_id=req.product_id,
        scenario=req.scenario,
        recommended_qty=req.recommended_qty,
        override_qty=req.override_qty,
        reason_code=req.reason_code,
        note=req.note,
        planner_id=req.planner_id,
        log_path=_override_log_path(),
    )
    return {"status": "logged", "event": event}


@app.get("/overrides")
def get_overrides(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, object]:
    events = read_overrides(log_path=_override_log_path(), limit=limit)
    return {"count": len(events), "events": events}


@app.get("/metrics/summary")
def get_metrics_summary() -> dict[str, object]:
    out: dict[str, object] = {}
    for key, filename in [
        ("phase1", "phase1_audit_summary.json"),
        ("phase2", "phase2_summary.json"),
        ("phase3", "phase3_summary.json"),
        ("phase4", "phase4_summary.json"),
        ("phase5", "phase5_summary.json"),
    ]:
        p = AUDIT_DIR / filename
        if p.exists():
            out[key] = json.loads(p.read_text(encoding="utf-8"))
    return out
