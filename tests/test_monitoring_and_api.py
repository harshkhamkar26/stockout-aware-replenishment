"""Unit tests for P4 monitoring/ACI calibration, P7 explanations, override log, and FastAPI."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np

from replenishment.api import app
from replenishment.explain import build_recommendation_explanation
from replenishment.monitoring import (
    AdaptiveConformalCalibrator,
    DriftThresholds,
    evaluate_drift_flags,
)
from replenishment.override_log import append_override, read_overrides


def test_aci_widens_interval_after_repeated_misses_and_skips_censored() -> None:
    cal = AdaptiveConformalCalibrator(nominal_alpha=0.20, gamma=0.10, window_size=20)
    # Feed censored misses -> buffer MUST stay empty and margin MUST remain 0
    for _ in range(5):
        cal.update(y_true=5.0, raw_lower=0.5, raw_upper=1.5, is_uncensored=False)
    assert cal.current_margin() == 0.0

    # Feed uncensored misses -> margin MUST grow strictly > 0
    for _ in range(8):
        cal.update(y_true=3.0, raw_lower=0.5, raw_upper=1.5, is_uncensored=True)
    margin = cal.current_margin()
    assert margin > 0.0
    clo, chi, used = cal.calibrate_interval(0.5, 1.5)
    assert used == margin
    assert clo == 0.0  # clamped non-negative
    assert chi == 1.5 + margin


def test_evaluate_drift_flags_catches_bias_coverage_and_supplier_delay() -> None:
    diag = evaluate_drift_flags(
        y_true=np.array([5.0, 5.0, 5.0, 5.0, 5.0]),
        y_pred_med=np.array([2.0, 2.0, 2.0, 2.0, 2.0]),
        lo=np.array([1.0] * 5),
        hi=np.array([3.0] * 5),
        thresholds=DriftThresholds(max_abs_bias=0.20, min_coverage_80=0.70, lt_delay_threshold_days=0.75, min_obs=5),
        observed_lead_times=np.array([4, 5, 5]),
        baseline_mean_lt=1.2,
    )
    assert diag["flagged"] is True
    reasons = " ".join(diag["reasons"])
    assert "bias_drift" in reasons
    assert "coverage_drop" in reasons
    assert "supplier_delay" in reasons


def test_explanation_includes_shelf_life_warning_and_assumptions() -> None:
    rec = build_recommendation_explanation(
        store_id=1,
        product_id=10,
        scenario="variable",
        lead_time_mean_days=1.5,
        shelf_life_days=2,
        cu=3.0,
        co=1.0,
        q10=0.5,
        q50=1.0,
        q90=1.6,
        target_order_up_to=3.2,
        usable_on_hand=1.0,
        on_order_pipeline=0.5,
        recommended_order_qty=1.7,
        drift_flagged=True,
        drift_reasons=["coverage_drop (60.0% < 70%)"],
    )
    assert rec["recommended_order_qty"] == 1.7
    assert "WARNING (P5 shelf-life risk)" in rec["reason"]
    assert "REVIEW FLAG (P4 drift monitor)" in rec["reason"]
    assert "NOT observed in dataset" in rec["assumptions_label"]


def test_override_log_roundtrip(tmp_path: Path) -> None:
    log_file = tmp_path / "overrides.jsonl"
    append_override(
        store_id=1, product_id=10, scenario="variable",
        recommended_qty=2.0, override_qty=1.5,
        reason_code="shelf_cap", note="Cooler full", log_path=log_file,
    )
    events = read_overrides(log_path=log_file)
    assert len(events) == 1
    assert events[0]["delta_qty"] == -0.5
    assert events[0]["reason_code"] == "shelf_cap"


def test_fastapi_endpoints_work_end_to_end(tmp_path: Path, monkeypatch) -> None:
    log_file = tmp_path / "api_overrides.jsonl"
    monkeypatch.setenv("REPLENISHMENT_OVERRIDE_LOG", str(log_file))
    client = TestClient(app)

    assert client.get("/health").status_code == 200

    rec_resp = client.post(
        "/recommend",
        json={
            "store_id": 1, "product_id": 10, "scenario": "variable",
            "q10": 0.4, "q25": 0.7, "q50": 1.0, "q75": 1.3, "q90": 1.7,
            "usable_on_hand": 0.5, "on_order_pipeline": 0.0,
        },
    )
    assert rec_resp.status_code == 200
    body = rec_resp.json()
    assert body["recommended_order_qty"] > 0
    assert "reason" in body

    ov_resp = client.post(
        "/overrides",
        json={
            "store_id": 1, "product_id": 10, "scenario": "variable",
            "recommended_qty": body["recommended_order_qty"],
            "override_qty": 1.0, "reason_code": "local_event", "note": "Rain forecast",
        },
    )
    assert ov_resp.status_code == 200
    assert ov_resp.json()["status"] == "logged"

    lst = client.get("/overrides").json()
    assert lst["count"] == 1
    assert lst["events"][0]["reason_code"] == "local_event"
