"""Append-only JSONL planner override logger (P7 human-in-the-loop audit trail)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_OVERRIDE_LOG = Path(__file__).resolve().parents[2] / "data" / "audits" / "planner_overrides.jsonl"


def append_override(
    *,
    store_id: int,
    product_id: int,
    scenario: str,
    recommended_qty: float,
    override_qty: float,
    reason_code: str,
    note: str = "",
    planner_id: str = "planner",
    log_path: Path = DEFAULT_OVERRIDE_LOG,
) -> dict[str, object]:
    """Append a single validated planner override event to the JSONL log."""
    if override_qty < 0:
        raise ValueError("override_qty must be non-negative")
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "planner_id": planner_id.strip() or "planner",
        "store_id": int(store_id),
        "product_id": int(product_id),
        "scenario": str(scenario),
        "recommended_qty": round(float(recommended_qty), 4),
        "override_qty": round(float(override_qty), 4),
        "delta_qty": round(float(override_qty - recommended_qty), 4),
        "reason_code": str(reason_code).strip(),
        "note": str(note).strip(),
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


def read_overrides(log_path: Path = DEFAULT_OVERRIDE_LOG, limit: int = 100) -> list[dict[str, object]]:
    """Read the most recent planner override events (newest first)."""
    log_path = Path(log_path)
    if not log_path.exists():
        return []
    lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    events = [json.loads(ln) for ln in lines]
    events.reverse()
    return events[:limit]
