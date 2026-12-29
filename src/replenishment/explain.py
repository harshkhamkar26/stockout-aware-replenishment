"""P7: Deterministic plain-language explanation builder for replenishment recommendations.

No LLM ever calculates or alters order quantities. Every assumed value is labeled explicitly.
"""

from __future__ import annotations


def build_recommendation_explanation(
    *,
    store_id: int,
    product_id: int,
    scenario: str,
    lead_time_mean_days: float,
    shelf_life_days: int,
    cu: float,
    co: float,
    q10: float,
    q50: float,
    q90: float,
    target_order_up_to: float,
    usable_on_hand: float,
    on_order_pipeline: float,
    recommended_order_qty: float,
    drift_flagged: bool = False,
    drift_reasons: list[str] | None = None,
) -> dict[str, object]:
    """Return a structured, auditable, plain-language recommendation record."""
    target_q = cu / (cu + co)
    inv_position = usable_on_hand + on_order_pipeline
    parts = [
        f"Recommend ordering {recommended_order_qty:.2f} normalized units for Store {store_id} / SKU {product_id}.",
        (
            f"Daily demand is projected at median {q50:.2f} (80% range {q10:.2f}–{q90:.2f}). "
            f"Under the '{scenario}' what-if lead-time scenario (mean {lead_time_mean_days:.2f}d, "
            f"target quantile {target_q:.2f} from assumed Cu/Co={cu:.1f}/{co:.1f}), "
            f"the simulated order-up-to target is {target_order_up_to:.2f}."
        ),
        (
            f"Current inventory position is {inv_position:.2f} "
            f"({usable_on_hand:.2f} on hand + {on_order_pipeline:.2f} on order), "
            f"so order = max(0, {target_order_up_to:.2f} - {inv_position:.2f}) = {recommended_order_qty:.2f}."
        ),
    ]
    if shelf_life_days <= 2 and scenario in {"variable", "disrupted"}:
        parts.append(
            f"WARNING (P5 shelf-life risk): With assumed shelf life {shelf_life_days}d under '{scenario}' lead times, "
            "multi-day order-up-to buffers increased expiration waste in Phase 4 backtests — consider capping order size."
        )
    if drift_flagged and drift_reasons:
        parts.append(f"REVIEW FLAG (P4 drift monitor): {', '.join(drift_reasons)}.")

    return {
        "store_id": int(store_id),
        "product_id": int(product_id),
        "scenario": scenario,
        "recommended_order_qty": round(float(recommended_order_qty), 4),
        "target_order_up_to": round(float(target_order_up_to), 4),
        "inventory_position": round(float(inv_position), 4),
        "usable_on_hand": round(float(usable_on_hand), 4),
        "on_order_pipeline": round(float(on_order_pipeline), 4),
        "demand_q10": round(float(q10), 4),
        "demand_q50": round(float(q50), 4),
        "demand_q90": round(float(q90), 4),
        "target_quantile": round(float(target_q), 4),
        "lead_time_mean_days": round(float(lead_time_mean_days), 3),
        "shelf_life_days": int(shelf_life_days),
        "drift_flagged": bool(drift_flagged),
        "drift_reasons": drift_reasons or [],
        "assumptions_label": (
            f"Simulated assumptions (NOT observed in dataset): Cu={cu:.2f}, Co={co:.2f}, "
            f"shelf_life={shelf_life_days}d, scenario='{scenario}' (what-if only). "
            "Quantities are globally normalized units, not currency/physical counts."
        ),
        "reason": " ".join(parts),
    }
