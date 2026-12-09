"""Deterministic region-isolated micro-batch planning and canonical plan hashing."""

from __future__ import annotations

from typing import Any, Sequence

from ..core import hash_canonical_json
from ..lift_capacity_fence.contracts import ResortTelemetry
from .contracts import MicroBatchItem, MicroBatchPlan, MicroBatchUnit

ISOLATION_BASIS = "SNOW_REGION"


def plan_micro_batches(
    request_id: str,
    resorts: Sequence[ResortTelemetry],
    micro_batch_size: int,
) -> MicroBatchPlan:
    """Split resorts into system-decided micro-batches.

    Isolation rule: a micro-batch never crosses a snow region boundary, so a midday
    rule rollback stays scoped to the regions of the affected batches. Within a
    region, long/short (difficulty-tier) resorts are compactly packed up to
    ``micro_batch_size`` to save compute. Item ordinals come from the input order so
    out-of-order or padded micro-batch results can be reassembled deterministically.
    """
    size = max(1, int(micro_batch_size))

    # Preserve the caller-supplied ordinal (stable across padding / out-of-order return),
    # then group by region with a deterministic (region, resort_id) tie order.
    indexed = list(enumerate(resorts))
    by_region: dict[str, list[tuple[int, ResortTelemetry]]] = {}
    for ordinal, resort in indexed:
        by_region.setdefault(str(resort.region).upper(), []).append((ordinal, resort))

    batches: list[MicroBatchUnit] = []
    batch_index = 0
    for region in sorted(by_region):
        members = sorted(by_region[region], key=lambda pair: (pair[0], pair[1].resort_id))
        chunk: list[MicroBatchItem] = []
        for ordinal, resort in members:
            chunk.append(
                MicroBatchItem(
                    item_index=ordinal,
                    resort_id=resort.resort_id,
                    region=region,
                    dominant_tier=resort.dominant_tier,
                )
            )
            if len(chunk) >= size:
                batches.append(MicroBatchUnit(batch_index=batch_index, region=region, items=tuple(chunk)))
                batch_index += 1
                chunk = []
        if chunk:
            batches.append(MicroBatchUnit(batch_index=batch_index, region=region, items=tuple(chunk)))
            batch_index += 1

    total_items = sum(len(b.items) for b in batches)
    plan = MicroBatchPlan(
        request_id=str(request_id),
        micro_batch_size=size,
        total_items=total_items,
        region_count=len(by_region),
        isolation_basis=ISOLATION_BASIS,
        batches=tuple(batches),
    )
    checksum = compute_plan_checksum(plan)
    return MicroBatchPlan(
        request_id=plan.request_id,
        micro_batch_size=plan.micro_batch_size,
        total_items=plan.total_items,
        region_count=plan.region_count,
        isolation_basis=plan.isolation_basis,
        batches=plan.batches,
        plan_checksum=checksum,
    )


def compute_plan_checksum(plan: MicroBatchPlan) -> str:
    """Canonical SHA-256 over request, batch composition, ordinals, and isolation basis."""
    payload: dict[str, Any] = {
        "request_id": plan.request_id,
        "micro_batch_size": plan.micro_batch_size,
        "isolation_basis": plan.isolation_basis,
        "batches": [
            {
                "batch_index": batch.batch_index,
                "region": batch.region,
                "items": [
                    {
                        "item_index": item.item_index,
                        "resort_id": item.resort_id,
                        "dominant_tier": item.dominant_tier,
                    }
                    for item in batch.items
                ],
            }
            for batch in plan.batches
        ],
    }
    return hash_canonical_json(payload)
