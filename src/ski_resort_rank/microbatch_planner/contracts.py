"""Data contracts for system-decided, region-isolated micro-batch execution plans."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any


@dataclass(frozen=True)
class MicroBatchItem:
    """One resort slot inside a micro-batch with a request-global stable ordinal."""

    item_index: int
    resort_id: str
    region: str
    dominant_tier: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_index": self.item_index,
            "resort_id": self.resort_id,
            "region": self.region,
            "dominant_tier": self.dominant_tier,
        }


@dataclass(frozen=True)
class MicroBatchUnit:
    """A single system-decided micro-batch; every unit is strictly confined to one snow region."""

    batch_index: int
    region: str
    items: tuple[MicroBatchItem, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_index": self.batch_index,
            "region": self.region,
            "item_count": len(self.items),
            "isolation_basis": "SNOW_REGION",
            "items": [item.to_dict() for item in self.items],
        }


@dataclass(frozen=True)
class MicroBatchPlan:
    """Deterministic micro-batch execution plan with a canonical checksum for read-back."""

    request_id: str
    micro_batch_size: int
    total_items: int
    region_count: int
    isolation_basis: str
    batches: tuple[MicroBatchUnit, ...] = field(default_factory=tuple)
    plan_checksum: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "micro_batch_size": self.micro_batch_size,
            "total_items": self.total_items,
            "region_count": self.region_count,
            "isolation_basis": self.isolation_basis,
            "plan_checksum": self.plan_checksum,
            "batches": [batch.to_dict() for batch in self.batches],
        }


@dataclass(frozen=True)
class RequestRuleContext:
    """Rule versions pinned at request start; recommendation and audit only recognize these."""

    request_id: str
    quota_version: int
    quota_checksum: str
    lift_version: int
    lift_checksum: str
    pinned_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "quota_version": self.quota_version,
            "quota_checksum": self.quota_checksum,
            "lift_version": self.lift_version,
            "lift_checksum": self.lift_checksum,
            "pinned_at_utc": self.pinned_at_utc,
        }


@dataclass(frozen=True)
class MicroBatchManifestRecord:
    """Persisted execution sheet recording batch composition, pinned versions, and isolation basis."""

    manifest_id: int
    request_id: str
    plan_checksum: str
    quota_version: int
    quota_checksum: str
    lift_version: int
    lift_checksum: str
    micro_batch_size: int
    total_items: int
    region_count: int
    isolation_basis: str
    plan_json: str
    created_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_id": self.manifest_id,
            "request_id": self.request_id,
            "plan_checksum": self.plan_checksum,
            "quota_version": self.quota_version,
            "quota_checksum": self.quota_checksum,
            "lift_version": self.lift_version,
            "lift_checksum": self.lift_checksum,
            "micro_batch_size": self.micro_batch_size,
            "total_items": self.total_items,
            "region_count": self.region_count,
            "isolation_basis": self.isolation_basis,
            "plan": json.loads(self.plan_json),
            "created_at_utc": self.created_at_utc,
        }
