"""Public service facade for microbatch_planner."""

from __future__ import annotations

from typing import Any, Sequence

from ..core import ResortStateDB
from ..lift_capacity_fence.contracts import ResortTelemetry
from .batch_planner import compute_plan_checksum, plan_micro_batches
from .contracts import MicroBatchManifestRecord, MicroBatchPlan, RequestRuleContext
from .manifest_store import MicroBatchManifestStore


class MicroBatchPlannerService:
    """Builds region-isolated micro-batch plans and persists their execution sheets."""

    def __init__(self, db: ResortStateDB, policy_cfg: dict[str, Any] | None = None) -> None:
        cfg = policy_cfg or {}
        self.default_micro_batch_size = int(cfg.get("default_micro_batch_size", 4))
        self._store = MicroBatchManifestStore(db)

    def plan(
        self,
        request_id: str,
        resorts: Sequence[ResortTelemetry],
        rule_ctx: RequestRuleContext,
        micro_batch_size: int | None = None,
    ) -> MicroBatchPlan:
        size = int(micro_batch_size or self.default_micro_batch_size)
        return plan_micro_batches(request_id=request_id, resorts=resorts, micro_batch_size=size)

    def persist_manifest(self, plan: MicroBatchPlan, rule_ctx: RequestRuleContext) -> MicroBatchManifestRecord:
        return self._store.write_manifest(plan, rule_ctx)

    def fetch_manifests(self, request_id: str | None = None, limit: int = 50) -> list[MicroBatchManifestRecord]:
        return self._store.read_manifests(request_id=request_id, limit=limit)

    @staticmethod
    def checksum(plan: MicroBatchPlan) -> str:
        return compute_plan_checksum(plan)
