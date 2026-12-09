"""SQLite WAL repository persisting system-decided micro-batch execution sheets."""

from __future__ import annotations

import json
from typing import Any, Sequence

from ..core import ResortStateDB, utc_now_iso
from .contracts import MicroBatchManifestRecord, MicroBatchPlan, RequestRuleContext


class MicroBatchManifestStore:
    """Persists micro-batch composition, pinned rule versions, and isolation basis for read-back."""

    def __init__(self, db: ResortStateDB) -> None:
        self.db = db

    def write_manifest(self, plan: MicroBatchPlan, rule_ctx: RequestRuleContext) -> MicroBatchManifestRecord:
        plan_json = json.dumps(plan.to_dict(), ensure_ascii=False, sort_keys=True)
        now = utc_now_iso()
        with self.db.run_locked_transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO micro_batch_manifests(
                    request_id, plan_checksum, quota_version, quota_checksum,
                    lift_version, lift_checksum, micro_batch_size, total_items,
                    region_count, isolation_basis, plan_json, created_at_utc
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    rule_ctx.request_id,
                    plan.plan_checksum,
                    rule_ctx.quota_version,
                    rule_ctx.quota_checksum,
                    rule_ctx.lift_version,
                    rule_ctx.lift_checksum,
                    plan.micro_batch_size,
                    plan.total_items,
                    plan.region_count,
                    plan.isolation_basis,
                    plan_json,
                    now,
                ),
            )
            manifest_id = int(cur.lastrowid)
        return MicroBatchManifestRecord(
            manifest_id=manifest_id,
            request_id=rule_ctx.request_id,
            plan_checksum=plan.plan_checksum,
            quota_version=rule_ctx.quota_version,
            quota_checksum=rule_ctx.quota_checksum,
            lift_version=rule_ctx.lift_version,
            lift_checksum=rule_ctx.lift_checksum,
            micro_batch_size=plan.micro_batch_size,
            total_items=plan.total_items,
            region_count=plan.region_count,
            isolation_basis=plan.isolation_basis,
            plan_json=plan_json,
            created_at_utc=now,
        )

    def read_manifests(
        self,
        request_id: str | None = None,
        limit: int = 50,
    ) -> list[MicroBatchManifestRecord]:
        sql_where = "WHERE request_id = ?" if request_id else ""
        params: list[Any] = [request_id] if request_id else []
        params.append(max(1, int(limit)))
        with self.db.read_session() as conn:
            rows = conn.execute(
                f"""
                SELECT manifest_id, request_id, plan_checksum, quota_version, quota_checksum,
                       lift_version, lift_checksum, micro_batch_size, total_items, region_count,
                       isolation_basis, plan_json, created_at_utc
                FROM micro_batch_manifests
                {sql_where}
                ORDER BY manifest_id DESC
                LIMIT ?;
                """,
                tuple(params),
            ).fetchall()
        return [
            MicroBatchManifestRecord(
                manifest_id=int(row["manifest_id"]),
                request_id=str(row["request_id"]),
                plan_checksum=str(row["plan_checksum"]),
                quota_version=int(row["quota_version"]),
                quota_checksum=str(row["quota_checksum"]),
                lift_version=int(row["lift_version"]),
                lift_checksum=str(row["lift_checksum"]),
                micro_batch_size=int(row["micro_batch_size"]),
                total_items=int(row["total_items"]),
                region_count=int(row["region_count"]),
                isolation_basis=str(row["isolation_basis"]),
                plan_json=str(row["plan_json"]),
                created_at_utc=str(row["created_at_utc"]),
            )
            for row in rows
        ]

    @staticmethod
    def manifest_request_ids(records: Sequence[MicroBatchManifestRecord]) -> tuple[str, ...]:
        return tuple(r.request_id for r in records)
