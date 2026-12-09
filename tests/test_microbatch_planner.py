"""Unit tests for microbatch_planner: region isolation, compact packing, ordinals, read-back."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from ski_resort_rank.core import ResortStateDB
from ski_resort_rank.lift_capacity_fence import ResortTelemetry
from ski_resort_rank.microbatch_planner import (
    MicroBatchPlannerService,
    RequestRuleContext,
)
from ski_resort_rank.microbatch_planner.batch_planner import compute_plan_checksum, plan_micro_batches

SEED_PATH = Path(__file__).resolve().parents[1] / "sample_data/resort_inventory_seed.json"
CFG_PATH = Path(__file__).resolve().parents[1] / "configs/ski_rank_policy.json"


def _rule_ctx(request_id: str = "REQ-MB-1") -> RequestRuleContext:
    return RequestRuleContext(
        request_id=request_id,
        quota_version=3,
        quota_checksum="q-checksum-abc",
        lift_version=5,
        lift_checksum="l-checksum-def",
        pinned_at_utc="2026-12-09T04:00:00Z",
    )


class TestMicroBatchPlanner(unittest.TestCase):
    def _resorts(self) -> list[ResortTelemetry]:
        doc = json.loads(SEED_PATH.read_text(encoding="utf-8"))
        return [ResortTelemetry.from_dict(r) for r in doc["resorts"]]

    def test_every_micro_batch_is_strictly_region_isolated(self) -> None:
        resorts = self._resorts()
        plan = plan_micro_batches("REQ-ISO", resorts, micro_batch_size=4)
        self.assertGreater(len(plan.batches), 1)
        for batch in plan.batches:
            regions = {item.region for item in batch.items}
            self.assertEqual(regions, {batch.region})
            self.assertEqual(batch.region, batch.region.upper())
        self.assertEqual(plan.isolation_basis, "SNOW_REGION")

    def test_compact_packing_caps_batch_size_and_never_crosses_region(self) -> None:
        resorts = self._resorts()
        plan = plan_micro_batches("REQ-PACK", resorts, micro_batch_size=2)
        for batch in plan.batches:
            self.assertLessEqual(len(batch.items), 2)
            self.assertEqual(len({i.region for i in batch.items}), 1)
        # CHONGLI has three seed resorts -> split into two compact batches (2 + 1)
        chongli_sizes = [len(b.items) for b in plan.batches if b.region == "CHONGLI"]
        self.assertEqual(chongli_sizes, [2, 1])

    def test_item_ordinals_preserve_input_order_for_out_of_order_reassembly(self) -> None:
        resorts = self._resorts()
        plan = plan_micro_batches("REQ-ORD", resorts, micro_batch_size=3)
        all_items = [item for batch in plan.batches for item in batch.items]
        # Batches are region-sorted, but every item keeps its request-global input ordinal.
        self.assertEqual(sorted(i.item_index for i in all_items), list(range(len(resorts))))
        self.assertEqual(plan.total_items, len(resorts))
        # batch indices are contiguous and zero-based
        self.assertEqual([b.batch_index for b in plan.batches], list(range(len(plan.batches))))
        # Ordinals allow deterministic reassembly back into the canonical input order.
        by_ordinal = {item.item_index: item.resort_id for item in all_items}
        self.assertEqual([by_ordinal[idx] for idx in range(len(resorts))], [r.resort_id for r in resorts])

    def test_plan_is_deterministic_and_checksum_covers_composition(self) -> None:
        resorts = self._resorts()
        p1 = plan_micro_batches("REQ-DET", resorts, micro_batch_size=4)
        p2 = plan_micro_batches("REQ-DET", resorts, micro_batch_size=4)
        self.assertEqual(p1.to_dict(), p2.to_dict())
        self.assertEqual(len(p1.plan_checksum), 64)
        self.assertEqual(compute_plan_checksum(p1), p1.plan_checksum)

        # Changing composition changes the checksum; changing the request id too.
        p3 = plan_micro_batches("REQ-DET", resorts, micro_batch_size=2)
        self.assertNotEqual(p3.plan_checksum, p1.plan_checksum)
        p4 = plan_micro_batches("REQ-OTHER", resorts, micro_batch_size=4)
        self.assertNotEqual(p4.plan_checksum, p1.plan_checksum)

    def test_empty_resorts_produces_empty_plan_with_checksum(self) -> None:
        plan = plan_micro_batches("REQ-EMPTY", [], micro_batch_size=4)
        self.assertEqual(plan.batches, ())
        self.assertEqual(plan.total_items, 0)
        self.assertEqual(len(plan.plan_checksum), 64)

    def test_manifest_persisted_and_read_back_with_pinned_versions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
            db = ResortStateDB(Path(tmp) / "ski.db")
            planner = MicroBatchPlannerService(db, cfg["microbatch_planner"])
            ctx = _rule_ctx("REQ-WAL-1")
            plan = planner.plan("REQ-WAL-1", self._resorts(), ctx, micro_batch_size=3)
            rec = planner.persist_manifest(plan, ctx)

            self.assertGreater(rec.manifest_id, 0)
            self.assertEqual(rec.plan_checksum, plan.plan_checksum)
            self.assertEqual(rec.quota_version, 3)
            self.assertEqual(rec.lift_version, 5)
            self.assertEqual(rec.quota_checksum, "q-checksum-abc")
            self.assertEqual(rec.lift_checksum, "l-checksum-def")
            self.assertEqual(rec.isolation_basis, "SNOW_REGION")

            fetched = planner.fetch_manifests(request_id="REQ-WAL-1")
            self.assertEqual(len(fetched), 1)
            back = fetched[0]
            self.assertEqual(back.plan_checksum, rec.plan_checksum)
            read_back = back.to_dict()["plan"]
            self.assertEqual(read_back["plan_checksum"], plan.plan_checksum)
            self.assertEqual(
                [i["resort_id"] for b in read_back["batches"] for i in b["items"]],
                [i.resort_id for b in plan.batches for i in b.items],
            )
            self.assertTrue(all(b["isolation_basis"] == "SNOW_REGION" for b in read_back["batches"]))

    def test_service_defaults_to_configured_batch_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
            db = ResortStateDB(Path(tmp) / "ski.db")
            planner = MicroBatchPlannerService(db, cfg["microbatch_planner"])
            plan = planner.plan("REQ-CFG", self._resorts(), _rule_ctx("REQ-CFG"))
            self.assertEqual(plan.micro_batch_size, 4)


if __name__ == "__main__":
    unittest.main()
