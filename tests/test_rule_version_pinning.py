"""Integration tests: rule-version pinning at request start, rollback isolation, audit read-back."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest

from ski_resort_rank.cli import SkiRankPipelineRunner
from ski_resort_rank.core import QuotaVersionConflict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = PROJECT_ROOT / "configs/ski_rank_policy.json"
SEED_PATH = PROJECT_ROOT / "sample_data/resort_inventory_seed.json"


class TestRuleVersionPinningAndAuditReadBack(unittest.TestCase):
    def _runner(self, tmp: str) -> SkiRankPipelineRunner:
        return SkiRankPipelineRunner(Path(tmp) / "ski.db", POLICY_PATH, SEED_PATH)

    def test_request_pins_rule_versions_and_checksums_at_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = self._runner(tmp)
            out = runner.execute_ranking(
                request_id="PIN-1",
                pass_intent="LOCAL_DAY",
                skill_tier="BLUE",
                season_month=12,
                top_k=6,
            )
            ctx = out["rule_context"]
            audit = out["audit"]
            plan = out["micro_batch_plan"]

            self.assertEqual(ctx["quota_version"], 1)
            self.assertEqual(ctx["lift_version"], 1)
            self.assertEqual(len(ctx["quota_checksum"]), 64)
            self.assertEqual(len(ctx["lift_checksum"]), 64)
            self.assertTrue(ctx["pinned_at_utc"])

            # Audit and manifest only recognize the pinned versions + checksums.
            self.assertEqual(audit["quota_version"], ctx["quota_version"])
            self.assertEqual(audit["lift_version"], ctx["lift_version"])
            self.assertEqual(audit["quota_checksum"], ctx["quota_checksum"])
            self.assertEqual(audit["lift_checksum"], ctx["lift_checksum"])
            self.assertEqual(audit["plan_checksum"], plan["plan_checksum"])
            self.assertEqual(audit["pinned_at_utc"], ctx["pinned_at_utc"])

            manifest = runner.micro_planner.fetch_manifests(request_id="PIN-1")[0]
            self.assertEqual(manifest.quota_checksum, ctx["quota_checksum"])
            self.assertEqual(manifest.lift_checksum, ctx["lift_checksum"])
            self.assertEqual(manifest.plan_checksum, plan["plan_checksum"])

    def test_midday_publish_does_not_change_in_flight_request_versions(self) -> None:
        """A rule publish/rollback after request start never rewrites the pinned snapshot."""
        with tempfile.TemporaryDirectory() as tmp:
            runner = self._runner(tmp)
            snap_before = runner.lift_fence.current_snapshot()
            ctx_before = runner.slot_ledger.active_policy()

            captured: dict = {}

            def run_request() -> None:
                out = runner.execute_ranking(
                    request_id="PIN-RACE",
                    pass_intent="EPIC",
                    skill_tier="BLACK",
                    season_month=1,
                    top_k=5,
                )
                captured["ctx"] = out["rule_context"]
                captured["slate_versions"] = (
                    out["final_slate"]["quota_version"],
                    out["snowpack"]["lift_version"],
                )

            t = threading.Thread(target=run_request)
            t.start()
            # Concurrently roll the lift fence and quota policy forward.
            try:
                runner.lift_fence.publish_update(
                    expected_version=snap_before.version,
                    author="midday_patrol",
                    lift_rules=[],
                )
                runner.slot_ledger.publish_policy(
                    expected_version=ctx_before.version,
                    author="midday_ops",
                    tier_shares={"GREEN": 0.5, "BLUE": 0.5, "BLACK": 0.0, "PARK": 0.0},
                )
            except QuotaVersionConflict:
                pass
            t.join(timeout=10)

            self.assertTrue(captured)
            ctx = captured["ctx"]
            # The request may start before or after the publish, but its audit, slate,
            # and manifest must all agree on the single version it pinned.
            self.assertEqual(ctx["quota_version"], captured["slate_versions"][0])
            self.assertEqual(ctx["lift_version"], captured["slate_versions"][1])
            audit = runner.audit_svc.fetch_history(request_id="PIN-RACE")[0]
            self.assertEqual(audit.quota_version, ctx["quota_version"])
            self.assertEqual(audit.lift_version, ctx["lift_version"])
            self.assertEqual(audit.quota_checksum, ctx["quota_checksum"])
            manifest = runner.micro_planner.fetch_manifests(request_id="PIN-RACE")[0]
            self.assertEqual(manifest.quota_version, ctx["quota_version"])
            self.assertEqual(manifest.lift_version, ctx["lift_version"])

    def test_recomputed_recommendation_after_rollback_uses_request_pinned_version(self) -> None:
        """Two requests straddling a publish/rollback keep their own pinned versions independently."""
        with tempfile.TemporaryDirectory() as tmp:
            runner = self._runner(tmp)
            first = runner.execute_ranking(
                request_id="PIN-V1",
                pass_intent="LOCAL_DAY",
                skill_tier="GREEN",
                season_month=12,
                top_k=4,
                micro_batch_size=2,
            )
            self.assertEqual(first["rule_context"]["lift_version"], 1)

            runner.lift_fence.publish_update(expected_version=1, author="patrol", lift_rules=[])
            second = runner.execute_ranking(
                request_id="PIN-V2",
                pass_intent="LOCAL_DAY",
                skill_tier="GREEN",
                season_month=12,
                top_k=4,
                micro_batch_size=2,
            )
            self.assertEqual(second["rule_context"]["lift_version"], 2)

            # Historical read-back still shows v1 for the earlier request.
            first_audit = next(a for a in runner.audit_svc.fetch_history(limit=50) if a.request_id == "PIN-V1")
            second_audit = next(a for a in runner.audit_svc.fetch_history(limit=50) if a.request_id == "PIN-V2")
            self.assertEqual(first_audit.lift_version, 1)
            self.assertEqual(second_audit.lift_version, 2)
            self.assertNotEqual(first_audit.lift_checksum, second_audit.lift_checksum)

            first_manifest = runner.micro_planner.fetch_manifests(request_id="PIN-V1")[0]
            self.assertEqual(first_manifest.lift_version, 1)

    def test_batch_composition_versions_and_isolation_basis_are_read_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = self._runner(tmp)
            out = runner.execute_ranking(
                request_id="READBACK-1",
                pass_intent="NIGHT_PASS",
                skill_tier="GREEN",
                season_month=1,
                night_preference=True,
                top_k=5,
                micro_batch_size=3,
            )
            manifests = runner.micro_planner.fetch_manifests(request_id="READBACK-1")
            self.assertEqual(len(manifests), 1)
            m = manifests[0]
            plan_doc = m.to_dict()["plan"]
            self.assertEqual(plan_doc["isolation_basis"], "SNOW_REGION")
            self.assertEqual(plan_doc["micro_batch_size"], 3)
            for batch in plan_doc["batches"]:
                self.assertEqual(batch["isolation_basis"], "SNOW_REGION")
                self.assertEqual(len({i["region"] for i in batch["items"]}), 1)
                self.assertLessEqual(len(batch["items"]), 3)
            # Composition checksum matches what the recommendation was built from.
            self.assertEqual(m.plan_checksum, out["micro_batch_plan"]["plan_checksum"])


if __name__ == "__main__":
    unittest.main()
