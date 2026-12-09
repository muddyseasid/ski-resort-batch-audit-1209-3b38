"""HTTP integration tests for micro-batch manifests endpoint and request-level batching."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.request import Request, urlopen

from ski_resort_rank.server import build_http_server

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = PROJECT_ROOT / "configs/ski_rank_policy.json"
SEED_PATH = PROJECT_ROOT / "sample_data/resort_inventory_seed.json"


class TestMicroBatchHttpApi(unittest.TestCase):
    def _request_json(self, url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = Request(url, data=body, headers=headers, method=method)
        with urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_execute_returns_plan_and_manifest_route_reads_it_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            srv = build_http_server("127.0.0.1", 0, Path(tmp) / "ski.db", POLICY_PATH, SEED_PATH)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                st, ex = self._request_json(
                    f"{base}/api/v1/rank/execute",
                    "POST",
                    {
                        "request_id": "HTTP-MB-1",
                        "pass_intent": "EPIC",
                        "skill_tier": "BLACK",
                        "season_month": 12,
                        "top_k": 5,
                        "micro_batch_size": 2,
                    },
                )
                self.assertEqual(st, 200)
                plan = ex["micro_batch_plan"]
                self.assertEqual(plan["micro_batch_size"], 2)
                self.assertTrue(plan["plan_checksum"])
                for batch in plan["batches"]:
                    self.assertLessEqual(batch["item_count"], 2)
                    self.assertEqual(len({i["region"] for i in batch["items"]}), 1)
                self.assertEqual(ex["rule_context"]["quota_version"], ex["audit"]["quota_version"])

                st, routes = self._request_json(f"{base}/routes")
                paths = {r["path"] for r in routes["routes"]}
                self.assertIn("/api/v1/microbatches/manifests", paths)

                st, mf = self._request_json(f"{base}/api/v1/microbatches/manifests?request_id=HTTP-MB-1")
                self.assertEqual(st, 200)
                self.assertEqual(mf["count"], 1)
                record = mf["manifests"][0]
                self.assertEqual(record["plan_checksum"], plan["plan_checksum"])
                self.assertEqual(record["isolation_basis"], "SNOW_REGION")
                self.assertEqual(record["quota_version"], ex["rule_context"]["quota_version"])
                self.assertEqual(record["lift_checksum"], ex["rule_context"]["lift_checksum"])
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
