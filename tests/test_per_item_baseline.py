"""Per-item baseline and micro-batch equivalence tests (long/short mixed batches)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from ski_resort_rank.lift_capacity_fence import ResortTelemetry
from ski_resort_rank.pass_intent_ranker import PassIntentRankerService
from ski_resort_rank.slope_feature_mixer import SkiQueryContext, SlopeFeatureMixerService

SEED_PATH = Path(__file__).resolve().parents[1] / "sample_data/resort_inventory_seed.json"
CFG_PATH = Path(__file__).resolve().parents[1] / "configs/ski_rank_policy.json"


class TestPerItemAdmissionBaseline(unittest.TestCase):
    def _setup(self):
        cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
        resorts = [ResortTelemetry.from_dict(r) for r in json.loads(SEED_PATH.read_text(encoding="utf-8"))["resorts"]]
        mixer = SlopeFeatureMixerService(cfg["feature_mixer"])
        ranker = PassIntentRankerService(cfg["intent_ranker"])
        return mixer, ranker, resorts

    def test_weak_resort_admission_identical_solo_full_and_padded(self) -> None:
        """A sub-threshold resort is rejected on its own merits, not bailed out by strong batch-mates."""
        mixer, ranker, resorts = self._setup()
        weak = next(r for r in resorts if r.resort_id == "RES-HEBEI-YUNFENG")
        strong = next(r for r in resorts if r.resort_id == "RES-JILIN-BEIDAHU")
        ctx = SkiQueryContext(pass_intent="EPIC", skill_tier="BLACK", season_month=12)

        solo = ranker.rank(mixer.build_batch([weak], ctx).frames, {weak.resort_id: weak}, ctx)
        mixed = ranker.rank(
            mixer.build_batch([strong, weak], ctx).frames,
            {r.resort_id: r for r in (strong, weak)},
            ctx,
        )
        padded_list = [weak] + resorts[:7]
        masks = [True, True, False, True, False, False, False, True]
        padded = ranker.rank(
            mixer.build_batch(padded_list, ctx, masks=masks).frames,
            {r.resort_id: r for r in padded_list},
            ctx,
        )

        solo_c = solo.candidates[0]
        mixed_c = next(c for c in mixed.candidates if c.resort_id == weak.resort_id)
        padded_c = next(c for c in padded.candidates if c.resort_id == weak.resort_id)

        self.assertTrue(solo_c.ood_rejected)
        self.assertTrue(mixed_c.ood_rejected)
        self.assertTrue(padded_c.ood_rejected)
        self.assertEqual({solo_c.admission_baseline, mixed_c.admission_baseline, padded_c.admission_baseline}, {"PER_ITEM_LOGIT"})
        self.assertAlmostEqual(solo_c.raw_logit, mixed_c.raw_logit, places=9)
        self.assertAlmostEqual(solo_c.raw_logit, padded_c.raw_logit, places=9)
        self.assertAlmostEqual(solo_c.calibrated_score, mixed_c.calibrated_score, places=9)
        self.assertAlmostEqual(solo_c.calibrated_score, padded_c.calibrated_score, places=9)

    def test_calibrated_score_and_admission_invariant_across_micro_batch_partitions(self) -> None:
        """Same resort evaluated in different micro-batch partitions keeps identical per-item score."""
        mixer, ranker, resorts = self._setup()
        ctx = SkiQueryContext(pass_intent="SEASON_ALL", skill_tier="BLUE", season_month=2)
        rmap = {r.resort_id: r for r in resorts}

        full_scores = {
            s.resort_id: s for s in ranker.score_items(mixer.build_batch(resorts, ctx).frames, rmap, ctx)
        }
        # Arbitrary partition simulating system micro-batches, deliberately shuffled order.
        partition_a = resorts[0::2]
        partition_b = resorts[1::2]
        part_scores = {}
        for part in (partition_a, partition_b):
            for s in ranker.score_items(mixer.build_batch(part, ctx).frames, rmap, ctx):
                part_scores[s.resort_id] = s

        self.assertEqual(set(part_scores), set(full_scores))
        for rid, full in full_scores.items():
            part = part_scores[rid]
            self.assertEqual(part.item_admitted, full.item_admitted)
            self.assertEqual(part.admission_reason, full.admission_reason)
            self.assertAlmostEqual(part.raw_logit, full.raw_logit, places=9)
            self.assertAlmostEqual(part.calibrated_score, full.calibrated_score, places=9)
            self.assertAlmostEqual(part.ips_weight, full.ips_weight, places=9)

    def test_request_level_softmax_runs_once_over_full_candidate_set(self) -> None:
        """Assembling per-item scores reproduces the full-batch slate probabilities exactly."""
        mixer, ranker, resorts = self._setup()
        ctx = SkiQueryContext(pass_intent="EPIC", skill_tier="BLACK", season_month=1)
        rmap = {r.resort_id: r for r in resorts}

        full = ranker.rank(mixer.build_batch(resorts, ctx).frames, rmap, ctx)
        items = ranker.score_items(mixer.build_batch(resorts, ctx).frames, rmap, ctx)
        assembled = ranker.assemble_outcome(items)

        self.assertEqual(
            [c.resort_id for c in full.candidates],
            [c.resort_id for c in assembled.candidates],
        )
        for c1, c2 in zip(full.candidates, assembled.candidates):
            self.assertAlmostEqual(c1.slate_probability, c2.slate_probability, places=9)
            self.assertEqual(c1.ood_rejected, c2.ood_rejected)
        self.assertAlmostEqual(sum(c.slate_probability for c in assembled.candidates), 1.0, places=9)

    def test_padding_and_reordering_do_not_change_per_item_baseline(self) -> None:
        """Filling empty slots or shuffling order leaves the per-item admission verdict fixed."""
        mixer, ranker, resorts = self._setup()
        target = resorts[4]
        ctx = SkiQueryContext(pass_intent="NIGHT_PASS", skill_tier="GREEN", season_month=12, night_preference=True)

        base = ranker.score_items(mixer.build_batch([target], ctx).frames, {target.resort_id: target}, ctx)[0]
        shuffled = [resorts[6], target, resorts[1], resorts[9]]
        shuffled_score = next(
            s for s in ranker.score_items(
                mixer.build_batch(shuffled, ctx).frames, {r.resort_id: r for r in shuffled}, ctx
            )
            if s.resort_id == target.resort_id
        )
        self.assertEqual(base.item_admitted, shuffled_score.item_admitted)
        self.assertAlmostEqual(base.raw_logit, shuffled_score.raw_logit, places=9)
        self.assertAlmostEqual(base.calibrated_score, shuffled_score.calibrated_score, places=9)


if __name__ == "__main__":
    unittest.main()
