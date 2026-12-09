"""Batch-invariant fine-ranking logits, temperature calibration, IPS debiasing, and OOD gate."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from ..lift_capacity_fence.contracts import ResortTelemetry
from ..slope_feature_mixer.contracts import ResortFeatureFrame, SkiQueryContext
from .contracts import FineRankCandidate, PerItemIntentScore

PER_ITEM_BASELINE = "PER_ITEM_LOGIT"
PER_ITEM_REJECT_REASON = "LOW_RAW_LOGIT_PER_ITEM_BASELINE"


def logsumexp_stable(logits: Sequence[float]) -> float:
    """Numerically stable logsumexp preventing overflow/underflow on extreme logits."""
    if not logits:
        return float("-inf")
    top = max(float(v) for v in logits)
    if not math.isfinite(top):
        return top
    acc = sum(math.exp(max(-700.0, float(v) - top)) for v in logits)
    return top + math.log(max(1e-300, acc))


def softmax_stable(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Max-shifted softmax over finite or extreme logits."""
    if not logits:
        return []
    t = max(1e-6, float(temperature))
    scaled = [float(v) / t for v in logits]
    lse = logsumexp_stable(scaled)
    return [math.exp(max(-700.0, s - lse)) for s in scaled]


def sigmoid_calibrated(logit: float, temperature: float = 1.25) -> float:
    """Batch-invariant temperature-scaled sigmoid confidence in (0, 1)."""
    t = max(1e-6, float(temperature))
    z = float(logit) / t
    if z >= 0.0:
        ez = math.exp(max(-700.0, -z))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(-700.0, z))
    return ez / (1.0 + ez)


def compute_ips_propensity_weight(
    historical_slot: int,
    decay: float = 0.75,
    min_propensity: float = 0.10,
) -> float:
    """Inverse propensity weight clipped against extreme low examination probabilities."""
    pos = max(1, int(historical_slot))
    prop = max(min_propensity, min(1.0, decay ** (pos - 1)))
    return 1.0 / prop


def score_single_resort_logit(
    frame: ResortFeatureFrame,
    resort: ResortTelemetry,
    ctx: SkiQueryContext,
    propensity_decay: float = 0.75,
    min_propensity: float = 0.10,
    temperature: float = 1.25,
) -> tuple[float, float, float, float]:
    """Compute strictly per-item batch-invariant logit and IPS-adjusted utility."""
    raw_ctr = (resort.historical_clicks / resort.historical_impressions) if resort.historical_impressions > 0 else 0.0
    ips_w = compute_ips_propensity_weight(resort.historical_slot, decay=propensity_decay, min_propensity=min_propensity)
    ips_adj_ctr = min(1.2, raw_ctr * (ips_w ** 0.45))

    night_term = 0.75 * frame.night_ready_flag if ctx.night_preference else 0.15 * frame.night_ready_flag
    raw_logit = (
        1.55 * frame.pass_match_flag
        + 1.35 * frame.tier_match_flag
        + 0.90 * frame.fresh_snow_norm
        + 0.65 * frame.vertical_drop_norm
        + 0.45 * frame.snow_depth_norm
        + 0.40 * frame.groomed_ratio
        + 0.55 * frame.lift_open_ratio
        + 0.85 * ips_adj_ctr
        + night_term
        - 1.65
    )
    cal_prob = sigmoid_calibrated(raw_logit, temperature=temperature)
    return raw_logit, cal_prob, ips_w, ips_adj_ctr


def score_intent_item(
    frame: ResortFeatureFrame,
    resort: ResortTelemetry,
    ctx: SkiQueryContext,
    min_raw_logit: float = 0.45,
    propensity_decay: float = 0.75,
    min_propensity: float = 0.10,
    temperature: float = 1.25,
) -> PerItemIntentScore:
    """Score one resort against a fixed per-item admission baseline.

    The admission decision depends solely on the resort's own raw logit versus
    ``min_raw_logit``; it never changes when the resort is padded, reordered, or
    mixed into a micro-batch with different long/short-slope candidates.
    """
    raw_logit, cal_score, ips_w, ips_ctr = score_single_resort_logit(
        frame=frame,
        resort=resort,
        ctx=ctx,
        propensity_decay=propensity_decay,
        min_propensity=min_propensity,
        temperature=temperature,
    )
    admitted = raw_logit >= min_raw_logit
    return PerItemIntentScore(
        resort_id=resort.resort_id,
        raw_logit=raw_logit,
        calibrated_score=cal_score,
        ips_weight=ips_w,
        ips_adjusted_ctr=ips_ctr,
        item_admitted=admitted,
        admission_reason="" if admitted else PER_ITEM_REJECT_REASON,
        admission_baseline=PER_ITEM_BASELINE,
    )


def assemble_fine_rank_outcome(
    item_scores: Sequence[PerItemIntentScore],
    temperature: float = 1.25,
    max_free_energy: float = -0.35,
) -> tuple[str, str, float, float, bool, list[FineRankCandidate]]:
    """Assemble a request-level slate from already-computed per-item scores.

    Softmax normalization runs exactly once over the full request candidate set, so
    the same resort keeps an identical calibrated score and admission verdict no
    matter which micro-batch evaluated it. Free energy remains a request-level
    diagnostic signal only; per-item admission is already fixed upstream.
    """
    if not item_scores:
        return "NO_VALID_CANDIDATES", "REJECT_OOD", float("-inf"), 0.0, False, []

    scored_rows = sorted(item_scores, key=lambda item: (-item.raw_logit, item.resort_id))
    logits_only = [row.raw_logit for row in scored_rows]
    max_logit = max(logits_only)
    t = max(1e-6, float(temperature))
    free_energy = -t * logsumexp_stable([val / t for val in logits_only])
    slate_probs = softmax_stable(logits_only, temperature=t)
    free_energy_gate = free_energy > max_free_energy

    any_admitted = any(row.item_admitted for row in scored_rows)
    # Request-level verdict is REJECT only when every item fails its own per-item
    # baseline; individual weak items carry their own ood_rejected flags regardless.
    decision_label = "ACCEPT" if any_admitted else "REJECT_OOD_LOW_EVIDENCE"
    status_code = "OK" if any_admitted else "OOD_LOW_EVIDENCE"

    candidates = [
        FineRankCandidate(
            resort_id=row.resort_id,
            raw_logit=row.raw_logit,
            calibrated_score=row.calibrated_score,
            ips_weight=row.ips_weight,
            ips_adjusted_ctr=row.ips_adjusted_ctr,
            slate_probability=slate_probs[idx],
            ood_rejected=not row.item_admitted,
            ood_reason=row.admission_reason,
            rank=idx + 1,
            admission_baseline=row.admission_baseline,
        )
        for idx, row in enumerate(scored_rows)
    ]
    return status_code, decision_label, max_logit, free_energy, free_energy_gate, candidates


def evaluate_fine_rank_slate(
    frames: Sequence[ResortFeatureFrame],
    resorts_by_id: Mapping[str, ResortTelemetry],
    ctx: SkiQueryContext,
    temperature: float = 1.25,
    min_raw_logit: float = 0.45,
    max_free_energy: float = -0.35,
    propensity_decay: float = 0.75,
    min_propensity: float = 0.10,
) -> tuple[str, str, float, float, list[FineRankCandidate]]:
    """Score valid resort frames with per-item logit OOD gating and one request-level softmax."""
    active_items: list[tuple[ResortFeatureFrame, ResortTelemetry]] = []
    for f in frames:
        if not f.valid_mask or f.ood_rejected:
            continue
        r = resorts_by_id.get(f.resort_id)
        if r is not None:
            active_items.append((f, r))

    if not active_items:
        return "NO_VALID_CANDIDATES", "REJECT_OOD", float("-inf"), 0.0, []

    item_scores = [
        score_intent_item(
            frame=frame,
            resort=resort,
            ctx=ctx,
            min_raw_logit=min_raw_logit,
            propensity_decay=propensity_decay,
            min_propensity=min_propensity,
            temperature=temperature,
        )
        for frame, resort in active_items
    ]
    status_code, decision_label, max_logit, free_energy, _gate, candidates = assemble_fine_rank_outcome(
        item_scores=item_scores,
        temperature=temperature,
        max_free_energy=max_free_energy,
    )
    return status_code, decision_label, max_logit, free_energy, candidates
