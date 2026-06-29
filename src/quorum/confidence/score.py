"""Confidence scoring: pure code, no model call, deterministic.

For each claim, the detector's cross-source verdicts (claims FROM OTHER SOURCES
only) drive two counts:

- ``agreement_count`` = number of DISTINCT other sources with a claim that
  ``agrees`` with it.
- ``contradiction_count`` = number of DISTINCT other sources with a claim that
  ``contradicts`` it.

Distinct sources, not raw pair counts, so confidence reflects corroboration by
independent sources: two agreeing claims from one source must not inflate it.

The score is a transparent linear form, normalized so the agreement term sits in
[0, 1] by dividing by the number of other distinct sources available to
corroborate the claim:

    confidence = agreement_count / n_other_sources - PENALTY_WEIGHT * contradiction_count

``PENALTY_WEIGHT`` and the normalization denominator are named below. This is a
proposed default to be tuned against the gold confidence-rank at Phase 4, not a
locked threshold; the model does no arithmetic here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

# Proposed default; tuned against the gold confidence-rank at Phase 4.
PENALTY_WEIGHT = 0.5


@dataclass(frozen=True)
class ClaimScore:
    """Per-claim confidence inputs and the resulting score."""

    claim_id: str
    source_id: str
    agreement_count: int
    contradiction_count: int
    n_other_sources: int
    confidence: float


def _distinct_other_sources(claims: Iterable[Any]) -> dict[str, int]:
    """source_id -> count of other distinct sources present in the claim set."""
    sources = {c.source_id for c in claims}
    return {s: len(sources - {s}) for s in sources}


def score_claims(claims: list[Any], verdicts: list[Any]) -> list[ClaimScore]:
    """Score every claim from cross-source verdicts, ranked by confidence.

    ``claims`` carry ``claim_id`` and ``source_id``; ``verdicts`` carry both
    claim ids, both source ids, and the verdict. Only cross-source verdicts
    count. The return is ordered by descending confidence, with claim_id as a
    deterministic tie-break.
    """
    by_id = {c.claim_id: c for c in claims}
    n_other = _distinct_other_sources(claims)

    # claim_id -> {"agrees": set(sources), "contradicts": set(sources)}
    agree: dict[str, set[str]] = {c.claim_id: set() for c in claims}
    contra: dict[str, set[str]] = {c.claim_id: set() for c in claims}

    for v in verdicts:
        if v.source_a_id == v.source_b_id:
            continue  # same-source pair never counts toward corroboration
        if v.claim_a_id not in by_id or v.claim_b_id not in by_id:
            continue
        if v.verdict == "agrees":
            agree[v.claim_a_id].add(v.source_b_id)
            agree[v.claim_b_id].add(v.source_a_id)
        elif v.verdict == "contradicts":
            contra[v.claim_a_id].add(v.source_b_id)
            contra[v.claim_b_id].add(v.source_a_id)

    scores: list[ClaimScore] = []
    for c in claims:
        agreement = len(agree[c.claim_id])
        contradiction = len(contra[c.claim_id])
        denom = n_other[c.source_id]
        norm = agreement / denom if denom else 0.0
        confidence = norm - PENALTY_WEIGHT * contradiction
        scores.append(
            ClaimScore(
                claim_id=c.claim_id,
                source_id=c.source_id,
                agreement_count=agreement,
                contradiction_count=contradiction,
                n_other_sources=denom,
                confidence=confidence,
            )
        )

    scores.sort(key=lambda s: (-s.confidence, s.claim_id))
    return scores


def ranked_claim_ids(scores: list[ClaimScore]) -> list[str]:
    """Claim ids in descending-confidence order (already sorted by score_claims)."""
    return [s.claim_id for s in scores]
