"""Confidence scorer: determinism, distinct-source counting, penalty behavior.

No API, no DB. The confidence stage is pure code; these assert the product
thesis (corroboration counts distinct independent sources) and the penalty.
"""

from quorum.confidence.score import PENALTY_WEIGHT, ranked_claim_ids, score_claims
from quorum.contradiction.detect import PairVerdict

from .reasoning_helpers import claim


def _verdict(a, b, sa, sb, label):
    return PairVerdict(a, b, sa, sb, label)


def test_distinct_sources_not_raw_pair_counts():
    # c1 (sourceA) gets two 'agrees' from the SAME other source S; that is one
    # corroborating source, not two.
    claims = [
        claim("q:c1", "sA"),
        claim("q:c2", "sB"),
        claim("q:c3", "sB"),
        claim("q:c4", "sC"),
    ]
    verdicts = [
        _verdict("q:c1", "q:c2", "sA", "sB", "agrees"),
        _verdict("q:c1", "q:c3", "sA", "sB", "agrees"),  # same source sB again
    ]
    scores = {s.claim_id: s for s in score_claims(claims, verdicts)}
    assert scores["q:c1"].agreement_count == 1  # distinct sources, not 2 pairs


def test_same_source_pairs_never_corroborate():
    claims = [claim("q:c1", "sA"), claim("q:c2", "sA")]
    verdicts = [_verdict("q:c1", "q:c2", "sA", "sA", "agrees")]
    scores = {s.claim_id: s for s in score_claims(claims, verdicts)}
    assert scores["q:c1"].agreement_count == 0
    assert scores["q:c1"].contradiction_count == 0


def test_contradiction_penalty_lowers_confidence():
    claims = [claim("q:c1", "sA"), claim("q:c2", "sB"), claim("q:c3", "sC")]
    agree_only = [_verdict("q:c1", "q:c2", "sA", "sB", "agrees")]
    with_contra = agree_only + [_verdict("q:c1", "q:c3", "sA", "sC", "contradicts")]
    base = {s.claim_id: s for s in score_claims(claims, agree_only)}["q:c1"]
    penalized = {s.claim_id: s for s in score_claims(claims, with_contra)}["q:c1"]
    assert penalized.contradiction_count == 1
    assert penalized.confidence == base.confidence - PENALTY_WEIGHT


def test_normalization_in_unit_range_for_agreement():
    # c1 agrees with both other sources -> agreement_count == n_other_sources -> norm 1.0
    claims = [claim("q:c1", "sA"), claim("q:c2", "sB"), claim("q:c3", "sC")]
    verdicts = [
        _verdict("q:c1", "q:c2", "sA", "sB", "agrees"),
        _verdict("q:c1", "q:c3", "sA", "sC", "agrees"),
    ]
    s = {sc.claim_id: sc for sc in score_claims(claims, verdicts)}["q:c1"]
    assert s.n_other_sources == 2
    assert s.confidence == 1.0


def test_deterministic_and_ranked_by_confidence():
    claims = [claim("q:c1", "sA"), claim("q:c2", "sB"), claim("q:c3", "sC")]
    verdicts = [
        _verdict("q:c2", "q:c1", "sB", "sA", "agrees"),
        _verdict("q:c2", "q:c3", "sB", "sC", "agrees"),
        _verdict("q:c3", "q:c1", "sC", "sA", "contradicts"),
    ]
    first = ranked_claim_ids(score_claims(claims, verdicts))
    second = ranked_claim_ids(score_claims(claims, verdicts))
    assert first == second  # deterministic
    # c2 (two agreements, no contradiction) ranks above c3 (penalized).
    assert first.index("q:c2") < first.index("q:c3")
