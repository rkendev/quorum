"""contradiction-recall scorer over a crafted artifact (no API, no DB).

Builds a detector-verdict artifact from the real adversarial gold and checks the
scorer's recall arithmetic: a perfect detector scores 1.0, and flipping one gold
``contradicts`` verdict drops exactly that question's recall.
"""

import math

from quorum.reasoning import evaluate


def _artifact_from_adversarial(flip_one_contradicts=False):
    """A minimal artifact whose detections mirror the gold adversarial labels."""
    rows = evaluate.load_gold_rows()
    claim_by_id = {c.claim_id: c for r in rows for c in r.gold_claims}
    detections = []
    flipped = False
    for ap in evaluate.load_adversarial():
        verdict = ap.label
        if flip_one_contradicts and ap.label == "contradicts" and not flipped:
            verdict = "unrelated"
            flipped = True
            flip_q = evaluate.question_key(ap.claim_a_id)
        a, b = claim_by_id[ap.claim_a_id], claim_by_id[ap.claim_b_id]
        detections.append(
            {
                "cache_key": f"detect:test:{ap.claim_a_id}|{ap.claim_b_id}",
                "claim_a_id": a.claim_id,
                "claim_b_id": b.claim_id,
                "source_a_id": a.source_id,
                "source_b_id": b.source_id,
                "verdict": verdict,
                "kinds": ["adversarial"],
                "gold_label": ap.label,
            }
        )
    artifact = {
        "model": "test",
        "prompt_version": "test",
        "detections": detections,
        "extractions": [],
    }
    return artifact, (flip_q if flip_one_contradicts else None)


def test_perfect_detector_scores_full_recall():
    artifact, _ = _artifact_from_adversarial()
    scored = evaluate.score_outputs(artifact)
    cr = scored["contradiction_recall"]
    assert cr["mean"] == 1.0
    assert all(v == 1.0 for v in cr["per_question"].values())


def test_flipping_one_contradicts_drops_that_question():
    artifact, flip_q = _artifact_from_adversarial(flip_one_contradicts=True)
    scored = evaluate.score_outputs(artifact)
    cr = scored["contradiction_recall"]["per_question"]
    assert cr[flip_q] < 1.0
    other = [v for q, v in cr.items() if q != flip_q]
    assert all(v == 1.0 for v in other)


def test_abstention_question_has_no_contradicts_pairs():
    # Carbon tax (abstention) is all 'agrees' in the gold, so it never appears in
    # the contradiction-recall table.
    artifact, _ = _artifact_from_adversarial()
    scored = evaluate.score_outputs(artifact)
    assert "carbon_tax_effectiveness" not in scored["contradiction_recall"]["per_question"]
    assert not math.isnan(scored["contradiction_recall"]["mean"])
