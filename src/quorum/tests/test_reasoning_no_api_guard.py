"""Zero-API CI guard: the scoring/test path makes no live Anthropic call.

CI has no Anthropic key; scoring runs from the committed artifact. This test
makes any attempt to construct an Anthropic client fail, then exercises the
scoring and replay paths to prove they never touch the network. Mirrors the
project's no-key/no-DB guard posture so `make check` stays green offline.
"""

import json

import pytest

from quorum.contradiction.detect import detect_pair
from quorum.llm.client import LLMClient, load_replay_store
from quorum.reasoning import evaluate


@pytest.fixture
def anthropic_calls_explode(monkeypatch):
    import anthropic

    def _boom(*args, **kwargs):
        raise AssertionError("live Anthropic client constructed in a no-API path")

    monkeypatch.setattr(anthropic, "Anthropic", _boom)


def test_score_path_constructs_no_client(anthropic_calls_explode):
    # A crafted artifact, scored end to end, must not build an Anthropic client.
    rows = evaluate.load_gold_rows()
    claim_by_id = {c.claim_id: c for r in rows for c in r.gold_claims}
    detections = [
        {
            "cache_key": "k",
            "claim_a_id": ap.claim_a_id,
            "claim_b_id": ap.claim_b_id,
            "source_a_id": claim_by_id[ap.claim_a_id].source_id,
            "source_b_id": claim_by_id[ap.claim_b_id].source_id,
            "verdict": ap.label,
            "kinds": ["adversarial"],
            "gold_label": ap.label,
        }
        for ap in evaluate.load_adversarial()
    ]
    artifact = {"model": "m", "prompt_version": "p", "detections": detections, "extractions": []}
    scored = evaluate.score_outputs(artifact)
    assert scored["contradiction_recall"]["mean"] == 1.0


def test_replay_path_constructs_no_client(anthropic_calls_explode):
    if not evaluate.OUTPUTS_PATH.exists():
        pytest.skip("data/reasoning_outputs.json not committed yet")
    artifact = json.loads(evaluate.OUTPUTS_PATH.read_text())
    client = LLMClient(
        replay=load_replay_store(artifact), prompt_version=artifact["prompt_version"]
    )
    claim_by_id = {c.claim_id: c for r in evaluate.load_gold_rows() for c in r.gold_claims}
    det = next(d for d in artifact["detections"] if d["claim_a_id"] in claim_by_id)
    a, b = claim_by_id[det["claim_a_id"]], claim_by_id[det["claim_b_id"]]
    assert detect_pair(a, b, client=client).verdict == det["verdict"]
