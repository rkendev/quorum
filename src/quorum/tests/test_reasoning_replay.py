"""Replay / offline pipeline tests (no API, no DB).

The committed data/reasoning_outputs.json is keyed by input, so a replay-mode
client returns stored claims/verdicts with no API call. These run once the
artifact is committed (after the VPS live run) and are skipped before then,
mirroring the project's DB-gated skip pattern.

Replay clients are built with a dummy key: the Anthropic SDK validates the key at
construction, but replay mode never constructs a client, so any key is fine.
"""

import json

import pytest

from quorum.contradiction.detect import detect_pair
from quorum.llm.client import LLMClient, load_replay_store
from quorum.reasoning import evaluate

OUTPUTS = evaluate.OUTPUTS_PATH

pytestmark = pytest.mark.skipif(
    not OUTPUTS.exists(), reason="data/reasoning_outputs.json not committed yet"
)


def _artifact():
    return json.loads(OUTPUTS.read_text())


def test_score_reproduces_from_committed_artifact():
    scored = evaluate.score_outputs(_artifact())
    # Re-scoring the same artifact is identical (the metric is a pure function).
    assert evaluate.score_outputs(_artifact()) == scored
    assert scored["model"] == _artifact()["model"]


def test_replay_client_returns_stored_verdict_without_api():
    artifact = _artifact()
    store = load_replay_store(artifact)
    assert store, "replay store should be non-empty"

    # Build a replay client with a dummy key and the artifact's prompt version,
    # so detect_pair's cache key matches the stored key.
    client = LLMClient(replay=store, api_key="dummy", prompt_version=artifact["prompt_version"])
    assert client.is_replay

    claim_by_id = {c.claim_id: c for r in evaluate.load_gold_rows() for c in r.gold_claims}
    det = next(d for d in artifact["detections"] if d["claim_a_id"] in claim_by_id)
    a, b = claim_by_id[det["claim_a_id"]], claim_by_id[det["claim_b_id"]]

    verdict = detect_pair(a, b, client=client)
    assert verdict.verdict == det["verdict"]
    assert verdict.source_a_id == det["source_a_id"]
    assert client.calls[-1].replayed
    assert client.cumulative_cost_usd == 0.0


def test_artifact_records_model_and_prompt_version():
    artifact = _artifact()
    assert artifact["model"]
    assert artifact["prompt_version"]
