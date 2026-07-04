"""Split discipline: the committed judge artifact is exactly the holdout scope.

Guards the binding rule that judge-v1 iterates on train only and the holdout
subset is scored once as the sole committed artifact. Until the holdout run lands
(Phase B), the committed-artifact assertions skip; the mapping and scope-join
checks run regardless.
"""

import json

from quorum.judge.faithfulness import scope_ids, split_id_to_component_key
from quorum.judge.run import build_scope_work
from quorum.judge.score import FAITHFULNESS_ARTIFACT
from quorum.reasoning.evaluate import load_gold_rows


def test_scope_join_matches_sealed_split():
    holdout = set(scope_ids("holdout"))
    train = set(scope_ids("train"))
    assert len(holdout) == 15 and len(train) == 10
    assert holdout.isdisjoint(train)
    # build_scope_work is keyed by the sealed split id, one entry per split id.
    assert {q.question_id for q in build_scope_work("holdout")} == holdout
    assert {q.question_id for q in build_scope_work("train")} == train


def test_split_to_component_key_identity_and_divergence():
    mapping = split_id_to_component_key()
    rows_by_qk = {r.question_key: r for r in load_gold_rows()}
    for split_id, component_key in mapping.items():
        row = rows_by_qk[component_key]
        if row.gold_claims:
            # claim-bearing questions: the split id IS the component key.
            assert split_id == component_key
        else:
            # structural-abstention questions diverge: split id is the friendly
            # worksheet stem, component key is the slugified abstain_ key.
            assert component_key.startswith("abstain_")
            assert split_id != component_key


def test_committed_artifact_is_holdout_only():
    if not FAITHFULNESS_ARTIFACT.exists():
        import pytest

        pytest.skip("data/faithfulness_outputs.json not committed yet (Phase B)")
    artifact = json.loads(FAITHFULNESS_ARTIFACT.read_text(encoding="utf-8"))
    assert artifact.get("scope") == "holdout"
    holdout = set(scope_ids("holdout"))
    committed = set(artifact.get("questions", {}))
    # The committed artifact's question ids are exactly the holdout set: no
    # train-only artifact may be committed as the scored artifact.
    assert committed == holdout
    assert committed.isdisjoint(set(scope_ids("train")))
