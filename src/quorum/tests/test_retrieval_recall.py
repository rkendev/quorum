"""DB + corpus-gated context-recall baseline over the 5 gold questions.

Triple-gated: skipped when DATABASE_URL is unset, and skipped when the frozen
climate snapshot is not loaded (so CI, whose Postgres holds only the migration
and the integration mini-corpus, skips it). Run on the VPS after `make load`,
it exercises the full hybrid pipeline against the real corpus and checks that
the eval artifact reproduces its recall numbers when re-scored. Uses the real
pinned embedding model, so it is a VPS step, not a CI gate this phase.
"""

import os
from pathlib import Path

import pytest
from sqlalchemy import func, select

from quorum.db.models import Document
from quorum.db.session import make_engine, make_sessionmaker
from quorum.retrieval.evaluate import RECALL_K, load_gold, run_eval, score_artifact

CLIMATE_SNAPSHOT = "2026-06-27-climate-v1"

pytestmark = pytest.mark.skipif(
    not os.environ.get("DATABASE_URL"), reason="DATABASE_URL not set; recall baseline skipped"
)


def test_context_recall_baseline_reproduces_from_artifact(tmp_path):
    engine = make_engine()
    Session_ = make_sessionmaker(engine)
    with Session_() as session:
        present = session.scalar(
            select(func.count())
            .select_from(Document)
            .where(Document.snapshot_id == CLIMATE_SNAPSHOT)
        )
        if not present:
            pytest.skip(f"climate snapshot {CLIMATE_SNAPSHOT} not loaded; run make load first")

        results_path = tmp_path / "recall.json"
        artifact = run_eval(session, lambda_=0.5, results_path=results_path)

    gold = load_gold()
    assert len(artifact["questions"]) == len(gold) == 5

    # Re-scoring the stored artifact reproduces the live numbers (no model call).
    rescored = score_artifact(artifact)
    from_disk = score_artifact(__import__("json").loads(Path(results_path).read_text()))
    assert rescored["mean"] == from_disk["mean"]

    for k in RECALL_K:
        assert 0.0 <= rescored["mean"][k] <= 1.0
    # The retriever finds at least one gold source for at least one question.
    assert any(any(pq["recall"][k] > 0.0 for k in RECALL_K) for pq in rescored["per_question"])
