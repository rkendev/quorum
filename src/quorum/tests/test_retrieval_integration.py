"""DB-gated integration: hybrid retrieval end to end over a mini-corpus.

Skipped when DATABASE_URL is unset, so `make check` stays green with no
database. Embeddings are stubbed deterministically from text content (token
signal so lexically similar texts are closer) to exercise dense + sparse + RRF +
MMR without downloading the model. Asserts retrieval returns rows that map to
real source_ids and that a lexically matching document is retrieved.
"""

import hashlib
import math
import os
from datetime import datetime, timezone

import pytest
from sqlalchemy import delete, text

from quorum.db.models import Document
from quorum.db.session import make_engine, make_sessionmaker
from quorum.ingest import pipeline as ingest_pipeline
from quorum.ingest.openalex import RawDoc
from quorum.retrieval import pipeline as retrieval_pipeline
from quorum.retrieval.dense import dense_search
from quorum.retrieval.sparse import sparse_search

from .db_guard import guard_test_db

pytestmark = pytest.mark.skipif(
    not os.environ.get("DATABASE_URL"),
    reason="DATABASE_URL not set; retrieval integration skipped",
)

SNAPSHOT = "test-retrieval-mini"

MINI_CORPUS = [
    RawDoc(
        source="openalex",
        external_id="RET0001",
        doi="10.0000/ret1",
        title="Carbon tax effects on emissions",
        abstract=(
            "A carbon tax reduced emissions in this study. The measured decline "
            "in carbon dioxide persisted over five years as energy prices rose."
        ),
        license="CC0",
        published=None,
        fetched_at=datetime(2026, 1, 1, tzinfo=timezone.utc).replace(tzinfo=None),
    ),
    RawDoc(
        source="arxiv",
        external_id="2101.10001v1",
        doi=None,
        title="Grid reliability with renewable integration",
        abstract=(
            "Renewable integration challenges grid reliability under high "
            "penetration. Storage and demand response mitigate intermittency."
        ),
        license="arxiv",
        published=None,
        fetched_at=datetime(2026, 1, 1, tzinfo=timezone.utc).replace(tzinfo=None),
    ),
    RawDoc(
        source="arxiv",
        external_id="2101.10002v1",
        doi=None,
        title="Nuclear power and decarbonization pathways",
        abstract=(
            "Nuclear power provides low-carbon baseload in decarbonization "
            "pathways. Cost and siting remain open questions for new build."
        ),
        license="arxiv",
        published=None,
        fetched_at=datetime(2026, 1, 1, tzinfo=timezone.utc).replace(tzinfo=None),
    ),
]

ALL_SOURCE_IDS = {f"{d.source}:{d.external_id}" for d in MINI_CORPUS}


def _stub_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic 768-dim vectors with a per-token signal so texts sharing
    words land closer in cosine space."""
    out: list[list[float]] = []
    for t in texts:
        vec = [0.0] * 768
        for word in set(t.lower().split()):
            idx = int(hashlib.sha256(word.encode()).hexdigest(), 16) % 768
            vec[idx] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        out.append([x / norm for x in vec])
    return out


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(ingest_pipeline, "embed_texts", _stub_embed)
    monkeypatch.setattr(retrieval_pipeline, "embed_texts", _stub_embed)
    engine = make_engine()
    Session_ = make_sessionmaker(engine)
    with Session_() as s:
        guard_test_db(s)
        # Force exact (sequential) scan for this tiny mini-corpus. The HNSW index
        # is shared across DB-gated test files; a prior file that inserts then
        # deletes rows leaves tombstones in the graph, and an approximate index
        # scan can then return zero rows on so few live nodes. This test
        # validates retrieval plumbing (joins, ordering, source_id mapping), not
        # approximate-index recall, so exact search keeps it order-independent.
        s.execute(text("SET enable_indexscan = off"))
        s.execute(text("SET enable_bitmapscan = off"))
        s.execute(delete(Document).where(Document.snapshot_id == SNAPSHOT))
        s.commit()
        for doc in MINI_CORPUS:
            doc_id = ingest_pipeline.upsert_document(s, doc, SNAPSHOT)
            ingest_pipeline.reindex_document(s, doc_id, doc.abstract, doc.title)
        s.commit()
        yield s
        s.execute(delete(Document).where(Document.snapshot_id == SNAPSHOT))
        s.commit()


def test_dense_search_returns_ranked_candidates(session):
    qvec = _stub_embed(["carbon tax emissions"])[0]
    hits = dense_search(session, qvec, n_dense=10)
    assert hits
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
    assert all(h.source_id in ALL_SOURCE_IDS for h in hits)


def test_sparse_search_matches_lexically(session):
    hits = sparse_search(session, "renewable grid reliability", n_sparse=10)
    assert hits
    assert "arxiv:2101.10001v1" in {h.source_id for h in hits}


def test_retrieve_end_to_end_maps_to_source_ids(session):
    results = retrieval_pipeline.retrieve(
        "carbon tax reduce emissions", k_out=3, lambda_=0.5, session=session
    )
    assert results
    assert [r.mmr_rank for r in results] == list(range(1, len(results) + 1))
    assert all(r.source_id in ALL_SOURCE_IDS for r in results)
    # The carbon-tax document is the obvious lexical + dense match.
    assert "openalex:RET0001" in {r.source_id for r in results}


def test_dedup_source_ids_preserves_order(session):
    results = retrieval_pipeline.retrieve(
        "decarbonization nuclear power", k_out=3, lambda_=0.5, session=session
    )
    deduped = retrieval_pipeline.dedup_source_ids(results)
    assert deduped == list(dict.fromkeys(r.source_id for r in results))
