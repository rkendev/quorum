"""Integration tests gated behind DATABASE_URL.

Skipped when DATABASE_URL is unset, so `make check` stays green with no database.
In CI these run against the Postgres+pgvector service after `alembic upgrade head`.
They assert: a tiny fixed mini-corpus ingests idempotently (a re-run gives
identical row counts), and pgvector and FTS queries return rows. Embeddings are
stubbed deterministically so the test exercises the DB plumbing without
downloading the model.
"""

import os
from datetime import datetime, timezone

import pytest
from sqlalchemy import delete, func, select, text

from quorum.db.models import Chunk, Document, Embedding
from quorum.db.session import make_engine, make_sessionmaker
from quorum.ingest import pipeline
from quorum.ingest.openalex import RawDoc

from .db_guard import guard_test_db

pytestmark = pytest.mark.skipif(
    not os.environ.get("DATABASE_URL"), reason="DATABASE_URL not set; integration test skipped"
)

SNAPSHOT = "test-mini-corpus"

MINI_CORPUS = [
    RawDoc(
        source="openalex",
        external_id="TEST0001",
        doi="10.0000/test1",
        title="Carbon tax effects on emissions",
        abstract=(
            "A carbon tax reduced emissions in this study. "
            "The measured decline persisted over five years. "
            "Energy prices rose modestly."
        ),
        license="CC0",
        published=None,
        fetched_at=datetime(2026, 1, 1, tzinfo=timezone.utc).replace(tzinfo=None),
    ),
    RawDoc(
        source="arxiv",
        external_id="2101.00001v1",
        doi=None,
        title="Grid reliability with renewable integration",
        abstract=(
            "Renewable integration challenges grid reliability under high penetration. "
            "Storage and demand response mitigate intermittency. "
            "We model a high-renewable energy system."
        ),
        license="arxiv",
        published=None,
        fetched_at=datetime(2026, 1, 1, tzinfo=timezone.utc).replace(tzinfo=None),
    ),
    RawDoc(
        source="arxiv",
        external_id="2101.00002v1",
        doi=None,
        title="Nuclear power and decarbonization pathways",
        abstract=(
            "Nuclear power provides low-carbon baseload in decarbonization pathways. "
            "Cost and siting remain open questions. "
            "We compare scenarios with and without nuclear."
        ),
        license="arxiv",
        published=None,
        fetched_at=datetime(2026, 1, 1, tzinfo=timezone.utc).replace(tzinfo=None),
    ),
]


def _stub_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic 768-dim vectors. Distinct per text, valid for cosine HNSW."""
    out = []
    for i, _ in enumerate(texts):
        base = [0.0] * 768
        base[i % 768] = 1.0
        out.append(base)
    return out


def _ingest(session, monkeypatch):
    monkeypatch.setattr(pipeline, "embed_texts", _stub_embed)
    for doc in MINI_CORPUS:
        doc_id = pipeline.upsert_document(session, doc, SNAPSHOT)
        pipeline.reindex_document(session, doc_id, doc.abstract, doc.title)
    session.commit()


def _counts(session):
    return (
        session.scalar(
            select(func.count()).select_from(Document).where(Document.snapshot_id == SNAPSHOT)
        ),
        session.scalar(select(func.count()).select_from(Chunk)),
        session.scalar(select(func.count()).select_from(Embedding)),
    )


@pytest.fixture
def session():
    engine = make_engine()
    Session_ = make_sessionmaker(engine)
    with Session_() as s:
        guard_test_db(s)
        # Force exact (sequential) scan for this tiny mini-corpus. The HNSW index
        # is shared across DB-gated test files; insert-then-delete churn leaves
        # tombstones in the graph, and an approximate index scan can then return
        # zero rows on so few live nodes. These tests validate ingest plumbing and
        # that pgvector/FTS queries return rows, not approximate-index recall, so
        # exact search keeps them order-independent across repeated runs.
        s.execute(text("SET enable_indexscan = off"))
        s.execute(text("SET enable_bitmapscan = off"))
        # Clean any prior run of this mini-corpus (cascade clears chunks/embeddings).
        s.execute(delete(Document).where(Document.snapshot_id == SNAPSHOT))
        s.commit()
        yield s
        s.execute(delete(Document).where(Document.snapshot_id == SNAPSHOT))
        s.commit()


def test_mini_corpus_ingests_idempotently(session, monkeypatch):
    _ingest(session, monkeypatch)
    first = _counts(session)
    assert first[0] == len(MINI_CORPUS)
    assert first[1] >= len(MINI_CORPUS)  # at least one chunk per doc
    assert first[1] == first[2]  # one embedding per chunk

    # Re-run: upsert + delete-then-insert chunks must not duplicate rows.
    _ingest(session, monkeypatch)
    assert _counts(session) == first


def test_pgvector_query_returns_rows(session, monkeypatch):
    _ingest(session, monkeypatch)
    probe = session.scalar(select(Embedding.vector))
    knn = select(Embedding.chunk_id).order_by(Embedding.vector.cosine_distance(probe)).limit(3)
    result = session.scalars(knn).all()
    assert len(result) >= 1


def test_fts_query_returns_rows(session, monkeypatch):
    _ingest(session, monkeypatch)
    n = session.scalar(
        text("SELECT count(*) FROM chunks WHERE tsv @@ plainto_tsquery('english', :q)").bindparams(
            q="renewable energy"
        )
    )
    assert n >= 1
