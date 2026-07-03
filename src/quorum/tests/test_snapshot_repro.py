"""DB-gated reproducibility: the frozen snapshot rebuilds the corpus deterministically.

Skipped when DATABASE_URL is unset, so `make check` stays green with no database. In
CI this runs against Postgres + pgvector after `alembic upgrade head`. It loads the
committed snapshot into a fresh schema with no network call and asserts the document
set, deterministic chunk ids, and row counts. It does not assert bit-identical
vectors (those vary across machines); embeddings are stubbed so the test exercises
the load path without downloading the pinned model.
"""

import json
import os
from pathlib import Path

import pytest
from sqlalchemy import delete, func, select

from quorum.db.models import Chunk, Document, Embedding
from quorum.db.session import make_engine, make_sessionmaker
from quorum.ingest import pipeline, snapshot

from .db_guard import guard_test_db

pytestmark = pytest.mark.skipif(
    not os.environ.get("DATABASE_URL"), reason="DATABASE_URL not set; reproducibility test skipped"
)

ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT = ROOT / "data" / "corpus_snapshot.jsonl"
MANIFEST = ROOT / "data" / "snapshot_manifest.json"


def _stub_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic unit vectors; valid for cosine HNSW, no model download."""
    out = []
    for i, _ in enumerate(texts):
        base = [0.0] * 768
        base[i % 768] = 1.0
        out.append(base)
    return out


@pytest.fixture
def clean_db():
    engine = make_engine()
    Session_ = make_sessionmaker(engine)
    with Session_() as s:
        guard_test_db(s)
        s.execute(delete(Document))
        s.commit()
    yield Session_
    with Session_() as s:
        s.execute(delete(Document))
        s.commit()


def _chunk_ids(Session_) -> list[str]:
    with Session_() as s:
        return list(s.scalars(select(Chunk.id).order_by(Chunk.id)).all())


def _counts(Session_) -> tuple[int, int, int]:
    with Session_() as s:
        return (
            s.scalar(select(func.count()).select_from(Document)),
            s.scalar(select(func.count()).select_from(Chunk)),
            s.scalar(select(func.count()).select_from(Embedding)),
        )


def test_load_from_snapshot_reproduces_document_set(clean_db, monkeypatch):
    monkeypatch.setattr(pipeline, "embed_texts", _stub_embed)
    manifest = json.loads(MANIFEST.read_text())
    expected_docs = manifest["document_count"]

    result = pipeline.run_from_snapshot(SNAPSHOT)
    assert result["total_documents"] == expected_docs
    assert result["total_chunks"] == result["total_embeddings"]  # one embedding per chunk
    assert result["total_chunks"] >= expected_docs  # at least one chunk per document

    # The materialized document set equals the frozen snapshot's source ids.
    with clean_db() as s:
        db_ids = {
            f"{src}:{ext}"
            for src, ext in s.execute(select(Document.source, Document.external_id)).all()
        }
    snap_ids = {r.source_id for r in snapshot.load_snapshot(SNAPSHOT)}
    assert db_ids == snap_ids


def test_load_from_snapshot_is_idempotent_with_stable_chunk_ids(clean_db, monkeypatch):
    monkeypatch.setattr(pipeline, "embed_texts", _stub_embed)

    pipeline.run_from_snapshot(SNAPSHOT)
    first_counts = _counts(clean_db)
    first_chunk_ids = _chunk_ids(clean_db)

    # Re-run: upsert + delete-then-insert must not duplicate rows or shift chunk ids.
    pipeline.run_from_snapshot(SNAPSHOT)
    assert _counts(clean_db) == first_counts
    assert _chunk_ids(clean_db) == first_chunk_ids
