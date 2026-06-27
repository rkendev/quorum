"""Frozen-corpus snapshot: the one non-deterministic step (the fetch) made durable.

Chunks are deterministic (hash of document id and ordinal) and embeddings
regenerate from the pinned model, so the only thing that must be frozen is the set
of fetched documents. A `DocumentSnapshot` is that frozen unit: the document fields
that survive a rebuild, minus `fetched_at` (a wall-clock value that would make the
file churn). The snapshot is written sorted by (source, external_id) so the file is
byte-stable across runs, and its sha256 is recorded in the manifest so the corpus,
the hand-labels, and the candidate set can never silently drift apart.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db.models import Document
from .openalex import RawDoc

# Deterministic stand-in for the per-document fetch timestamp, which the snapshot
# intentionally drops. Loading from the snapshot is a rebuild, not a fetch, so a
# fixed value keeps the materialized DB reproducible without a wall-clock read.
SNAPSHOT_LOAD_FETCHED_AT = datetime(2026, 6, 27)


class DocumentSnapshot(BaseModel):
    """One frozen document. The unit committed to data/corpus_snapshot.jsonl."""

    source: Literal["openalex", "arxiv"]
    external_id: str = Field(min_length=1)
    doi: Optional[str] = None
    title: str
    abstract: str = Field(min_length=1)
    license: str
    published: Optional[str] = None  # ISO date-string, nullable

    @property
    def source_id(self) -> str:
        return f"{self.source}:{self.external_id}"


def _published_str(value: date | None) -> str | None:
    return value.isoformat() if value else None


def _parse_published(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


def from_document(doc: Document) -> DocumentSnapshot:
    return DocumentSnapshot(
        source=doc.source,
        external_id=doc.external_id,
        doi=doc.doi,
        title=doc.title,
        abstract=doc.abstract,
        license=doc.license,
        published=_published_str(doc.published),
    )


def to_rawdoc(snap: DocumentSnapshot) -> RawDoc:
    """Rebuild a RawDoc for the ingest path. fetched_at is the fixed load sentinel."""
    return RawDoc(
        source=snap.source,
        external_id=snap.external_id,
        doi=snap.doi,
        title=snap.title,
        abstract=snap.abstract,
        license=snap.license,
        published=_parse_published(snap.published),
        fetched_at=SNAPSHOT_LOAD_FETCHED_AT,
    )


def collect_snapshot(session: Session) -> list[DocumentSnapshot]:
    """All documents, sorted by (source, external_id) for a byte-stable file."""
    docs = session.scalars(select(Document).order_by(Document.source, Document.external_id)).all()
    return [from_document(d) for d in docs]


def serialize(rows: list[DocumentSnapshot]) -> str:
    """JSONL text: one DocumentSnapshot per line, keys sorted, trailing newline."""
    lines = []
    for row in rows:
        payload = row.model_dump(mode="json")
        lines.append(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return "\n".join(lines) + "\n"


def write_snapshot(session: Session, path: Path) -> list[DocumentSnapshot]:
    rows = collect_snapshot(session)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialize(rows), encoding="utf-8")
    return rows


def load_snapshot(path: Path) -> list[DocumentSnapshot]:
    """Read and validate the frozen snapshot, sorted by (source, external_id)."""
    rows: list[DocumentSnapshot] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append(DocumentSnapshot.model_validate_json(line))
    rows.sort(key=lambda r: (r.source, r.external_id))
    return rows


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
