"""Ingestion pipeline: fetch, dedup, upsert, chunk, embed, manifest.

Idempotent by construction. Documents upsert on (source, external_id); chunks and
embeddings are delete-then-insert per document, so a second run produces identical
row counts. Index DDL is owned by the Alembic migration, not this module. The run
writes data/snapshot_manifest.json so the corpus is reproducible from
config/ingest.yaml plus the pinned embedding revision.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from ..db.models import Chunk, Document, Embedding
from ..db.session import make_engine, make_sessionmaker
from . import core_select
from .arxiv import fetch_arxiv
from .chunking import chunk_document
from .embeddings import MODEL_NAME, MODEL_REVISION, embed_texts
from .openalex import RawDoc, fetch_openalex

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "config" / "ingest.yaml"
MANIFEST_PATH = ROOT / "data" / "snapshot_manifest.json"
CORE_CANDIDATES_PATH = ROOT / "examples" / "quorum_v1" / "core_candidates.jsonl"

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^a-z0-9 ]+")


def load_env(env_path: Path = ROOT / ".env") -> None:
    """Minimal .env loader. Existing environment variables win."""
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


def _dedup_key(doc: RawDoc) -> str:
    if doc.doi:
        return f"doi:{doc.doi}"
    title = _PUNCT_RE.sub("", _WS_RE.sub(" ", doc.title.lower())).strip()
    return f"title:{title}"


def dedup(docs: list[RawDoc]) -> list[RawDoc]:
    """Drop duplicates by DOI when present, else by normalized title. Stable:
    the first occurrence wins."""
    seen: set[str] = set()
    out: list[RawDoc] = []
    for doc in docs:
        key = _dedup_key(doc)
        if key in seen:
            continue
        seen.add(key)
        out.append(doc)
    return out


def trim(docs: list[RawDoc], target: int) -> list[RawDoc]:
    """Stable, deterministic trim to `target`: sort by (source, external_id)."""
    ordered = sorted(docs, key=lambda d: (d.source, d.external_id))
    return ordered[:target]


def upsert_document(session: Session, doc: RawDoc, snapshot_id: str) -> int:
    stmt = (
        pg_insert(Document)
        .values(
            source=doc.source,
            external_id=doc.external_id,
            doi=doc.doi,
            title=doc.title,
            abstract=doc.abstract,
            license=doc.license,
            published=doc.published,
            fetched_at=doc.fetched_at,
            snapshot_id=snapshot_id,
        )
        .on_conflict_do_update(
            index_elements=["source", "external_id"],
            set_={
                "doi": doc.doi,
                "title": doc.title,
                "abstract": doc.abstract,
                "license": doc.license,
                "published": doc.published,
                "fetched_at": doc.fetched_at,
            },
        )
        .returning(Document.id)
    )
    return session.execute(stmt).scalar_one()


def reindex_document(session: Session, document_id: int, abstract: str, title: str) -> int:
    """Delete-then-insert chunks + embeddings for one document. Returns chunk count."""
    session.execute(delete(Chunk).where(Chunk.document_id == document_id))
    text = f"{title}. {abstract}" if title else abstract
    specs = chunk_document(document_id, text)
    if not specs:
        return 0
    vectors = embed_texts([s.text for s in specs])
    for spec, vector in zip(specs, vectors, strict=True):
        session.add(
            Chunk(
                id=spec.id,
                document_id=document_id,
                ordinal=spec.ordinal,
                text=spec.text,
                token_count=spec.token_count,
            )
        )
        session.flush()
        session.add(
            Embedding(
                chunk_id=spec.id,
                vector=vector,
                model=MODEL_NAME,
                model_revision=MODEL_REVISION,
            )
        )
    return len(specs)


def run_ingest(
    config: dict,
    *,
    openalex_cap: int | None = None,
    arxiv_cap: int | None = None,
    target: int | None = None,
) -> dict:
    snapshot_id = config["snapshot_id"]
    target_total = target or config["target_total"]
    sources = config["sources"]

    api_key = os.environ.get("OPENALEX_API_KEY", "")
    oa = sources["openalex"]
    ax = sources["arxiv"]

    raw: list[RawDoc] = []
    if api_key:
        raw.extend(
            fetch_openalex(
                api_key,
                oa["queries"],
                oa.get("filters", ""),
                openalex_cap or oa["per_query_cap"],
            )
        )
    else:
        print("OPENALEX_API_KEY not set; skipping OpenAlex source", file=sys.stderr)
    raw.extend(fetch_arxiv(ax["categories"], ax["queries"], arxiv_cap or ax["per_query_cap"]))

    deduped = dedup(raw)
    trimmed = trim(deduped, target_total)

    engine = make_engine()
    Session_ = make_sessionmaker(engine)
    per_source: dict[str, int] = {}
    total_chunks = 0
    with Session_() as session:
        for doc in trimmed:
            doc_id = upsert_document(session, doc, snapshot_id)
            total_chunks += reindex_document(session, doc_id, doc.abstract, doc.title)
            per_source[doc.source] = per_source.get(doc.source, 0) + 1
        session.commit()

        total_docs = session.scalar(select(func.count()).select_from(Document))
        total_chunks_db = session.scalar(select(func.count()).select_from(Chunk))
        total_emb = session.scalar(select(func.count()).select_from(Embedding))

    manifest = {
        "snapshot_id": snapshot_id,
        "fetch_date": datetime.now(timezone.utc).date().isoformat(),
        "target_total": target_total,
        "per_source_ingested": per_source,
        "total_documents": total_docs,
        "total_chunks": total_chunks_db,
        "total_embeddings": total_emb,
        "embedding_model": MODEL_NAME,
        "embedding_model_revision": MODEL_REVISION,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def run_select_core(per_question: int = 10) -> int:
    engine = make_engine()
    Session_ = make_sessionmaker(engine)
    with Session_() as session:
        grouped = core_select.select_candidates(session, per_question=per_question)
    count = core_select.write_candidates(grouped, CORE_CANDIDATES_PATH)
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="quorum-ingest", description="Quorum corpus ingestion")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--openalex-cap", type=int, default=None, help="override per-query cap")
    parser.add_argument("--arxiv-cap", type=int, default=None, help="override per-query cap")
    parser.add_argument("--target", type=int, default=None, help="override target_total")
    parser.add_argument(
        "--select-core",
        action="store_true",
        help="select contested-core candidates from the ingested corpus and exit",
    )
    parser.add_argument("--per-question", type=int, default=10)
    args = parser.parse_args(argv)

    load_env()

    if args.select_core:
        count = run_select_core(per_question=args.per_question)
        print(f"wrote {count} core candidates to {CORE_CANDIDATES_PATH}")
        return 0

    config = yaml.safe_load(args.config.read_text())
    manifest = run_ingest(
        config,
        openalex_cap=args.openalex_cap,
        arxiv_cap=args.arxiv_cap,
        target=args.target,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
