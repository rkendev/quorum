"""Hybrid retrieval pipeline: embed -> dense + sparse -> RRF -> MMR.

`retrieve(query, k_out, lambda_)` embeds the query in the corpus space, runs
dense (pgvector cosine) and sparse (Postgres FTS) retrieval, fuses the two
ranked lists by Reciprocal Rank Fusion, then diversifies the fused pool to
`k_out` chunks with MMR. Deterministic given the loaded corpus: no LLM call
beyond the local query embedding.
"""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db.models import Chunk, Document, Embedding
from ..ingest.embeddings import embed_texts
from .dense import N_DENSE, dense_search
from .fusion import RRF_K, reciprocal_rank_fusion
from .mmr import mmr_select
from .sparse import N_SPARSE, sparse_search
from .types import Candidate, Result


def embed_query(query: str) -> list[float]:
    """Embed the query string into the pinned corpus embedding space."""
    return embed_texts([query])[0]


def _fetch_metadata(
    session: Session, chunk_ids: Sequence[str]
) -> dict[str, tuple[int, str, str, list[float]]]:
    """chunk_id -> (document_id, source_id, title, vector) for the given chunks."""
    if not chunk_ids:
        return {}
    stmt = (
        select(
            Chunk.id,
            Chunk.document_id,
            Document.source,
            Document.external_id,
            Document.title,
            Embedding.vector,
        )
        .join(Document, Document.id == Chunk.document_id)
        .join(Embedding, Embedding.chunk_id == Chunk.id)
        .where(Chunk.id.in_(list(chunk_ids)))
    )
    meta: dict[str, tuple[int, str, str, list[float]]] = {}
    for row in session.execute(stmt):
        meta[row.id] = (
            row.document_id,
            f"{row.source}:{row.external_id}",
            row.title,
            list(row.vector),
        )
    return meta


def retrieve(
    query: str,
    *,
    k_out: int = 10,
    lambda_: float = 0.5,
    n_dense: int = N_DENSE,
    n_sparse: int = N_SPARSE,
    k: int = RRF_K,
    session: Session | None = None,
) -> list[Result]:
    """Return up to `k_out` diversified chunk Results for the query."""
    if session is None:
        from ..db.session import make_sessionmaker

        with make_sessionmaker()() as own_session:
            return retrieve(
                query,
                k_out=k_out,
                lambda_=lambda_,
                n_dense=n_dense,
                n_sparse=n_sparse,
                k=k,
                session=own_session,
            )

    query_vector = embed_query(query)
    dense = dense_search(session, query_vector, n_dense=n_dense)
    sparse = sparse_search(session, query, n_sparse=n_sparse)

    dense_ids = [c.chunk_id for c in dense]
    sparse_ids = [c.chunk_id for c in sparse]
    fused = reciprocal_rank_fusion([dense_ids, sparse_ids], k=k)
    if not fused:
        return []
    rrf_score = dict(fused)

    meta = _fetch_metadata(session, [cid for cid, _ in fused])
    mmr_input = [(cid, score, meta[cid][3]) for cid, score in fused if cid in meta]
    selected = mmr_select(mmr_input, lambda_=lambda_, k_out=k_out)

    results: list[Result] = []
    for mmr_rank, cid in enumerate(selected, start=1):
        document_id, source_id, title, _ = meta[cid]
        results.append(
            Result(
                chunk_id=cid,
                document_id=document_id,
                source_id=source_id,
                title=title,
                rrf_score=rrf_score[cid],
                mmr_rank=mmr_rank,
            )
        )
    return results


def dedup_source_ids(results: Sequence[Result]) -> list[str]:
    """Source_ids in result order, first occurrence kept (one per source)."""
    seen: set[str] = set()
    ordered: list[str] = []
    for r in results:
        if r.source_id not in seen:
            seen.add(r.source_id)
            ordered.append(r.source_id)
    return ordered


__all__ = ["retrieve", "embed_query", "dedup_source_ids", "Candidate", "Result"]
