"""Dense retrieval: pgvector cosine nearest neighbours over embeddings.

Orders chunks by cosine distance (`<=>`, vector_cosine_ops) to the query
vector and returns the top `n_dense` as Candidate rows, joining documents to
build the `source:external_id` source_id. Lower distance is nearer.
"""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db.models import Chunk, Document, Embedding
from .types import Candidate

N_DENSE = 50


def dense_search(
    session: Session,
    query_vector: Sequence[float],
    *,
    n_dense: int = N_DENSE,
) -> list[Candidate]:
    distance = Embedding.vector.cosine_distance(list(query_vector)).label("distance")
    stmt = (
        select(Chunk.id, Chunk.document_id, Document.source, Document.external_id, distance)
        .select_from(Embedding)
        .join(Chunk, Chunk.id == Embedding.chunk_id)
        .join(Document, Document.id == Chunk.document_id)
        .order_by(distance)
        .limit(n_dense)
    )
    out: list[Candidate] = []
    for rank, row in enumerate(session.execute(stmt), start=1):
        out.append(
            Candidate(
                chunk_id=row.id,
                document_id=row.document_id,
                source_id=f"{row.source}:{row.external_id}",
                rank=rank,
                score=float(row.distance),
            )
        )
    return out
