"""Sparse retrieval: Postgres full-text over the generated chunk tsvector.

`websearch_to_tsquery('english', :q)` against the `tsv` column (GENERATED from
chunk text in the 0001 migration), ranked by `ts_rank`, top `n_sparse`. Returns
the same Candidate shape as dense retrieval. A query with no lexical match
returns an empty list (the fusion step still has the dense candidates).
"""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.orm import Session

from .types import Candidate

N_SPARSE = 50

_SQL = text(
    """
    SELECT c.id AS chunk_id,
           c.document_id AS document_id,
           d.source AS source,
           d.external_id AS external_id,
           ts_rank(c.tsv, query) AS rank_score
    FROM chunks c
    JOIN documents d ON d.id = c.document_id,
         websearch_to_tsquery('english', :q) AS query
    WHERE c.tsv @@ query
    ORDER BY rank_score DESC, c.id ASC
    LIMIT :n
    """
)


def sparse_search(session: Session, query: str, *, n_sparse: int = N_SPARSE) -> list[Candidate]:
    rows = session.execute(_SQL, {"q": query, "n": n_sparse}).all()
    out: list[Candidate] = []
    for rank, row in enumerate(rows, start=1):
        out.append(
            Candidate(
                chunk_id=row.chunk_id,
                document_id=row.document_id,
                source_id=f"{row.source}:{row.external_id}",
                rank=rank,
                score=float(row.rank_score),
            )
        )
    return out
