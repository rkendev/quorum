"""Shared dataclasses for the retrieval pipeline.

Candidate is what dense and sparse retrieval return (one ranked chunk hit).
Result is what the pipeline returns after RRF fusion and MMR (one selected
chunk, carrying its source_id and the scores that placed it there).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    """One ranked hit from a single retriever (dense or sparse)."""

    chunk_id: str
    document_id: int
    source_id: str  # "source:external_id"
    rank: int  # 1-based rank within this retriever's list
    score: float  # raw signal: cosine distance (dense) or ts_rank (sparse)


@dataclass(frozen=True)
class Result:
    """One selected chunk after fusion and diversification."""

    chunk_id: str
    document_id: int
    source_id: str
    title: str
    rrf_score: float  # fused relevance going into MMR
    mmr_rank: int  # 1-based position in the diversified output
