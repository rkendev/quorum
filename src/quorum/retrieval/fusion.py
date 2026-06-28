"""Reciprocal Rank Fusion. Pure, deterministic, no database.

Given two or more ranked lists of ids, score each id by
`sum(weight / (k + rank))` over the lists it appears in (ranks 1-based,
k = 60, equal weights by default), and return the ids ordered by descending
fused score. Ties break by id so the order is stable across machines.
"""

from __future__ import annotations

from collections.abc import Sequence

RRF_K = 60


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    *,
    k: int = RRF_K,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse ranked id lists into one list of (id, score) by descending score.

    Each list is a sequence of ids in rank order (index 0 is rank 1). An id's
    score is the sum over the lists containing it of `weight / (k + rank)`.
    """
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights must match the number of ranked lists")

    scores: dict[str, float] = {}
    for ranked, weight in zip(ranked_lists, weights, strict=True):
        for index, item_id in enumerate(ranked):
            rank = index + 1
            scores[item_id] = scores.get(item_id, 0.0) + weight / (k + rank)

    # Descending score, then ascending id for a deterministic tie-break.
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
