"""Maximal Marginal Relevance. Pure, deterministic, no database.

Standard marginal formulation: starting from the most relevant candidate,
iteratively pick the candidate maximising
`lambda * relevance - (1 - lambda) * max_cosine_to_already_selected`.
Relevance is min-max normalized across the candidate pool so it shares the
[0, 1] scale of the cosine diversity term and lambda stays meaningful.
Ties break by id so selection is stable across machines.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _normalize_relevance(relevances: dict[str, float]) -> dict[str, float]:
    values = relevances.values()
    lo, hi = min(values), max(values)
    if hi == lo:
        return {item_id: 1.0 for item_id in relevances}
    span = hi - lo
    return {item_id: (rel - lo) / span for item_id, rel in relevances.items()}


def mmr_select(
    candidates: Sequence[tuple[str, float, Sequence[float]]],
    *,
    lambda_: float = 0.5,
    k_out: int = 10,
) -> list[str]:
    """Select up to `k_out` ids by MMR; return them in selection order.

    `candidates` are `(id, relevance, vector)` triples. Higher relevance is
    better. With lambda = 1 this is pure relevance ranking; lower lambda trades
    relevance for diversity and will drop a near-duplicate of an already
    selected item.
    """
    if not candidates or k_out <= 0:
        return []

    vectors = {cid: vec for cid, _, vec in candidates}
    relevance = _normalize_relevance({cid: rel for cid, rel, _ in candidates})
    remaining = [cid for cid, _, _ in candidates]

    selected: list[str] = []
    # Cache similarities to already-selected items to avoid recomputation.
    max_sim: dict[str, float] = {cid: 0.0 for cid in remaining}

    while remaining and len(selected) < k_out:
        if not selected:
            # Seed with the most relevant; id tie-break for determinism.
            best = min(remaining, key=lambda cid: (-relevance[cid], cid))
        else:
            last = selected[-1]
            for cid in remaining:
                sim = _cosine(vectors[cid], vectors[last])
                if sim > max_sim[cid]:
                    max_sim[cid] = sim
            best = min(
                remaining,
                key=lambda cid: (
                    -(lambda_ * relevance[cid] - (1.0 - lambda_) * max_sim[cid]),
                    cid,
                ),
            )
        selected.append(best)
        remaining.remove(best)

    return selected
