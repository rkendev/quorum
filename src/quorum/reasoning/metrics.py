"""Rank-correlation and recall metrics for the reasoning eval (pure code).

Spearman rho and Kendall tau are implemented directly (no scipy) over the small
per-question rankings. With 3 to 9 claims across 4 non-abstaining questions these
correlations are small-n and noisy, reported as directional. contradiction-recall
is recall over the gold ``contradicts`` pairs.
"""

from __future__ import annotations

import math
import random
from typing import Optional


def _positions(order: list[str]) -> dict[str, int]:
    return {cid: i for i, cid in enumerate(order)}


def spearman(pred_order: list[str], gold_order: list[str]) -> float:
    """Spearman rank correlation between two orderings of the same id set.

    Returns NaN for fewer than two ranked items (undefined). Assumes both
    orderings cover the same ids; ranks come from list position.
    """
    ids = list(gold_order)
    n = len(ids)
    if n < 2:
        return math.nan
    pp = _positions(pred_order)
    pg = _positions(gold_order)
    if any(cid not in pp for cid in ids):
        raise ValueError("pred_order is missing ids present in gold_order")
    d2 = sum((pp[cid] - pg[cid]) ** 2 for cid in ids)
    return 1.0 - (6.0 * d2) / (n * (n * n - 1))


def kendall_tau(pred_order: list[str], gold_order: list[str]) -> float:
    """Kendall tau-a between two strict orderings of the same id set.

    Strict orderings (no ties), so tau-a = (concordant - discordant) / C(n, 2).
    Returns NaN for fewer than two items.
    """
    ids = list(gold_order)
    n = len(ids)
    if n < 2:
        return math.nan
    pp = _positions(pred_order)
    if any(cid not in pp for cid in ids):
        raise ValueError("pred_order is missing ids present in gold_order")
    concordant = discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = ids[i], ids[j]
            # gold ranks a above b (earlier in gold_order). Agreement = pred agrees.
            if pp[a] < pp[b]:
                concordant += 1
            else:
                discordant += 1
    total = n * (n - 1) / 2
    return (concordant - discordant) / total


def mean_ignoring_nan(values: list[float]) -> Optional[float]:
    """Mean of the non-NaN values, or None if all are NaN/empty."""
    real = [v for v in values if not math.isnan(v)]
    if not real:
        return None
    return sum(real) / len(real)


def recall(flagged: int, total: int) -> float:
    """flagged / total, with 0 total mapped to NaN (no gold positives)."""
    if total == 0:
        return math.nan
    return flagged / total


def _percentile(sorted_vals: list[float], p: float) -> float:
    """Nearest-rank percentile of an already-sorted list. p in [0, 1]."""
    idx = int(round(p * (len(sorted_vals) - 1)))
    return sorted_vals[min(len(sorted_vals) - 1, max(0, idx))]


def bootstrap_mean_ci(
    values: list[float],
    *,
    confidence: float = 0.90,
    resamples: int = 10000,
    seed: int = 0,
) -> dict[str, Optional[float]]:
    """Bootstrap confidence interval for the mean of `values` (NaN dropped).

    Resamples the per-question values with replacement and takes the percentile
    interval of the resampled means. Deterministic for a fixed seed, so the eval
    recompute stays bit-stable. Returns the interval bounds, its half-width, and
    ``n`` (the count of real values the interval rests on). With fewer than two
    real values the interval is undefined and the bounds are None.
    """
    real = [v for v in values if not math.isnan(v)]
    n = len(real)
    if n < 2:
        return {"low": None, "high": None, "half_width": None, "n": n}
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += real[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    tail = (1.0 - confidence) / 2.0
    low = _percentile(means, tail)
    high = _percentile(means, 1.0 - tail)
    return {"low": low, "high": high, "half_width": (high - low) / 2.0, "n": n}
