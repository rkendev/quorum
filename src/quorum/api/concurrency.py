"""Bounded-concurrency helper for the live /answer path.

The live pipeline makes many independent LLM calls: one claim-extraction call per
retrieved source and one contradiction call per claim pair. Run sequentially they
dominate the novel-answer wall time (up to ~67 calls back to back). This helper
runs a list of zero-argument thunks concurrently with at most ``limit`` in flight
at once and returns their results in input order, so the caller keeps verdicts
mapped to the same claim pairs as the sequential version produced.

A thread pool, not asyncio: the Anthropic SDK call is synchronous, the shared
:class:`~quorum.llm.client.LLMClient` guards its own spend accumulator with a
lock, and the SDK client is safe to call from multiple threads. The first
exception raised by any thunk propagates to the caller (the live path relies on
``SpendCapExceeded`` surfacing); the pool's context manager still waits for the
already-running thunks to finish on the way out, so the client's accumulator
keeps every cost that was actually incurred and the durable ledger stays exact.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable, TypeVar

T = TypeVar("T")


def run_bounded(thunks: list[Callable[[], T]], *, limit: int) -> list[T]:
    """Run ``thunks`` concurrently, at most ``limit`` at once, results in order.

    Each element of ``thunks`` is a no-argument callable. Result ``i`` is the
    return value of ``thunks[i]``, regardless of completion order. The first
    thunk (in submission order) that raises re-raises here; remaining in-flight
    thunks still finish before the pool shuts down.
    """
    if limit < 1:
        raise ValueError("limit must be >= 1")
    if not thunks:
        return []
    # Every slot is overwritten before return (one per future), so no None leaks.
    results: list[T] = [None] * len(thunks)  # type: ignore[list-item]
    with ThreadPoolExecutor(max_workers=limit) as pool:
        futures = [pool.submit(thunk) for thunk in thunks]
        for i, future in enumerate(futures):
            results[i] = future.result()
    return results
