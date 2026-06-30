"""Per-IP fixed-window rate limiter for the /answer endpoint.

A small in-process guard against a single client hammering the endpoint (each
live request can spend real money, so the durable spend cap is the budget guard
and this is the request-rate guard). Fixed window: at most ``limit`` requests per
``window_seconds`` per client IP. In-process and per-machine, which is enough for
a single small Fly machine; it is not a distributed limiter.

The clock is injected so the window logic is unit-testable without sleeping.
"""

from __future__ import annotations

import os
import time
from collections import deque
from typing import Callable, Deque

RATE_LIMIT_ENV = "QUORUM_RATE_LIMIT_PER_MIN"
DEFAULT_LIMIT_PER_MIN = 30


class RateLimiter:
    """Fixed-window per-key limiter. ``allow(key)`` returns False when over limit."""

    def __init__(
        self,
        limit: int = DEFAULT_LIMIT_PER_MIN,
        window_seconds: float = 60.0,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self._clock = clock
        self._hits: dict[str, Deque[float]] = {}

    @classmethod
    def from_env(cls) -> "RateLimiter":
        raw = os.environ.get(RATE_LIMIT_ENV)
        limit = int(raw) if raw not in (None, "") else DEFAULT_LIMIT_PER_MIN
        return cls(limit=limit)

    def allow(self, key: str) -> bool:
        """Record a request for ``key`` and report whether it is within the window."""
        now = self._clock()
        window = self._hits.setdefault(key, deque())
        cutoff = now - self.window_seconds
        while window and window[0] <= cutoff:
            window.popleft()
        if len(window) >= self.limit:
            return False
        window.append(now)
        return True

    def reset(self) -> None:
        """Drop all recorded hits (used by tests)."""
        self._hits.clear()
