"""Pinned Claude client with per-call cost capture and a hard spend cap.

This is the first code in Quorum that calls the Anthropic API, so cost
discipline is built into the client itself rather than bolted on at the call
sites:

- The model is pinned to ``claude-sonnet-4-6`` at temperature 0 with forced
  tool-use output, so every call is structured and as reproducible as the API
  allows.
- Each call records input/output tokens and a USD cost from a per-token rate
  table. A running accumulator tracks cumulative spend.
- ``max_tokens`` is a hard per-call ceiling, so each call's worst-case output
  cost is bounded in advance. The token-budget ceiling is the reliable floor;
  the dollar cap rides on the rate table, which is marked volatile.
- Before each call the spend guard checks ``cumulative + worst_case_next``
  against ``QUORUM_SPEND_CAP_USD`` and raises rather than overrun it.
- Replay mode loads committed tool outputs keyed by input, so scoring and
  offline tests need no API key and make no network call. The SDK validates the
  api_key at construction, so replay clients are built with a dummy key.

The rate table is the one number that makes both the reported cost and the
dollar cap trustworthy, so it is marked volatile and must be checked against
live Anthropic pricing before a figure is trusted.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

# Model + prompt version are recorded into data/reasoning_outputs.json so a
# future prompt or model change makes the committed fixtures detectably stale.
DEFAULT_MODEL = "claude-sonnet-4-6"
PROMPT_VERSION = "reason-v1"

# Per-token USD rates. [volatile: 2026-06-27, verify rates]
# Claude Sonnet 4.6 list price: $3.00 / 1M input, $15.00 / 1M output, confirmed
# against Anthropic's published model pricing on 2026-06-29. A wrong rate here
# makes both the spend cap and the reported cost wrong, so verify before trust.
RATES: dict[str, dict[str, float]] = {
    "claude-sonnet-4-6": {
        "input_usd_per_token": 3.00 / 1_000_000,
        "output_usd_per_token": 15.00 / 1_000_000,
    },
    "claude-opus-4-8": {
        # Recorded so the probe can report an Opus-vs-Sonnet cost delta; the pin
        # stays on Sonnet unless that delta plus recall justifies a flip.
        "input_usd_per_token": 5.00 / 1_000_000,
        "output_usd_per_token": 25.00 / 1_000_000,
    },
    "claude-haiku-4-5": {
        # The v1.2 faithfulness judge pin, a deliberately cheaper tier than the
        # Sonnet pipeline. List price $1.00 / 1M input, $5.00 / 1M output.
        # [volatile: 2026-07-03, verify rates] confirmed against the claude-api
        # pricing reference (cached 2026-06-24). A wrong rate makes both the
        # judge spend cap and the probe projection wrong, so verify before trust.
        "input_usd_per_token": 1.00 / 1_000_000,
        "output_usd_per_token": 5.00 / 1_000_000,
    },
}

SPEND_CAP_ENV = "QUORUM_SPEND_CAP_USD"
API_KEY_ENV = "ANTHROPIC_API_KEY"

# Sonnet 4.6 (the build pin) takes temperature=0 for determinism. The Opus 4.7+
# and Fable families removed the sampling parameters and 400 if `temperature` is
# sent, so it is omitted for them. This keeps the documented one-line pin flip
# (Sonnet -> Opus) actually runnable.
NO_TEMPERATURE_MODELS = frozenset(
    {"claude-opus-4-8", "claude-opus-4-7", "claude-fable-5", "claude-mythos-5"}
)

# Transient API failures (overload, 5xx, connection drops) are retried with
# backoff so a single hiccup partway through ~150 sequential calls does not lose
# the whole run. The spend guard runs once before the attempts, so retries never
# bypass the cap.
SDK_MAX_RETRIES = 8


class SpendCapExceeded(RuntimeError):
    """Raised when a call would push cumulative spend past the cap."""


def call_cost_usd(input_tokens: int, output_tokens: int, model: str = DEFAULT_MODEL) -> float:
    """USD cost of one call from the volatile rate table."""
    rate = RATES[model]
    return input_tokens * rate["input_usd_per_token"] + output_tokens * rate["output_usd_per_token"]


def parse_tool_use(content_blocks: list[Any], tool_name: str) -> dict[str, Any]:
    """Return the ``input`` of the first ``tool_use`` block for ``tool_name``.

    Operates on a list of content blocks shaped like the Anthropic SDK response
    (each block exposes ``.type``, ``.name``, ``.input``). Kept separate from
    the network path so it can be unit-tested against a hand-written response.
    """
    for block in content_blocks:
        if getattr(block, "type", None) == "tool_use" and getattr(block, "name", None) == tool_name:
            return dict(block.input)
    raise ValueError(f"no tool_use block named {tool_name!r} in response")


@dataclass
class ToolCall:
    """One recorded call: its cache key, token usage, and computed cost."""

    kind: str
    cache_key: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    replayed: bool


@dataclass
class LLMClient:
    """Pinned, cost-capped, replayable wrapper over the Anthropic Messages API.

    Live mode requires ANTHROPIC_API_KEY. Replay mode takes a ``replay`` map of
    ``cache_key -> tool-input dict`` and never touches the network or the key.
    """

    model: str = DEFAULT_MODEL
    max_tokens: int = 1024
    temperature: float = 0.0
    spend_cap_usd: Optional[float] = None
    replay: Optional[dict[str, dict[str, Any]]] = None
    prompt_version: str = PROMPT_VERSION
    api_key: Optional[str] = None

    cumulative_cost_usd: float = field(default=0.0, init=False)
    calls: list[ToolCall] = field(default_factory=list, init=False)
    _client: Any = field(default=None, init=False, repr=False)
    # Guards the spend accumulator and the call log so the live path can fan out
    # concurrent calls on one shared client without losing or double-counting
    # cost. The SDK call itself runs outside the lock so calls stay parallel.
    _lock: Any = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.spend_cap_usd is None:
            cap = os.environ.get(SPEND_CAP_ENV)
            self.spend_cap_usd = float(cap) if cap is not None and cap != "" else None
        if self.replay is None:
            self._client = self._build_client()

    def _build_client(self) -> Any:
        import anthropic

        # The SDK validates the key at construction. In replay we never reach
        # here; live mode reads ANTHROPIC_API_KEY (Fly secret / gitignored .env).
        key = self.api_key or os.environ.get(API_KEY_ENV)
        if not key:
            raise RuntimeError(
                f"{API_KEY_ENV} is not set; live calls need a key (use replay mode for scoring)"
            )
        # max_retries lets the SDK ride out 429/5xx/overloaded with backoff.
        return anthropic.Anthropic(api_key=key, max_retries=SDK_MAX_RETRIES)

    @property
    def is_replay(self) -> bool:
        return self.replay is not None

    def worst_case_next_cost_usd(self) -> float:
        """Output cost ceiling of the next call, bounded by ``max_tokens``.

        Input size is not known before the call, so the guarantee that holds in
        advance is the output bound. This is the reliable floor the dollar cap
        rides on; the token ceiling itself is enforced by the API.
        """
        return self.max_tokens * RATES[self.model]["output_usd_per_token"]

    def _check_cap(self) -> None:
        if self.spend_cap_usd is None:
            return
        projected = self.cumulative_cost_usd + self.worst_case_next_cost_usd()
        if projected > self.spend_cap_usd:
            raise SpendCapExceeded(
                f"next call worst-case would reach ${projected:.4f}, "
                f"over cap ${self.spend_cap_usd:.4f} "
                f"(spent ${self.cumulative_cost_usd:.4f} over {len(self.calls)} calls)"
            )

    def complete_tool(
        self,
        *,
        system: str,
        user: str,
        tool: dict[str, Any],
        cache_key: str,
        kind: str,
    ) -> dict[str, Any]:
        """Force one tool call and return its parsed ``input`` dict.

        In replay mode the result is read from the committed store by
        ``cache_key`` with no API call. In live mode the spend guard runs first,
        then the call is made, parsed, and its cost accumulated.
        """
        tool_name = tool["name"]
        if self.replay is not None:
            if cache_key not in self.replay:
                raise KeyError(f"replay store has no entry for {cache_key!r}")
            stored = self.replay[cache_key]
            with self._lock:
                self.calls.append(ToolCall(kind, cache_key, 0, 0, 0.0, replayed=True))
            return dict(stored)

        with self._lock:
            self._check_cap()
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            tools=[tool],
            tool_choice={"type": "tool", "name": tool_name},
            messages=[{"role": "user", "content": user}],
        )
        if self.model not in NO_TEMPERATURE_MODELS:
            kwargs["temperature"] = self.temperature
        response = self._client.messages.create(**kwargs)
        parsed = parse_tool_use(response.content, tool_name)
        usage = response.usage
        cost = call_cost_usd(usage.input_tokens, usage.output_tokens, self.model)
        with self._lock:
            self.cumulative_cost_usd += cost
            self.calls.append(
                ToolCall(
                    kind, cache_key, usage.input_tokens, usage.output_tokens, cost, replayed=False
                )
            )
        return parsed

    def cost_summary(self) -> dict[str, Any]:
        """Token + USD totals and a per-call average for reporting."""
        live = [c for c in self.calls if not c.replayed]
        n = len(live)
        return {
            "model": self.model,
            "prompt_version": self.prompt_version,
            "calls": len(self.calls),
            "live_calls": n,
            "input_tokens": sum(c.input_tokens for c in live),
            "output_tokens": sum(c.output_tokens for c in live),
            "total_cost_usd": round(self.cumulative_cost_usd, 6),
            "mean_cost_per_call_usd": round(self.cumulative_cost_usd / n, 6) if n else 0.0,
            "spend_cap_usd": self.spend_cap_usd,
        }


def load_replay_store(outputs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Build a ``cache_key -> tool-input`` map from a reasoning_outputs artifact.

    Keys mirror the cache keys the extract/detect modules compute, so the
    committed artifact doubles as the offline replay store (no API needed).
    """
    store: dict[str, dict[str, Any]] = {}
    for ext in outputs.get("extractions", []):
        store[ext["cache_key"]] = {"claims": ext["claims"]}
    for det in outputs.get("detections", []):
        store[det["cache_key"]] = {"verdict": det["verdict"]}
    return store


def load_outputs(path: str) -> dict[str, Any]:
    """Read a reasoning_outputs.json artifact."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
