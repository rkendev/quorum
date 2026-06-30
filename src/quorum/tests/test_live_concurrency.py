"""Phase 6a live-path concurrency + spend tests. No API key, no live DB.

Covers the bounded-concurrency wrapper (limit honored, results ordered, errors
propagate), the live pair-cap cut + deterministic pair selection, and the spend
pre-check widened so a concurrent wave cannot overshoot the durable cap.
"""

from __future__ import annotations

import threading
import time

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from quorum.api import answer as answer_mod
from quorum.api import spend
from quorum.api.concurrency import run_bounded
from quorum.api.spend import SpendBase

NOVEL_Q = "What is the cheapest way to store hydrogen for seasonal grid balancing?"


# --- bounded-concurrency wrapper ------------------------------------------


def test_run_bounded_honors_limit_and_preserves_order():
    limit = 3
    n = 12
    lock = threading.Lock()
    state = {"active": 0, "peak": 0}

    def make(i):
        def thunk():
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            time.sleep(0.02)  # hold the slot so overlap is observable
            with lock:
                state["active"] -= 1
            return i * 10

        return thunk

    results = run_bounded([make(i) for i in range(n)], limit=limit)
    assert results == [i * 10 for i in range(n)]  # keyed/ordered by input index
    assert state["peak"] <= limit  # never more than the limit in flight
    assert state["peak"] >= 2  # concurrency actually happened


def test_run_bounded_empty_and_bad_limit():
    assert run_bounded([], limit=4) == []
    with pytest.raises(ValueError):
        run_bounded([lambda: 1], limit=0)


def test_run_bounded_propagates_first_exception():
    def boom():
        raise ValueError("task failed")

    with pytest.raises(ValueError):
        run_bounded([lambda: 1, boom, lambda: 3], limit=2)


def test_client_replay_calls_all_recorded_under_concurrency():
    # The shared-client accumulator must not lose appends when the live path fans
    # out concurrent calls. Replay mode keeps cost at 0, so this isolates the lock
    # on the call log from any network spend.
    from quorum.llm.client import LLMClient

    store = {f"k{i}": {"claims": []} for i in range(64)}
    client = LLMClient(replay=store)
    tool = {"name": "emit_claims"}
    thunks = [
        (
            lambda i=i: client.complete_tool(
                system="s", user="u", tool=tool, cache_key=f"k{i}", kind="extract"
            )
        )
        for i in range(64)
    ]
    run_bounded(thunks, limit=8)
    assert len(client.calls) == 64


# --- live pair cap + deterministic ordering -------------------------------


def test_live_constants_phase6a():
    assert answer_mod.LIVE_MAX_PAIRS == 24
    assert answer_mod.LIVE_CONCURRENCY == 8


class _RecordingClient:
    """Stub LLMClient: returns fixed shapes, records (kind, cache_key) per call."""

    prompt_version = "reason-v1"

    def __init__(self):
        self.cumulative_cost_usd = 0.0
        self.calls = []
        self._lock = threading.Lock()

    def complete_tool(self, *, system, user, tool, cache_key, kind):
        with self._lock:
            self.calls.append((kind, cache_key))
        if kind == "extract":
            return {
                "claims": [
                    {"claim_text": f"{cache_key}-c{i}", "polarity": "affirms"} for i in range(3)
                ]
            }
        return {"verdict": "unrelated"}


def test_live_answer_caps_pairs_and_is_deterministic(monkeypatch):
    from quorum.reasoning import corpus
    from quorum.retrieval import pipeline

    source_ids = [f"src{i}" for i in range(8)]
    monkeypatch.setattr(pipeline, "retrieve", lambda *a, **k: list(source_ids))
    monkeypatch.setattr(pipeline, "dedup_source_ids", lambda r: list(r))
    monkeypatch.setattr(corpus, "load_doc_texts", lambda: {s: f"text-{s}" for s in source_ids})
    # Avoid the generation call: stub synthesis so this test only exercises the
    # parallel extract/detect fan-out and the pair cap.
    monkeypatch.setattr(
        answer_mod,
        "synthesize_answer",
        lambda question, qk, claims, verdicts, *, client, mode: answer_mod.Answer(
            question_key=qk,
            question=question,
            mode=mode,
            abstained=False,
            confidence=0.5,
            assertions=[answer_mod.Assertion("grounded", [claims[0].source_id])],
        ),
    )

    def run():
        client = _RecordingClient()
        answer_mod.live_answer(NOVEL_Q, client=client, session=object())
        return [ck for kind, ck in client.calls if kind == "detect"]

    detects_1 = run()
    detects_2 = run()
    assert len(detects_1) == answer_mod.LIVE_MAX_PAIRS == 24  # capped
    assert detects_1 == detects_2  # deterministic pair selection/order


# --- widened spend pre-check (stubbed totals, no real call) ---------------


def _sqlite_factory(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'spend.db'}", future=True)
    SpendBase.metadata.create_all(engine)
    maker = sessionmaker(bind=engine, future=True)

    class _Factory:
        def __call__(self):
            return _Ctx(maker())

    class _Ctx:
        def __init__(self, session):
            self.session = session

        def __enter__(self):
            return self.session

        def __exit__(self, *exc):
            self.session.close()

    return _Factory(), maker


class _StubClient:
    def __init__(self, cap):
        self.spend_cap_usd = cap
        self.cumulative_cost_usd = 0.0
        self.calls: list = []

    def worst_case_next_cost_usd(self) -> float:
        return 0.03


def _per_call():
    from quorum.generate.answer import GENERATION_MODEL

    return answer_mod.worst_case_call_usd(GENERATION_MODEL, answer_mod.DEFAULT_MAX_TOKENS)


def test_precheck_refuses_when_only_a_partial_wave_fits(tmp_path, monkeypatch):
    # Budget leaves room for some calls but not a full LIVE_CONCURRENCY wave: the
    # widened pre-check must refuse to launch, even though the old single-call
    # check would have allowed it.
    per_call = _per_call()
    cap = 5.0
    remaining = per_call * (answer_mod.LIVE_CONCURRENCY - 1)  # < a full wave
    seed = cap - remaining
    assert seed + per_call <= cap  # old single-call check would have allowed
    assert seed + answer_mod.LIVE_CONCURRENCY * per_call > cap  # full wave does not fit

    factory, maker = _sqlite_factory(tmp_path)
    with maker() as s:
        spend.record_live_spend(s, question_key="seed", cost_usd=seed)

    def _boom(*a, **k):
        raise AssertionError("a wave launched despite insufficient budget for a full wave")

    monkeypatch.setattr(answer_mod, "live_answer", _boom)
    outcome = answer_mod.serve_answer(
        NOVEL_Q,
        api_key_present=True,
        session_factory=factory,
        spend_cap_usd=cap,
        client_factory=_StubClient,
    )
    assert outcome.source == "unavailable"
    assert "demo budget reached" in outcome.detail


def test_per_request_cap_reserves_the_inflight_wave(tmp_path, monkeypatch):
    # The fix: the per-request client cap is the remaining durable budget held back
    # by (LIVE_CONCURRENCY - 1) worst-case calls, so a raced in-flight wave cannot
    # push the request's actual spend past the remaining budget.
    per_call = _per_call()
    cap = 5.0
    seed = cap - 2.0  # remaining = 2.0, comfortably above a full wave
    factory, maker = _sqlite_factory(tmp_path)
    with maker() as s:
        spend.record_live_spend(s, question_key="seed", cost_usd=seed)

    captured = {}

    def _factory(cap_arg):
        captured["cap"] = cap_arg
        return _StubClient(cap_arg)

    def _fake_live(question, *, client, session, **kw):
        client.cumulative_cost_usd = 0.04
        return answer_mod.Answer(
            question_key="live:q",
            question=question,
            mode="end_to_end",
            abstained=False,
            confidence=0.5,
            assertions=[answer_mod.Assertion("grounded", ["openalex:W1"])],
        )

    monkeypatch.setattr(answer_mod, "live_answer", _fake_live)
    answer_mod.serve_answer(
        NOVEL_Q,
        api_key_present=True,
        session_factory=factory,
        spend_cap_usd=cap,
        client_factory=_factory,
    )
    remaining = cap - seed
    expected = remaining - (answer_mod.LIVE_CONCURRENCY - 1) * per_call
    assert abs(captured["cap"] - expected) < 1e-9
    assert captured["cap"] >= per_call - 1e-12  # widened pre-check keeps it positive


def _install_fake_transport(client, *, cost_tokens):
    """Give a live-mode client a fake SDK transport: fixed output usage, no input."""

    class _Block:
        type = "tool_use"
        name = "emit_verdict"
        input = {"verdict": "unrelated"}

    class _Resp:
        content = [_Block()]
        usage = type("U", (), {"input_tokens": 0, "output_tokens": cost_tokens})()

    class _Msgs:
        def create(self, **kw):
            time.sleep(0.01)  # hold the slot so the wave overlaps and races _check_cap
            return _Resp()

    client._client = type("C", (), {"messages": _Msgs()})()


def test_client_cap_overshoot_is_bounded_by_one_inflight_wave():
    # The per-call backstop is raced by at most LIVE_CONCURRENCY concurrent calls,
    # so a shared client can overshoot its own cap by at most
    # (LIVE_CONCURRENCY - 1) worst-case calls. That is exactly the amount
    # serve_answer reserves, so the two together keep the durable total within cap.
    from quorum.llm.client import DEFAULT_MODEL, RATES, LLMClient, SpendCapExceeded

    n = answer_mod.LIVE_CONCURRENCY
    max_tokens = 100
    worst = max_tokens * RATES[DEFAULT_MODEL]["output_usd_per_token"]
    cap = 5 * worst
    client = LLMClient(model=DEFAULT_MODEL, max_tokens=max_tokens, spend_cap_usd=cap, api_key="x")
    _install_fake_transport(client, cost_tokens=max_tokens)
    tool = {"name": "emit_verdict"}

    def call():
        try:
            client.complete_tool(system="s", user="u", tool=tool, cache_key="k", kind="detect")
        except SpendCapExceeded:
            pass

    run_bounded([call for _ in range(n * 5)], limit=n)
    assert client.cumulative_cost_usd > cap - worst  # it spent up to near the cap
    assert client.cumulative_cost_usd <= cap + (n - 1) * worst + 1e-9  # overshoot bounded


def test_precheck_allows_full_wave_and_records_actual_spend(tmp_path, monkeypatch):
    per_call = _per_call()
    cap = 5.0
    seed = cap - answer_mod.LIVE_CONCURRENCY * per_call - 0.01  # full wave fits
    factory, maker = _sqlite_factory(tmp_path)
    with maker() as s:
        spend.record_live_spend(s, question_key="seed", cost_usd=seed)

    def _fake_live(question, *, client, session, **kw):
        client.cumulative_cost_usd = 0.04  # actual spend on the calls that ran
        return answer_mod.Answer(
            question_key="live:q",
            question=question,
            mode="end_to_end",
            abstained=False,
            confidence=0.5,
            assertions=[answer_mod.Assertion("grounded", ["openalex:W3003344051"])],
        )

    monkeypatch.setattr(answer_mod, "live_answer", _fake_live)
    outcome = answer_mod.serve_answer(
        NOVEL_Q,
        api_key_present=True,
        session_factory=factory,
        spend_cap_usd=cap,
        client_factory=_StubClient,
    )
    assert outcome.source == "live"
    with maker() as s:
        assert abs(spend.total_spend_usd(s) - (seed + 0.04)) < 1e-9
