"""Phase 5b /answer contract tests. No API key, no live DB.

Covers the key-absent contract (gold replays, novel returns the graceful
unavailable shape, neither 500s), the live-path orchestration with stubbed
dependencies (no real model call), the durable spend-cap guard, the rate limit,
and the live abstention shape.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from quorum.api import answer as answer_mod
from quorum.api import app as app_mod
from quorum.api import spend
from quorum.api.spend import SpendBase
from quorum.llm.client import API_KEY_ENV

# Gold questions, taken from the committed artifact (data/generation_outputs.json).
GOLD_ABSTAIN_Q = "Does a carbon tax measurably reduce emissions?"
GOLD_ANSWER_Q = "Is carbon capture and storage cost-effective at scale?"
NOVEL_Q = "What is the cheapest way to store hydrogen for seasonal grid balancing?"


@pytest.fixture
def client(monkeypatch):
    # No API key in this process: the live path must be unavailable for novel
    # questions and gold questions must still replay.
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    app_mod._rate_limiter.reset()
    app_mod._rate_limiter.limit = 1000  # high, so contract tests are not rate-limited
    return TestClient(app_mod.app)


# --- key-absent contract --------------------------------------------------


def test_gold_abstain_question_replays_without_key(client):
    r = client.post("/answer", json={"question": GOLD_ABSTAIN_Q})
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "replay"
    assert body["abstained"] is True
    assert body["assertions"] == []


def test_gold_answered_question_replays_with_citations(client):
    r = client.post("/answer", json={"question": GOLD_ANSWER_Q})
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "replay"
    assert body["abstained"] is False
    assert len(body["assertions"]) > 0
    for a in body["assertions"]:
        assert a["source_ids"]  # every replayed assertion is cited


def test_novel_question_unavailable_without_key_no_500(client):
    r = client.post("/answer", json={"question": NOVEL_Q})
    assert r.status_code == 200  # graceful, not a 500
    body = r.json()
    assert body["source"] == "unavailable"
    assert body["abstained"] is True
    assert "no API key" in body["detail"]
    assert body["assertions"] == []


def test_replay_is_case_and_whitespace_insensitive(client):
    r = client.post("/answer", json={"question": f"  {GOLD_ANSWER_Q.upper()}  "})
    assert r.status_code == 200
    assert r.json()["source"] == "replay"


# --- rate limit -----------------------------------------------------------


def test_rate_limit_triggers_after_n_requests(monkeypatch):
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    app_mod._rate_limiter.reset()
    app_mod._rate_limiter.limit = 2
    c = TestClient(app_mod.app)
    assert c.post("/answer", json={"question": GOLD_ANSWER_Q}).status_code == 200
    assert c.post("/answer", json={"question": GOLD_ANSWER_Q}).status_code == 200
    blocked = c.post("/answer", json={"question": GOLD_ANSWER_Q})
    assert blocked.status_code == 429
    app_mod._rate_limiter.reset()
    app_mod._rate_limiter.limit = 1000


# --- durable spend-cap guard (stubbed total, no real call) ----------------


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
    """Stands in for LLMClient; explodes if the live pipeline is ever entered."""

    def __init__(self, cap):
        self.spend_cap_usd = cap
        self.cumulative_cost_usd = 0.0
        self.calls: list = []

    def worst_case_next_cost_usd(self) -> float:
        return 0.03


def test_spend_cap_at_limit_disables_live_path(tmp_path, monkeypatch):
    factory, maker = _sqlite_factory(tmp_path)
    with maker() as s:
        spend.record_live_spend(s, question_key="seed", cost_usd=5.0)

    # If the live pipeline ran it would call this; the cap must stop us first.
    def _boom(*a, **k):
        raise AssertionError("live pipeline ran despite the cap being reached")

    monkeypatch.setattr(answer_mod, "live_answer", _boom)

    outcome = answer_mod.serve_answer(
        NOVEL_Q,
        api_key_present=True,
        session_factory=factory,
        spend_cap_usd=5.0,
        client_factory=_StubClient,
    )
    assert outcome.source == "unavailable"
    assert "demo budget reached" in outcome.detail


def test_live_pipeline_error_degrades_without_500_and_records_spend(tmp_path, monkeypatch):
    # An unexpected mid-pipeline failure (e.g. model overload after retries, or a
    # truncated tool response) must not 500 and must not lose already-incurred
    # spend: the durable ledger records it and the endpoint degrades gracefully.
    factory, maker = _sqlite_factory(tmp_path)

    def _kaboom(question, *, client, session, **kw):
        client.cumulative_cost_usd = 0.02  # spent on an extract/detect call already
        raise ValueError("model overloaded after the SDK retries")

    monkeypatch.setattr(answer_mod, "live_answer", _kaboom)

    outcome = answer_mod.serve_answer(
        NOVEL_Q,
        api_key_present=True,
        session_factory=factory,
        spend_cap_usd=5.0,
        client_factory=_StubClient,
    )
    assert outcome.source == "unavailable"
    assert "errored" in outcome.detail
    with maker() as s:
        assert abs(spend.total_spend_usd(s) - 0.02) < 1e-9


def test_live_cap_exceeded_midcall_reports_budget_and_records(tmp_path, monkeypatch):
    # A cap hit partway through reports the budget reason (not a grounding
    # abstention) and still persists the spend already incurred.
    from quorum.llm.client import SpendCapExceeded

    factory, maker = _sqlite_factory(tmp_path)

    def _cap(question, *, client, session, **kw):
        client.cumulative_cost_usd = 0.015
        raise SpendCapExceeded("next call would breach the cap")

    monkeypatch.setattr(answer_mod, "live_answer", _cap)

    outcome = answer_mod.serve_answer(
        NOVEL_Q,
        api_key_present=True,
        session_factory=factory,
        spend_cap_usd=5.0,
        client_factory=_StubClient,
    )
    assert outcome.source == "unavailable"
    assert "demo budget reached" in outcome.detail
    with maker() as s:
        assert abs(spend.total_spend_usd(s) - 0.015) < 1e-9


def test_live_path_records_spend_when_budget_available(tmp_path, monkeypatch):
    factory, maker = _sqlite_factory(tmp_path)

    def _fake_live(question, *, client, session, **kw):
        client.cumulative_cost_usd = 0.04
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
        spend_cap_usd=5.0,
        client_factory=_StubClient,
    )
    assert outcome.source == "live"
    assert outcome.answer is not None and not outcome.answer.abstained
    with maker() as s:
        assert abs(spend.total_spend_usd(s) - 0.04) < 1e-9


# --- live abstention shape (no fabricated answer) -------------------------


def test_live_answer_abstains_on_empty_retrieval(monkeypatch):
    from quorum.reasoning import corpus
    from quorum.retrieval import pipeline

    monkeypatch.setattr(pipeline, "retrieve", lambda *a, **k: [])
    monkeypatch.setattr(corpus, "load_doc_texts", lambda: {})

    ans = answer_mod.live_answer(NOVEL_Q, client=_StubClient(None), session=object())
    assert ans.abstained is True
    assert "insufficient grounded evidence" in ans.abstain_reason
    assert ans.assertions == []
