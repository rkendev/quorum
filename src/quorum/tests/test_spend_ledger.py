"""Durable spend ledger: total, cap decision, and survival across a restart.

Runs on an on-disk SQLite database so a brand-new engine (the 'restart') re-reads
the same rows. No Postgres, no API.
"""

from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from quorum.api import spend
from quorum.api.spend import SpendBase


def _maker(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'spend.db'}", future=True)
    SpendBase.metadata.create_all(engine)
    return sessionmaker(bind=engine, future=True)


def test_empty_total_is_zero(tmp_path):
    with _maker(tmp_path)() as s:
        assert spend.total_spend_usd(s) == 0.0


def test_record_accumulates_total(tmp_path):
    maker = _maker(tmp_path)
    with maker() as s:
        spend.record_live_spend(s, question_key="a", cost_usd=0.02)
        spend.record_live_spend(
            s, question_key="b", cost_usd=0.03, input_tokens=10, output_tokens=5
        )
        assert abs(spend.total_spend_usd(s) - 0.05) < 1e-9


def test_durable_total_survives_simulated_restart(tmp_path):
    maker = _maker(tmp_path)
    with maker() as s:
        spend.record_live_spend(s, question_key="a", cost_usd=0.02)
        spend.record_live_spend(s, question_key="b", cost_usd=0.03)

    # Simulated restart: a fresh engine + sessionmaker against the same file. The
    # budget is read back from the table, not from any in-process accumulator.
    restart = sessionmaker(
        bind=create_engine(f"sqlite:///{tmp_path / 'spend.db'}", future=True), future=True
    )
    with restart() as s:
        assert abs(spend.total_spend_usd(s) - 0.05) < 1e-9


def test_cap_reached_disables_live(tmp_path):
    maker = _maker(tmp_path)
    with maker() as s:
        spend.record_live_spend(s, question_key="a", cost_usd=4.99)
        state = spend.budget_state(s, spend_cap_usd=5.0, projected_call_usd=0.03)
        assert state.live_allowed is False
        assert state.remaining_usd < 0.03
        # A tiny projected call still fits under the cap.
        ok = spend.budget_state(s, spend_cap_usd=5.0, projected_call_usd=0.005)
        assert ok.live_allowed is True


def test_no_cap_is_unbounded(tmp_path):
    with _maker(tmp_path)() as s:
        spend.record_live_spend(s, question_key="a", cost_usd=100.0)
        state = spend.budget_state(s, spend_cap_usd=None, projected_call_usd=0.03)
        assert state.live_allowed is True
        assert state.remaining_usd is None
