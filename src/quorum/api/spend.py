"""Durable cumulative spend ledger for the live /answer path.

The demo budget has to survive a process restart, so the running USD total is
persisted in Postgres rather than held in a per-process accumulator. Each live
generation request appends one row with its actual measured cost; the cap check
reads ``SUM(cost_usd)`` before a request and refuses to start a live call that
would push the total past ``QUORUM_SPEND_CAP_USD``. A restart re-reads the table,
so the budget is not reset by a redeploy or a crash.

The ledger has its own declarative ``Base`` (not the corpus ``Base``, which
carries a pgvector column) so it can be created and unit-tested on in-memory
SQLite with no Postgres and no live call. The deploy creates the same table via
the Alembic migration.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, Float, Integer, String, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class SpendBase(DeclarativeBase):
    pass


class LiveSpend(SpendBase):
    """One recorded live-generation request and the USD it actually cost."""

    __tablename__ = "live_spend"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    question_key: Mapped[str] = mapped_column(String(128))
    cost_usd: Mapped[float] = mapped_column(Float)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime)


@dataclass(frozen=True)
class BudgetState:
    """A read of the durable budget at one moment.

    ``live_allowed`` is the gate the endpoint checks before a live call: True only
    when the cap is set and the projected worst-case next call still fits under it.
    With no cap configured the budget is unbounded and ``live_allowed`` is True.
    """

    spend_cap_usd: Optional[float]
    total_spent_usd: float
    projected_call_usd: float

    @property
    def remaining_usd(self) -> Optional[float]:
        if self.spend_cap_usd is None:
            return None
        return self.spend_cap_usd - self.total_spent_usd

    @property
    def live_allowed(self) -> bool:
        if self.spend_cap_usd is None:
            return True
        return (self.total_spent_usd + self.projected_call_usd) <= self.spend_cap_usd


def total_spend_usd(session: Session) -> float:
    """Durable running total of recorded live spend (0.0 on an empty ledger)."""
    stmt = select(func.coalesce(func.sum(LiveSpend.cost_usd), 0.0))
    return float(session.execute(stmt).scalar_one())


def budget_state(
    session: Session, *, spend_cap_usd: Optional[float], projected_call_usd: float
) -> BudgetState:
    """Read the durable total and build the cap decision for one prospective call."""
    return BudgetState(
        spend_cap_usd=spend_cap_usd,
        total_spent_usd=total_spend_usd(session),
        projected_call_usd=projected_call_usd,
    )


def record_live_spend(
    session: Session,
    *,
    question_key: str,
    cost_usd: float,
    input_tokens: int = 0,
    output_tokens: int = 0,
    now: Optional[datetime] = None,
) -> None:
    """Append one live call's actual cost to the durable ledger and commit.

    Recording the real cost (not the worst-case projection) keeps the running
    total accurate; the projection is only used by the pre-call cap check.
    """
    session.add(
        LiveSpend(
            question_key=question_key,
            cost_usd=cost_usd,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            created_at=now or datetime.now(timezone.utc),
        )
    )
    session.commit()
