"""Quorum API: /healthz diagnostics and the live/replay /answer endpoint.

/answer serves a gold question from the committed artifact (replay, free) and
runs the live pipeline for a novel question, guarded by a per-IP rate limit, a
durable cumulative spend cap, and the per-call max_tokens ceiling. The endpoint
never 500s when the API key is absent or the budget is spent: it falls back to
replay for gold questions and a graceful unavailable shape for novel ones.

Configuration is read from the environment at request time (the key presence, the
spend cap, the database url), so the same image serves local dev, CI test paths
(no key, no DB), and the Fly deployment.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ..llm.client import API_KEY_ENV, SPEND_CAP_ENV
from . import answer as answer_mod
from . import spend
from .ratelimit import RateLimiter

# Worst-case projected cost of one generation call at the default ceiling, used to
# decide whether the live path has enough remaining budget to bother offering.
from ..llm.client import RATES  # noqa: E402

DEFAULT_MODEL = answer_mod.GENERATION_MODEL


def _spend_cap_usd() -> Optional[float]:
    raw = os.environ.get(SPEND_CAP_ENV)
    return float(raw) if raw not in (None, "") else None


def _api_key_present() -> bool:
    return bool(os.environ.get(API_KEY_ENV))


def _projected_call_usd() -> float:
    return answer_mod.DEFAULT_MAX_TOKENS * RATES[DEFAULT_MODEL]["output_usd_per_token"]


_rate_limiter = RateLimiter.from_env()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(title="Quorum", lifespan=lifespan)


# --- schemas --------------------------------------------------------------


class AnswerRequest(BaseModel):
    question: str = Field(min_length=1)


class AssertionOut(BaseModel):
    text: str
    source_ids: list[str]


class AnswerResponse(BaseModel):
    question: str
    source: str  # replay | live | unavailable
    abstained: bool
    confidence: Optional[float] = None
    assertions: list[AssertionOut] = Field(default_factory=list)
    abstain_reason: Optional[str] = None
    detail: Optional[str] = None
    model: Optional[str] = None
    prompt_version: Optional[str] = None


# --- /healthz -------------------------------------------------------------


def _db_diagnostics() -> tuple[bool, Optional[float]]:
    """(db_reachable, durable_total_spent_usd). total is None when DB is down."""
    from sqlalchemy import text
    from sqlalchemy.exc import SQLAlchemyError

    try:
        with answer_mod.default_session_factory() as session:
            session.execute(text("SELECT 1"))
            return True, spend.total_spend_usd(session)
    except SQLAlchemyError:
        return False, None


@app.get("/healthz")
def healthz() -> dict[str, object]:
    """Liveness plus live-path diagnostics: db, budget, and live-enabled state."""
    db_ok, total = _db_diagnostics()
    cap = _spend_cap_usd()
    key_ok = _api_key_present()
    remaining = None if (cap is None or total is None) else cap - total
    budget_ok = remaining is None or remaining > _projected_call_usd()
    live_enabled = key_ok and db_ok and budget_ok
    return {
        "status": "ok",
        "db": db_ok,
        "api_key": key_ok,
        "live_enabled": live_enabled,
        "spend_cap_usd": cap,
        "spend_total_usd": total,
        "remaining_budget_usd": remaining,
    }


# --- /answer --------------------------------------------------------------


def _to_response(question: str, outcome: answer_mod.AnswerOutcome) -> AnswerResponse:
    ans = outcome.answer
    if ans is None:
        return AnswerResponse(
            question=question, source=outcome.source, abstained=True, detail=outcome.detail
        )
    return AnswerResponse(
        question=question,
        source=outcome.source,
        abstained=ans.abstained,
        confidence=ans.confidence,
        assertions=[AssertionOut(text=a.text, source_ids=a.source_ids) for a in ans.assertions],
        abstain_reason=ans.abstain_reason,
        detail=outcome.detail,
        model=ans.model,
        prompt_version=ans.prompt_version,
    )


@app.post("/answer", response_model=AnswerResponse)
def answer(req: AnswerRequest, request: Request):
    client_ip = request.client.host if request.client else "unknown"
    if not _rate_limiter.allow(client_ip):
        return JSONResponse(
            status_code=429,
            content={"detail": "rate limit exceeded; slow down and retry"},
        )

    outcome = answer_mod.serve_answer(
        req.question,
        api_key_present=_api_key_present(),
        session_factory=answer_mod.default_session_factory,
        spend_cap_usd=_spend_cap_usd(),
    )
    return _to_response(req.question, outcome)
