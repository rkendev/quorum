"""The /answer service: gold replay (free) or the live pipeline (capped).

For a gold question the committed answer in data/generation_outputs.json is served
verbatim (``source: replay``): no API key, no database, no spend. For a novel
question the full pipeline runs live (``source: live``): embed the query, hybrid
retrieve from pgvector, extract claims, detect cross-source contradictions, score
confidence in code, then synthesize a cited answer or abstain. The 5a invariants
are preserved end to end: the abstention threshold is unchanged and the grounding
invariant still drops ungrounded assertions and refuses to emit a contentless
answer (here that surfaces as an abstention, not a 500).

The endpoint never 500s on a missing key or exhausted budget. When the live path
is unavailable (no key, no database, or the durable spend cap is reached) a novel
question returns a graceful ``source: unavailable`` shape with a reason; a gold
question is always answerable from replay regardless.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from sqlalchemy.orm import Session

from ..confidence.score import score_claims
from ..generate.answer import (
    ABSTAIN_NO_GROUNDED_EVIDENCE,
    ABSTENTION_CONFIDENCE_THRESHOLD,
    GENERATE_PROMPT_VERSION,
    GENERATION_MODEL,
    Answer,
    Assertion,
    abstention_answer,
    question_confidence,
    synthesize_answer,
)
from ..generate.score import GENERATION_ARTIFACT, load_generation_artifact
from ..llm.client import RATES, LLMClient, SpendCapExceeded
from . import spend

# Bounds on the live pipeline's fan-out, mirroring the reasoning end-to-end arm so
# one novel request's worst-case call count (and therefore cost) is bounded in
# advance, on top of the per-call max_tokens ceiling and the durable spend cap.
LIVE_MAX_SOURCES = 6
LIVE_MAX_CLAIMS_PER_SOURCE = 3
# Pair cap for the live interactive path only (the eval/gold pair set is untouched).
# Cut from 60 in Phase 6a: the live answer fans out less, so its wall time and its
# worst-case spend both drop, while the pairs kept are still the earliest in the
# deterministic claim order (highest-ranked sources first).
LIVE_MAX_PAIRS = 24
LIVE_K_OUT = 10
DEFAULT_MAX_TOKENS = 2048

# Bounded fan-out for the live path: at most this many extraction or contradiction
# calls run concurrently on one shared client. The durable spend pre-check reserves
# room for a full wave of this size before any live call starts (see serve_answer).
LIVE_CONCURRENCY = 8

# Graceful reasons for the unavailable shape (no 500).
UNAVAILABLE_NO_KEY = (
    "live generation unavailable: no API key configured (gold questions still replay)"
)
UNAVAILABLE_NO_DB = "live generation unavailable: corpus database not reachable"
UNAVAILABLE_BUDGET = (
    "live generation unavailable: demo budget reached (gold questions still replay)"
)
UNAVAILABLE_LIVE_ERROR = (
    "live generation unavailable: the pipeline errored (gold questions still replay)"
)


def worst_case_call_usd(model: str, max_tokens: int) -> float:
    """Output-cost ceiling of one call, from the rate table and the token ceiling.

    Computed directly so the pre-call budget check does not have to construct an
    SDK client (and read the key) just to read a constant.
    """
    return max_tokens * RATES[model]["output_usd_per_token"]


SourceFactory = Callable[[], "AbstractContextSession"]


class AbstractContextSession:  # pragma: no cover - typing aid only
    def __enter__(self) -> Session: ...
    def __exit__(self, *exc: Any) -> None: ...


@dataclass
class AnswerOutcome:
    """The service result: a source marker, the answer (if any), and a reason.

    ``source`` is ``replay`` (committed gold answer), ``live`` (a live pipeline
    run, possibly an abstention), or ``unavailable`` (the live path could not run
    and there is no committed answer to fall back to).
    """

    source: str
    answer: Optional[Answer]
    detail: Optional[str] = None


# --- gold replay ----------------------------------------------------------


def _normalize(question: str) -> str:
    return " ".join(question.strip().lower().split())


def gold_index(artifact_path: Path = GENERATION_ARTIFACT) -> dict[str, str]:
    """normalized question text -> question_key for every committed gold question."""
    artifact = load_generation_artifact(artifact_path)
    if artifact is None:
        return {}
    index: dict[str, str] = {}
    for qk, ans in artifact.get("component", {}).items():
        index[_normalize(ans["question"])] = qk
    return index


def _answer_from_stored(stored: dict[str, Any]) -> Answer:
    return Answer(
        question_key=stored["question_key"],
        question=stored["question"],
        mode=stored["mode"],
        abstained=stored["abstained"],
        confidence=stored.get("confidence"),
        assertions=[Assertion(**a) for a in stored.get("assertions", [])],
        abstain_reason=stored.get("abstain_reason"),
        dropped_assertions=stored.get("dropped_assertions", 0),
        model=stored.get("model", GENERATION_MODEL),
        prompt_version=stored.get("prompt_version", GENERATE_PROMPT_VERSION),
        ceiling=stored.get("ceiling"),
    )


def replay_answer(question_key: str, artifact_path: Path = GENERATION_ARTIFACT) -> Optional[Answer]:
    """The committed component answer for a gold question, or None."""
    artifact = load_generation_artifact(artifact_path)
    if artifact is None:
        return None
    stored = artifact.get("component", {}).get(question_key)
    return _answer_from_stored(stored) if stored is not None else None


# --- live pipeline --------------------------------------------------------


def _live_question_key(question: str) -> str:
    slug = "-".join(_normalize(question).split())[:96]
    return f"live:{slug}" if slug else "live:query"


def live_answer(
    question: str,
    *,
    client: LLMClient,
    session: Session,
    k_out: int = LIVE_K_OUT,
    max_sources: int = LIVE_MAX_SOURCES,
    max_claims_per_source: int = LIVE_MAX_CLAIMS_PER_SOURCE,
    max_pairs: int = LIVE_MAX_PAIRS,
    concurrency: int = LIVE_CONCURRENCY,
) -> Answer:
    """Run the full pipeline for a novel question and return an answer or abstention.

    retrieve -> extract -> detect -> confidence -> synthesize, reusing the existing
    modules. Source text comes from the committed corpus snapshot keyed by the
    retrieved source_ids (the same lookup the reasoning end-to-end arm uses), so
    only the LLM calls are new spend. Grounding and abstention are enforced inside
    :func:`synthesize_answer`; an empty retrieval or empty claim set abstains with
    the insufficient-grounded-evidence reason rather than calling the model.
    """
    # Imported lazily so importing the service (and the FastAPI app) needs neither
    # the embedding model nor a database.
    from ..claims.extract import extract_claims
    from ..contradiction.detect import detect_pair
    from ..reasoning.corpus import load_doc_texts
    from ..retrieval.pipeline import dedup_source_ids, retrieve
    from .concurrency import run_bounded

    qk = _live_question_key(question)
    results = retrieve(question, k_out=k_out, session=session)
    ranked = dedup_source_ids(results)
    doc_texts = load_doc_texts()

    # One extraction call per source, run concurrently. Bind text/sid per thunk so
    # each closure captures its own source; run_bounded returns results in source
    # order, so the assembled claim list is identical to the sequential version.
    sourced = [(sid, doc_texts.get(sid, "")) for sid in ranked[:max_sources]]
    sourced = [(sid, text) for sid, text in sourced if text]
    extractions = run_bounded(
        [
            (lambda text=text, sid=sid: extract_claims(text, sid, client=client, question=question))
            for sid, text in sourced
        ],
        limit=concurrency,
    )
    claims: list[Any] = []
    for extracted in extractions:
        claims.extend(extracted[:max_claims_per_source])

    if not claims:
        # Retrieval reached nothing usable: no grounded evidence to answer from.
        return abstention_answer(
            qk,
            question,
            mode="end_to_end",
            reason=ABSTAIN_NO_GROUNDED_EVIDENCE,
            ceiling={
                "k": k_out,
                "retrieved_sources": len(ranked),
                "summary": f"{len(ranked)} sources retrieved, no claims extracted",
            },
        )

    pairs = [
        (claims[i], claims[j])
        for i in range(len(claims))
        for j in range(i + 1, len(claims))
        if claims[i].source_id != claims[j].source_id
    ][:max_pairs]
    # One detector call per pair, run concurrently with the same bounded pool.
    # run_bounded preserves input order, so verdicts[i] is the verdict for pairs[i]
    # exactly as the sequential comprehension produced.
    verdicts = run_bounded(
        [(lambda a=a, b=b: detect_pair(a, b, client=client)) for a, b in pairs],
        limit=concurrency,
    )

    # Preserve the 5a abstention threshold: synthesize_answer abstains in code when
    # max claim confidence does not clear the threshold, before any generation call.
    confidence = question_confidence(score_claims(claims, verdicts))
    if confidence <= ABSTENTION_CONFIDENCE_THRESHOLD:
        return abstention_answer(
            qk,
            question,
            mode="end_to_end",
            reason=ABSTAIN_NO_GROUNDED_EVIDENCE,
            confidence=round(confidence, 4),
        )

    try:
        return synthesize_answer(question, qk, claims, verdicts, client=client, mode="end_to_end")
    except SpendCapExceeded:
        # A cap hit is a budget condition, not a grounding one: let it surface so
        # the caller reports "demo budget reached", not an abstention.
        raise
    except RuntimeError:
        # Grounding removed every assertion (or the call truncated): the 5a
        # invariant raises rather than emit a contentless answer. On the live
        # surface that becomes a graceful abstention, never a fabricated answer.
        return abstention_answer(
            qk,
            question,
            mode="end_to_end",
            reason=ABSTAIN_NO_GROUNDED_EVIDENCE,
        )


# --- orchestration --------------------------------------------------------


def serve_answer(
    question: str,
    *,
    api_key_present: bool,
    session_factory: Optional[SourceFactory],
    spend_cap_usd: Optional[float],
    max_tokens: int = DEFAULT_MAX_TOKENS,
    model: str = GENERATION_MODEL,
    artifact_path: Path = GENERATION_ARTIFACT,
    client_factory: Optional[Callable[..., LLMClient]] = None,
) -> AnswerOutcome:
    """Replay a gold question or run the live pipeline for a novel one.

    Pure of FastAPI; the app injects ``api_key_present``, the ``session_factory``,
    and the spend cap. Dependencies are injectable so the contract can be tested
    with no key, no database, and a stubbed spend total.
    """
    qk = gold_index(artifact_path).get(_normalize(question))
    if qk is not None:
        ans = replay_answer(qk, artifact_path)
        if ans is not None:
            return AnswerOutcome("replay", ans)

    # Novel question: the live path needs a key, a database, and budget.
    if not api_key_present:
        return AnswerOutcome("unavailable", None, detail=UNAVAILABLE_NO_KEY)
    if session_factory is None:
        return AnswerOutcome("unavailable", None, detail=UNAVAILABLE_NO_DB)

    def _build_client(cap: Optional[float]) -> LLMClient:
        if client_factory is not None:
            return client_factory(cap)
        return LLMClient(
            model=model,
            max_tokens=max_tokens,
            spend_cap_usd=cap,
            prompt_version=GENERATE_PROMPT_VERSION,
        )

    from sqlalchemy.exc import SQLAlchemyError

    try:
        with session_factory() as session:
            # The live path now fans out up to LIVE_CONCURRENCY calls at once, and
            # the per-call cap in the client is raced by an in-flight wave. So the
            # pre-launch check reserves room for a whole worst-case wave before any
            # live call starts: a burst cannot push the durable total past the cap.
            per_call = worst_case_call_usd(model, max_tokens)
            projected = LIVE_CONCURRENCY * per_call
            state = spend.budget_state(
                session, spend_cap_usd=spend_cap_usd, projected_call_usd=projected
            )
            if not state.live_allowed:
                return AnswerOutcome("unavailable", None, detail=UNAVAILABLE_BUDGET)

            # The per-call cap on this client is the remaining durable budget, held
            # back by one in-flight wave minus one call. The client's pre-call check
            # is raced by up to LIVE_CONCURRENCY concurrent calls, so it can overshoot
            # its own cap by at most (LIVE_CONCURRENCY - 1) worst-case calls; reserving
            # exactly that much keeps the request's actual spend within the remaining
            # durable budget, so a concurrent burst cannot breach the durable cap. The
            # widened pre-check above guarantees this stays >= one call's worth. With
            # no cap configured remaining is None (unbounded) and no reserve applies.
            remaining = state.remaining_usd
            per_request_cap = (
                remaining - (LIVE_CONCURRENCY - 1) * per_call if remaining is not None else None
            )
            client = _build_client(per_request_cap)
            try:
                ans = live_answer(question, client=client, session=session)
            except SpendCapExceeded:
                # The cap tripped partway through; persist what was spent and
                # report the budget reason.
                _record(session, client, _live_question_key(question))
                return AnswerOutcome("unavailable", None, detail=UNAVAILABLE_BUDGET)
            except Exception:
                # Any other live failure (model overload after the SDK retries, a
                # truncated/unparseable tool response, etc.) must never 500 and
                # must never lose already-incurred spend: persist what the client
                # accrued, then degrade gracefully. A DB error here is handled by
                # the outer SQLAlchemyError branch.
                _record(session, client, _live_question_key(question))
                return AnswerOutcome("unavailable", None, detail=UNAVAILABLE_LIVE_ERROR)
            _record(session, client, ans.question_key)
            return AnswerOutcome("live", ans)
    except SQLAlchemyError:
        # Corpus database not reachable (or it dropped mid-request): never a 500,
        # just the unavailable shape.
        return AnswerOutcome("unavailable", None, detail=UNAVAILABLE_NO_DB)


def _record(session: Session, client: LLMClient, question_key: str) -> None:
    """Persist this request's actual live spend into the durable ledger.

    Best-effort: a failed write must not mask the answer or turn an already
    graceful path into a 500. A DB outage at record time is re-raised so the
    outer SQLAlchemyError branch can report it; any other write failure is
    swallowed after rolling back, since the spend total is advisory, not a
    correctness invariant of the response.
    """
    if client.cumulative_cost_usd <= 0:
        return
    from sqlalchemy.exc import SQLAlchemyError

    input_tokens = sum(c.input_tokens for c in client.calls if not c.replayed)
    output_tokens = sum(c.output_tokens for c in client.calls if not c.replayed)
    try:
        spend.record_live_spend(
            session,
            question_key=question_key,
            cost_usd=client.cumulative_cost_usd,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
    except SQLAlchemyError:
        session.rollback()
        raise


@contextmanager
def default_session_factory() -> Iterator[Session]:
    """A real DB session from DATABASE_URL, for the deployed app."""
    from ..db.session import make_sessionmaker

    session = make_sessionmaker()()
    try:
        yield session
    finally:
        session.close()
