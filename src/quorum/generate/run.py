"""Drive the generation step: probe, full run, and the artifact it writes.

Component generation is primary. Each gold question is fed its reasoned context
directly: the gold claims, the committed cross-source contradiction verdicts from
data/reasoning_outputs.json, and the locked confidence score computed from them.
So every answerable question exercises the metrics regardless of what retrieval
can surface, and only the generation call is new spend; the verdicts are replayed
from the committed reasoning artifact, not re-detected.

The end-to-end arm is reported separately. The renewable-grid question is the
honest-ceiling demonstration: Phase 2 retrieval reaches none of its nine gold
sources at top-10, so the system abstains with 'insufficient grounded evidence'
rather than answering from ungrounded context. That abstention is driven by the
committed retrieval artifact and needs no API call.

The full run is spend-bounded: the answerable set is known before any call (the
confidence scores are pure code), the per-call max_tokens ceiling bounds each
call's worst case, and QUORUM_SPEND_CAP_USD aborts before a breaching call.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

from ..contradiction.detect import PairVerdict
from ..label.paths import ROOT
from ..llm.client import LLMClient
from ..reasoning.evaluate import OUTPUTS_PATH as REASONING_OUTPUTS_PATH
from ..reasoning.evaluate import load_gold_rows, question_key
from .answer import (
    ABSTAIN_NO_GROUNDED_EVIDENCE,
    ABSTENTION_CONFIDENCE_THRESHOLD,
    GENERATE_PROMPT_VERSION,
    GENERATION_MODEL,
    Answer,
    abstention_answer,
    question_confidence,
    synthesize_answer,
)
from ..confidence.score import score_claims

GENERATION_ARTIFACT = ROOT / "data" / "generation_outputs.json"
RETRIEVAL_ARTIFACT = ROOT / "data" / "retrieval_eval_results.json"

# The end-to-end honest-ceiling demonstration. Component is primary; this single
# end-to-end question shows the retrieval ceiling driving an abstention.
END_TO_END_QUESTION_KEY = "renewable_grid_reliability"
END_TO_END_K = 10


class QuestionContext:
    """A gold question with the claims and cross-source verdicts feeding generation."""

    def __init__(self, row: Any, verdicts: list[PairVerdict]) -> None:
        self.row = row
        self.question = row.question
        self.question_key = row.question_key
        self.claims = list(row.gold_claims)
        self.verdicts = verdicts
        self.confidence = question_confidence(score_claims(self.claims, verdicts))

    @property
    def answerable(self) -> bool:
        return self.confidence > ABSTENTION_CONFIDENCE_THRESHOLD


def _verdicts_for(claim_ids: set[str], detections: list[dict[str, Any]]) -> list[PairVerdict]:
    """The committed verdicts whose both claims belong to this question."""
    out: list[PairVerdict] = []
    for d in detections:
        if d["claim_a_id"] in claim_ids and d["claim_b_id"] in claim_ids:
            out.append(
                PairVerdict(
                    d["claim_a_id"],
                    d["claim_b_id"],
                    d["source_a_id"],
                    d["source_b_id"],
                    d["verdict"],
                )
            )
    return out


def load_contexts(*, reasoning_path: Path = REASONING_OUTPUTS_PATH) -> list[QuestionContext]:
    """Build per-question contexts from the gold and committed reasoning verdicts."""
    rows = load_gold_rows()
    detections = json.loads(reasoning_path.read_text(encoding="utf-8")).get("detections", [])
    contexts: list[QuestionContext] = []
    for row in rows:
        ids = {c.claim_id for c in row.gold_claims}
        contexts.append(QuestionContext(row, _verdicts_for(ids, detections)))
    return contexts


def _retrieval_row(question: str, path: Path = RETRIEVAL_ARTIFACT) -> Optional[dict[str, Any]]:
    artifact = json.loads(path.read_text(encoding="utf-8"))
    for q in artifact["questions"]:
        if q["question"] == question:
            return q
    return None


def end_to_end_answer(question_key_: str, *, k: int = END_TO_END_K) -> Answer:
    """End-to-end answer for one question, retrieval-fed from the Phase 2 artifact.

    This phase only the abstention-by-ceiling case is exercised: if retrieval
    reaches no gold source for the question, the system has no grounded evidence
    and abstains. The renewable-grid question is exactly that case (0/9 at
    top-10), which is the point of the demonstration. No API call is made.
    """
    rows = {r.question_key: r for r in load_gold_rows()}
    row = rows[question_key_]
    rrow = _retrieval_row(row.question)
    if rrow is None:
        raise KeyError(f"no Phase 2 retrieval row for {row.question!r}")
    gold = rrow.get("gold_sources", row.gold_sources)
    top_k = rrow["ranked_source_ids"][:k]
    reached = [g for g in gold if g in top_k]
    ceiling = {
        "k": k,
        "gold_sources": len(gold),
        "gold_reached": len(reached),
        "summary": f"{len(reached)}/{len(gold)} gold sources reached at top-{k}",
    }
    if not reached:
        return abstention_answer(
            question_key_,
            row.question,
            mode="end_to_end",
            reason=ABSTAIN_NO_GROUNDED_EVIDENCE,
            confidence=None,
            ceiling=ceiling,
        )
    # An answerable end-to-end path is out of scope this phase (component is the
    # primary, gated arm); record the ceiling so the non-zero case is explicit.
    raise NotImplementedError(
        f"end-to-end generation for a question that reaches gold ({ceiling['summary']}) "
        "is deferred; component generation is the primary arm this phase"
    )


# --- artifact assembly ----------------------------------------------------


def build_artifact(
    component: list[Answer], end_to_end: list[Answer], *, threshold: float
) -> dict[str, Any]:
    """Assemble the committed generation artifact, keyed by question."""
    return {
        "model": GENERATION_MODEL,
        "prompt_version": GENERATE_PROMPT_VERSION,
        "generated_with_api": any(
            not a.token_usage.get("replayed", True) for a in component if a.token_usage
        ),
        "abstention_confidence_threshold": threshold,
        "component": {a.question_key: a.to_dict() for a in component},
        "end_to_end": {a.question_key: a.to_dict() for a in end_to_end},
    }


def write_artifact(artifact: dict[str, Any], path: Path = GENERATION_ARTIFACT) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# --- probe ----------------------------------------------------------------


def cheapest_answerable(contexts: list[QuestionContext]) -> Optional[QuestionContext]:
    """The answerable question with the fewest claims, for the cheapest probe."""
    answerable = [c for c in contexts if c.answerable]
    if not answerable:
        return None
    return min(answerable, key=lambda c: (len(c.claims), c.question_key))


def run_probe(client: LLMClient, *, probe_question: Optional[str] = None) -> dict[str, Any]:
    """Generate one answerable question, measure its cost, project the full run.

    Does not run the full set. The projection multiplies the measured generation
    cost by the number of answerable component questions (the only calls the full
    run makes; abstaining questions and the end-to-end ceiling case cost nothing).
    """
    contexts = load_contexts()
    if probe_question:
        ctx = next((c for c in contexts if c.question_key == probe_question), None)
        if ctx is None:
            raise KeyError(f"unknown probe question {probe_question!r}")
    else:
        ctx = cheapest_answerable(contexts)
    if ctx is None or not ctx.answerable:
        raise ValueError("no answerable question available to probe")

    answer = synthesize_answer(
        ctx.question, ctx.question_key, ctx.claims, ctx.verdicts, client=client, mode="component"
    )
    answerable_count = sum(1 for c in contexts if c.answerable)
    measured = client.cumulative_cost_usd
    projected = measured * answerable_count

    return {
        "probe_question": ctx.question_key,
        "probe_confidence": ctx.confidence,
        "probe_assertions": len(answer.assertions),
        "probe_dropped": answer.dropped_assertions,
        "measured_cost_usd": measured,
        "answerable_questions": answerable_count,
        "abstaining_questions": sum(1 for c in contexts if not c.answerable),
        "full_calls": answerable_count,
        "projected_full_cost_usd": projected,
        "spend_cap_usd": client.spend_cap_usd,
        "token_usage": answer.token_usage,
        "cost_summary": client.cost_summary(),
    }


# --- full run -------------------------------------------------------------


def run_full(client: LLMClient, *, outputs_path: Path = GENERATION_ARTIFACT) -> dict[str, Any]:
    """Generate every component answer plus the end-to-end demo, write the artifact.

    Abstaining component questions and the end-to-end ceiling case make no call;
    each answerable question makes exactly one capped generation call. The spend
    cap is enforced by the client before each call.
    """
    contexts = load_contexts()
    component: list[Answer] = []
    total = len(contexts)
    for i, ctx in enumerate(contexts, start=1):
        # Unbuffered [i/total] counter: a long generation run over the gold set must
        # show progress rather than look like a hang on the VPS.
        print(f"[{i}/{total}] answer {ctx.question_key}", file=sys.stderr, flush=True)
        component.append(
            synthesize_answer(
                ctx.question,
                ctx.question_key,
                ctx.claims,
                ctx.verdicts,
                client=client,
                mode="component",
            )
        )

    end_to_end = [end_to_end_answer(END_TO_END_QUESTION_KEY)]

    artifact = build_artifact(component, end_to_end, threshold=ABSTENTION_CONFIDENCE_THRESHOLD)
    write_artifact(artifact, outputs_path)
    return artifact


def single_answer(client: LLMClient, question_key_: str) -> Answer:
    """Generate (or abstain) for one component question, for `make answer`."""
    contexts = load_contexts()
    ctx = next((c for c in contexts if c.question_key == question_key_), None)
    if ctx is None:
        known = ", ".join(sorted(question_key(c.claims[0].claim_id) for c in contexts))
        raise KeyError(f"unknown question {question_key_!r}; known: {known}")
    return synthesize_answer(
        ctx.question, ctx.question_key, ctx.claims, ctx.verdicts, client=client, mode="component"
    )
