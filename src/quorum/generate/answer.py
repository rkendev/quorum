"""Cited-answer synthesis with a code-driven grounding invariant and abstention.

The generation step takes a question and its reasoned context (the claims with
source_ids, the cross-source contradiction verdicts, and the pure-code confidence
score) and produces a structured answer: the answer text decomposed into
assertions, each carrying the source_id(s) it is grounded in, plus an
``abstained`` flag and the confidence value.

Two invariants are enforced in code, not trusted to the model:

- Abstention is decided before the call. A question is answered only if its
  locked confidence score clears :data:`ABSTENTION_CONFIDENCE_THRESHOLD`;
  otherwise the abstention answer is returned with no API call. The threshold is
  the confidence formula's natural zero, documented below, and is not tuned to
  any single gold case.
- Grounding. A non-abstaining answer keeps only assertions that carry at least
  one source_id and whose every source_id resolves to a supplied claim's source.
  Assertions that cite nothing, or cite a source outside the supplied claims, are
  dropped (a fact outside the reasoned context is not admitted). The count of
  dropped assertions is recorded on the answer.

The model + prompt version (``generate-v2``) are recorded on the output so a
future prompt or model change makes the committed artifact detectably stale, the
same discipline the reasoning artifact already carries.

generate-v2 adds the house-style constraint (no em-dashes, no banned words) to
the prompt so the answer surface itself is house-clean. The constraint is loaded
from the single banned-word source (tools/banned_words.py via
:mod:`quorum.generate.house_style`) and folded into the system prompt; it changes
only the answer wording, never the grounding invariant or the abstention rule.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from ..confidence.score import ClaimScore, score_claims
from ..llm.client import DEFAULT_MODEL, LLMClient
from .house_style import house_style_instruction

# Pinned generation prompt version, recorded on data/generation_outputs.json and
# checked by the harness staleness guard. The model pin reuses the client default
# (claude-sonnet-4-6), so the same pin flip carries the generation step too.
# Bumped v1 -> v2 when the house-style constraint was added to the prompt.
GENERATE_PROMPT_VERSION = "generate-v2"
GENERATION_MODEL = DEFAULT_MODEL

# Abstention threshold on the LOCKED confidence score.
#
# The per-claim confidence formula (src/quorum/confidence/score.py) is
# ``agreement_count / n_other_sources - PENALTY_WEIGHT * contradiction_count``.
# Its natural zero is the point at which no independent source corroborates a
# claim net of the contradiction penalty. A question is answered only if at least
# one of its claims clears that zero (max claim confidence > 0); otherwise the
# best the corpus offers is uncorroborated, so the honest move is to abstain.
#
# This is a structural threshold, not a value fitted to the single gold
# abstention case: a single-source question can never exceed it, because
# n_other_sources is 0 for every claim and the agreement term is forced to 0.
# The confidence formula stays locked; this only reads it.
ABSTENTION_CONFIDENCE_THRESHOLD = 0.0

# Reasons recorded on an abstention answer, so the artifact says why it abstained.
ABSTAIN_LOW_CONFIDENCE = "below confidence threshold (no independently corroborated claim)"
ABSTAIN_NO_GROUNDED_EVIDENCE = "insufficient grounded evidence (retrieval reached no gold source)"


EMIT_ANSWER_TOOL: dict[str, Any] = {
    "name": "emit_answer",
    "description": (
        "Synthesize a cited answer to the question from the supplied claims only. "
        "Decompose the answer into atomic assertions; each assertion must be "
        "grounded in one or more of the supplied source_ids. Do not introduce any "
        "fact that is not asserted by a supplied claim."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "assertions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "One atomic factual assertion of the answer.",
                        },
                        "source_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "The supplied source_id(s) that ground this assertion. "
                                "Use only source_ids present in the supplied claims."
                            ),
                        },
                    },
                    "required": ["text", "source_ids"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["assertions"],
        "additionalProperties": False,
    },
}

_SYSTEM = (
    "You write a citation-grounded answer to a research question from a fixed set "
    "of supplied claims, each tagged with the source it came from. Rules:\n"
    "- Every assertion you emit must be grounded in one or more of the supplied "
    "source_ids, and you may cite only source_ids that appear in the supplied "
    "claims.\n"
    "- Do not introduce any fact that is not asserted by a supplied claim. Do not "
    "add outside knowledge.\n"
    "- Where the supplied claims disagree, say so plainly and cite the sources on "
    "each side; do not paper over a contradiction.\n"
    "- Keep each assertion atomic so its citation is unambiguous."
)


def _system_prompt() -> str:
    """Base grounding rules plus the generate-v2 house-style constraint."""
    return f"{_SYSTEM}\n\n{house_style_instruction()}"


@dataclass(frozen=True)
class Assertion:
    """One atomic answer assertion and the source_ids that ground it."""

    text: str
    source_ids: list[str]


@dataclass
class Answer:
    """A structured, cited answer or an abstention.

    ``assertions`` is empty when ``abstained`` is True. ``confidence`` is the
    question-level confidence (max claim confidence) the abstention decision read.
    ``dropped_assertions`` records how many model assertions failed the grounding
    invariant and were removed.
    """

    question_key: str
    question: str
    mode: str  # "component" or "end_to_end"
    abstained: bool
    confidence: Optional[float]
    assertions: list[Assertion] = field(default_factory=list)
    abstain_reason: Optional[str] = None
    dropped_assertions: int = 0
    model: str = GENERATION_MODEL
    prompt_version: str = GENERATE_PROMPT_VERSION
    token_usage: dict[str, Any] = field(default_factory=dict)
    # End-to-end abstention records the retrieval ceiling that drove it.
    ceiling: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["assertions"] = [asdict(a) for a in self.assertions]
        return d


def question_confidence(scores: list[ClaimScore]) -> float:
    """Question-level confidence: the best (max) per-claim confidence.

    Max, not mean: a question is answerable when at least one claim is
    independently corroborated, even if other claims are contested and drag the
    mean negative. The empty case (no claims) is 0.0, which abstains.
    """
    return max((s.confidence for s in scores), default=0.0)


def resolvable_from_claims(claims: list[Any]) -> set[str]:
    """The source_ids the supplied claims make citable (the reasoned context)."""
    return {c.source_id for c in claims}


def assertion_violations(answer: Answer, resolvable: set[str]) -> list[str]:
    """Grounding-invariant violations on an answer, for tests and enforcement.

    An abstaining answer must carry no assertion. A non-abstaining assertion must
    carry at least one source_id and every source_id must resolve.
    """
    violations: list[str] = []
    if answer.abstained:
        if answer.assertions:
            violations.append("abstaining answer carries assertions")
        return violations
    for a in answer.assertions:
        if not a.source_ids:
            violations.append(f"assertion with no source_id: {a.text[:60]!r}")
            continue
        for sid in a.source_ids:
            if sid not in resolvable:
                violations.append(f"assertion cites unresolvable source {sid!r}: {a.text[:60]!r}")
    return violations


def _enforce_grounding(
    raw: list[dict[str, Any]], resolvable: set[str]
) -> tuple[list[Assertion], int]:
    """Keep only grounded assertions; return (kept, dropped_count).

    Dropped: an assertion with no source_id, or any source_id outside the supplied
    claims. Source_ids are also narrowed to the resolvable set so a partly-valid
    citation list cannot smuggle an outside source through.
    """
    kept: list[Assertion] = []
    dropped = 0
    for item in raw:
        sids = [s for s in item.get("source_ids", []) if s in resolvable]
        text = (item.get("text") or "").strip()
        if not text or not sids or len(sids) != len(item.get("source_ids", [])):
            # No text, no grounded source, or it cited something outside context.
            dropped += 1
            continue
        kept.append(Assertion(text=text, source_ids=sids))
    return kept, dropped


def generation_cache_key(question_key: str, claims: list[Any], prompt_version: str) -> str:
    """Stable replay key for a generation call (question + claim set + prompt)."""
    payload = "|".join(f"{c.claim_id}:{c.source_id}:{c.claim_text}" for c in claims)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]
    return f"generate:{prompt_version}:{question_key}:{digest}"


def _context_block(claims: list[Any], verdicts: list[Any]) -> str:
    """Render the supplied claims and the cross-source disagreements for the prompt."""
    lines = ["SUPPLIED CLAIMS (cite only these source_ids):"]
    for c in claims:
        lines.append(f"  [{c.source_id}] ({c.polarity}) {c.claim_text}")
    contradicts = [
        v for v in verdicts if v.verdict == "contradicts" and v.source_a_id != v.source_b_id
    ]
    if contradicts:
        lines.append("")
        lines.append("CROSS-SOURCE DISAGREEMENTS (flag these in the answer):")
        for v in contradicts:
            lines.append(f"  {v.source_a_id} vs {v.source_b_id}")
    return "\n".join(lines)


def synthesize_answer(
    question: str,
    question_key: str,
    claims: list[Any],
    verdicts: list[Any],
    *,
    client: LLMClient,
    mode: str = "component",
) -> Answer:
    """Produce a cited answer or an abstention for one question.

    The confidence score is recomputed from the supplied claims and verdicts with
    the locked formula. Below the threshold the abstention answer is returned with
    no API call. Otherwise one forced tool call synthesizes the answer and the
    grounding invariant is enforced on the result.
    """
    scores = score_claims(claims, verdicts)
    confidence = question_confidence(scores)
    resolvable = resolvable_from_claims(claims)

    if confidence <= ABSTENTION_CONFIDENCE_THRESHOLD:
        return Answer(
            question_key=question_key,
            question=question,
            mode=mode,
            abstained=True,
            confidence=round(confidence, 4),
            abstain_reason=ABSTAIN_LOW_CONFIDENCE,
            model=client.model,
            prompt_version=client.prompt_version,
        )

    user = (
        f"QUESTION: {question}\n\n"
        f"{_context_block(claims, verdicts)}\n\n"
        "Write the cited answer. Emit each assertion grounded in the supplied "
        "source_ids only."
    )
    cache_key = generation_cache_key(question_key, claims, client.prompt_version)
    calls_before = len(client.calls)
    result = client.complete_tool(
        system=_system_prompt(),
        user=user,
        tool=EMIT_ANSWER_TOOL,
        cache_key=cache_key,
        kind="generate",
    )
    raw_assertions = result.get("assertions", [])
    kept, dropped = _enforce_grounding(raw_assertions, resolvable)

    # A non-abstaining answer that grounds nothing is not a real answer, and the
    # coverage floor cannot catch it (it contributes zero assertions, so it reads
    # as vacuously covered). Surface it loudly rather than commit a confident
    # answer with no grounded content. Two ways it happens:
    #   - empty tool result: the forced call came back with no assertions, in
    #     practice a response truncated at max_tokens mid-call.
    #   - all dropped: the model emitted assertions but every one cited nothing or
    #     a source outside the supplied claims, so grounding removed them all.
    if not kept:
        if not raw_assertions:
            raise RuntimeError(
                f"generation for {question_key!r} returned no assertions; the call was "
                f"likely truncated at max_tokens={client.max_tokens}. Raise --max-tokens and retry."
            )
        raise RuntimeError(
            f"generation for {question_key!r} emitted {dropped} assertions but every one "
            "failed the grounding invariant (uncited or outside the supplied claims); "
            "no grounded answer could be formed."
        )

    usage: dict[str, Any] = {}
    if len(client.calls) > calls_before:
        call = client.calls[-1]
        usage = {
            "input_tokens": call.input_tokens,
            "output_tokens": call.output_tokens,
            "cost_usd": round(call.cost_usd, 6),
            "replayed": call.replayed,
        }

    return Answer(
        question_key=question_key,
        question=question,
        mode=mode,
        abstained=False,
        confidence=round(confidence, 4),
        assertions=kept,
        dropped_assertions=dropped,
        model=client.model,
        prompt_version=client.prompt_version,
        token_usage=usage,
    )


def abstention_answer(
    question_key: str,
    question: str,
    *,
    mode: str,
    reason: str,
    confidence: Optional[float] = None,
    ceiling: Optional[dict[str, Any]] = None,
) -> Answer:
    """Build an abstention answer with an explicit reason (no API call).

    Used by the end-to-end arm, where abstention is driven by a retrieval ceiling
    (no gold source reached) rather than by the confidence threshold.
    """
    return Answer(
        question_key=question_key,
        question=question,
        mode=mode,
        abstained=True,
        confidence=confidence,
        abstain_reason=reason,
        ceiling=ceiling,
    )
