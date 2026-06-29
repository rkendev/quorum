"""Pairwise contradiction detection: one Claude call per claim pair.

``detect_pair(claim_a, claim_b)`` returns a ``Verdict`` of
``contradicts | agrees | unrelated`` that retains both source ids. One call per
pair, temperature 0, forced tool-use, with a tight prompt: the same proposition
under the same conditions with opposite truth value contradicts; watch scope, so
claims about different conditions are unrelated, not contradicting. No trained
NLI model is involved.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from ..llm.client import LLMClient

DETECT_TOOL: dict[str, Any] = {
    "name": "emit_verdict",
    "description": "Classify the logical relationship between claim A and claim B.",
    "input_schema": {
        "type": "object",
        "properties": {
            "verdict": {
                "type": "string",
                "enum": ["contradicts", "agrees", "unrelated"],
            }
        },
        "required": ["verdict"],
        "additionalProperties": False,
    },
}

_SYSTEM = (
    "You judge the logical relationship between two claims drawn from independent "
    "research sources. Use exactly one label:\n"
    "- contradicts: both claims address the same proposition under the same "
    "conditions, and cannot both be true.\n"
    "- agrees: both claims address the same proposition and point the same way.\n"
    "- unrelated: the claims are about different propositions, or hold under "
    "different scopes or conditions so they can both be true.\n"
    "Watch scope carefully: a difference in system, region, technology, or time "
    "usually means unrelated, not contradicts. Judge only the claims as written; "
    "do not add outside knowledge."
)

Verdict = str  # one of contradicts | agrees | unrelated


@dataclass(frozen=True)
class PairVerdict:
    """A detector verdict that retains both claim ids and both source ids."""

    claim_a_id: str
    claim_b_id: str
    source_a_id: str
    source_b_id: str
    verdict: Verdict


def _text_hash(*texts: str) -> str:
    joined = "␟".join(texts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:8]


def detection_cache_key(
    claim_a_id: str,
    claim_b_id: str,
    claim_a_text: str,
    claim_b_text: str,
    prompt_version: str,
) -> str:
    """Stable replay key for a pair, canonical in claim-id order.

    The pair is ordered so (a, b) and (b, a) share one key and one stored
    verdict, since the relationship is symmetric.
    """
    pair = sorted([(claim_a_id, claim_a_text), (claim_b_id, claim_b_text)], key=lambda t: t[0])
    ids = "|".join(p[0] for p in pair)
    texts = _text_hash(*[p[1] for p in pair])
    return f"detect:{prompt_version}:{ids}:{texts}"


def detect_pair(claim_a: Any, claim_b: Any, *, client: LLMClient) -> PairVerdict:
    """Classify one claim pair, retaining both source ids on the result."""
    user = (
        "Claim A:\n"
        f"  source: {claim_a.source_id}\n"
        f"  text: {claim_a.claim_text}\n\n"
        "Claim B:\n"
        f"  source: {claim_b.source_id}\n"
        f"  text: {claim_b.claim_text}\n\n"
        "Classify the relationship between claim A and claim B."
    )
    cache_key = detection_cache_key(
        claim_a.claim_id,
        claim_b.claim_id,
        claim_a.claim_text,
        claim_b.claim_text,
        client.prompt_version,
    )
    result = client.complete_tool(
        system=_SYSTEM, user=user, tool=DETECT_TOOL, cache_key=cache_key, kind="detect"
    )
    return PairVerdict(
        claim_a_id=claim_a.claim_id,
        claim_b_id=claim_b.claim_id,
        source_a_id=claim_a.source_id,
        source_b_id=claim_b.source_id,
        verdict=result["verdict"],
    )
