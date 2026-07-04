"""The judge-v1 model call and the split/source plumbing it needs.

One forced tool call grades one assertion against the full text of the source(s)
it cites. The verdict is three-way (supported / partially_supported /
not_supported) with a minimal supporting quote copied from the source. The model,
prompt version, and a stable cache key are recorded so the run is replayable and
the committed artifact is detectably stale if either pin moves.

The judge input is the cited source DOCUMENT text (``title. abstract`` from the
frozen snapshot via :func:`quorum.reasoning.corpus.load_doc_texts`), keyed by
``source_id = {source}:{external_id}``. The snapshot stores no sub-document
chunks, so the document is the resolvable unit and is exactly the text the
generator was shown.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

from ..label.paths import ROOT, WORKSHEETS_DIR
from ..llm.client import LLMClient
from ..reasoning.corpus import load_doc_texts
from ..reasoning.evaluate import load_gold_rows

# Pinned judge model + prompt version, recorded on data/faithfulness_outputs.json
# and checked by the harness staleness guard. A different tier from the pipeline
# pin (claude-sonnet-4-6) so the judge is not grading its own family.
# [volatile: 2026-07-02]
JUDGE_MODEL = "claude-haiku-4-5"
JUDGE_PROMPT_VERSION = "judge-v1"

# The sealed v1.1 split governs which questions are train vs holdout.
JUDGE_SPLIT_PATH = ROOT / "eval" / "judge_split.json"

VERDICTS = ("supported", "partially_supported", "not_supported")


EMIT_FAITHFULNESS_VERDICT_TOOL: dict[str, Any] = {
    "name": "emit_faithfulness_verdict",
    "description": (
        "Record whether the cited source text supports the assertion, with a "
        "minimal supporting quote copied verbatim from the source."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "verdict": {
                "type": "string",
                "enum": list(VERDICTS),
                "description": (
                    "supported: the source states or directly entails the whole "
                    "assertion. partially_supported: the source supports part but "
                    "not all of it. not_supported: the source does not support it "
                    "or contradicts it."
                ),
            },
            "supporting_quote": {
                "type": ["string", "null"],
                "description": (
                    "A minimal span copied verbatim from the cited source that "
                    "supports the assertion, or null for not_supported."
                ),
            },
        },
        "required": ["verdict", "supporting_quote"],
        "additionalProperties": False,
    },
}

_SYSTEM = (
    "You are a strict faithfulness judge. You are given one factual ASSERTION "
    "taken from an answer and the full text of the SOURCE(S) it cites. Decide "
    "whether the cited source text supports the assertion. Rules:\n"
    "- Judge only against the provided source text. Do not use outside "
    "knowledge. If the assertion is true in general but the provided source does "
    "not state or entail it, the verdict is not_supported.\n"
    "- supported: the source text states or directly entails the whole "
    "assertion.\n"
    "- partially_supported: the source supports part of the assertion but not "
    "all of it (for example the direction but not the magnitude, or one clause "
    "but not another).\n"
    "- not_supported: the source does not support the assertion, or contradicts "
    "it.\n"
    "- When multiple sources are cited, judge the assertion against their "
    "combined text: supported if the cited sources together state or entail the "
    "whole assertion.\n"
    "- For supported and partially_supported, set supporting_quote to a single "
    "minimal span copied verbatim from one cited source. It must be an exact "
    "substring of a source: do not add source labels or attributions (for "
    "example 'First source:'), quotation marks, ellipses, or any commentary, and "
    "do not stitch spans from different sources together. Use null for "
    "not_supported.\n"
    "Be strict: a claim the source only implies loosely, or supports in "
    "direction but not in the stated number, is partially_supported, not "
    "supported."
)


@dataclass(frozen=True)
class Verdict:
    """One judged assertion: its verdict, the quote, and the recorded usage."""

    verdict: str
    supporting_quote: Optional[str]
    token_usage: dict[str, Any]


def _source_block(source_ids: list[str], doc_texts: dict[str, str]) -> str:
    lines: list[str] = []
    for sid in source_ids:
        text = doc_texts.get(sid)
        if text is None:
            # citation_coverage is gated at 1.0, so every committed citation
            # resolves; guard anyway so a future unresolved id is loud, not silent.
            lines.append(f"[{sid}] (source text not found in snapshot)")
        else:
            lines.append(f"[{sid}] {text}")
    return "\n\n".join(lines)


def judge_cache_key(
    question_key: str,
    assertion_index: int,
    assertion_text: str,
    source_ids: list[str],
    doc_texts: dict[str, str],
    prompt_version: str,
) -> str:
    """Stable replay key for one judge call (assertion + cited source text + prompt).

    The cited source text is folded into the digest so a snapshot change that
    alters a cited document invalidates the key, the same discipline the
    generation and reasoning cache keys carry.
    """
    payload_parts = [assertion_text]
    for sid in source_ids:
        payload_parts.append(f"{sid}:{doc_texts.get(sid, '')}")
    payload = "|".join(payload_parts)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]
    return f"judge:{prompt_version}:{question_key}:{assertion_index}:{digest}"


def judge_assertion(
    *,
    question_key: str,
    assertion_index: int,
    assertion_text: str,
    source_ids: list[str],
    doc_texts: dict[str, str],
    client: LLMClient,
) -> Verdict:
    """Grade one assertion against its cited source document text.

    One forced tool call. In replay mode the verdict is read from the committed
    store by cache key with no API call, so scoring reproduces exactly.
    """
    user = (
        f"ASSERTION:\n{assertion_text}\n\n"
        f"CITED SOURCE(S):\n{_source_block(source_ids, doc_texts)}\n\n"
        "Judge whether the cited source text supports the assertion."
    )
    cache_key = judge_cache_key(
        question_key, assertion_index, assertion_text, source_ids, doc_texts, client.prompt_version
    )
    calls_before = len(client.calls)
    result = client.complete_tool(
        system=_SYSTEM,
        user=user,
        tool=EMIT_FAITHFULNESS_VERDICT_TOOL,
        cache_key=cache_key,
        kind="judge",
    )
    verdict = result.get("verdict")
    if verdict not in VERDICTS:
        raise ValueError(f"judge returned unknown verdict {verdict!r} for {cache_key!r}")
    quote = result.get("supporting_quote")

    usage: dict[str, Any] = {}
    if len(client.calls) > calls_before:
        call = client.calls[-1]
        usage = {
            "input_tokens": call.input_tokens,
            "output_tokens": call.output_tokens,
            "cost_usd": round(call.cost_usd, 6),
            "replayed": call.replayed,
        }
    return Verdict(verdict=verdict, supporting_quote=quote, token_usage=usage)


# --- split / key plumbing -------------------------------------------------


def load_split(path: Path = JUDGE_SPLIT_PATH) -> dict[str, dict[str, str]]:
    """The sealed {question_id: {tier, split}} map from eval/judge_split.json."""
    import json

    return json.loads(path.read_text(encoding="utf-8"))["splits"]


def scope_ids(scope: str, *, path: Path = JUDGE_SPLIT_PATH) -> list[str]:
    """Sorted judge-split question ids in the given scope (train or holdout)."""
    if scope not in {"train", "holdout"}:
        raise ValueError(f"scope must be train or holdout, got {scope!r}")
    return sorted(q for q, v in load_split(path).items() if v["split"] == scope)


def _worksheet_question_to_id() -> dict[str, str]:
    """question text -> worksheet stem (the sealed judge-split id)."""
    out: dict[str, str] = {}
    for p in sorted(WORKSHEETS_DIR.glob("*.yaml")):
        out[yaml.safe_load(p.read_text(encoding="utf-8"))["question"]] = p.stem
    return out


def split_id_to_component_key() -> dict[str, str]:
    """Map each sealed judge-split id to its generation-artifact component key.

    For a question with gold claims the two are identical (both are the claim-id
    prefix). For a structural-abstention question (no claims) the split id is the
    worksheet stem while the component key is the slugified ``abstain_...`` key,
    so the two diverge and must be bridged by question text.
    """
    q_to_stem = _worksheet_question_to_id()
    out: dict[str, str] = {}
    for row in load_gold_rows():
        if row.gold_claims:
            out[row.question_key] = row.question_key
        else:
            out[q_to_stem[row.question]] = row.question_key
    return out


def resolve_doc_texts() -> dict[str, str]:
    """source_id -> 'title. abstract' for every document in the frozen snapshot."""
    return load_doc_texts()
