"""Drive the judge: the blind label sheet, the probe, and the scored run.

The judge reads the committed generation answers (data/generation_outputs.json)
and grades each assertion of each non-abstaining answer in a scope against its
cited source text. Only the judge calls are new spend; abstaining questions cost
nothing.

Split discipline is enforced by scope:

- ``train`` iterations write throwaway artifacts (data/faithfulness_train_*.json,
  gitignored); read the disagreements, revise judge-v1, at most 3 iterations.
- ``holdout`` is scored once with the frozen prompt into
  data/faithfulness_outputs.json, the sole committed artifact.

The blind label sheet depends only on the generation answers and the snapshot
source text, never on judge verdicts, and is emitted at prompt-freeze BEFORE the
holdout run so no committed verdicts exist for the human labeller to see first.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from ..generate.answer import GENERATE_PROMPT_VERSION, GENERATION_MODEL
from ..generate.score import load_generation_artifact
from ..label.paths import ROOT
from ..llm.client import LLMClient
from .faithfulness import (
    JUDGE_MODEL,
    JUDGE_PROMPT_VERSION,
    judge_assertion,
    resolve_doc_texts,
    scope_ids,
    split_id_to_component_key,
)
from .score import FAITHFULNESS_ARTIFACT

TRAIN_ARTIFACT_TEMPLATE = ROOT / "data" / "faithfulness_train_{iteration}.json"
LABELSHEET_DIR = ROOT / "labeling"
LABELSHEET_TEMPLATE = LABELSHEET_DIR / "faithfulness_{scope}_labelsheet.jsonl"


@dataclass
class AssertionWork:
    """One assertion to judge: its text and the cited source ids."""

    index: int
    text: str
    source_ids: list[str]


@dataclass
class QuestionWork:
    """One scoped question: its split id, component key, and assertions."""

    question_id: str  # sealed judge-split id
    component_key: str  # generation-artifact key
    abstained: bool
    assertions: list[AssertionWork]


def build_scope_work(scope: str) -> list[QuestionWork]:
    """The per-question work for a scope, joined from the sealed split and answers."""
    artifact = load_generation_artifact()
    if artifact is None:
        raise FileNotFoundError("data/generation_outputs.json is required to run the judge")
    component = artifact.get("component", {})
    split_to_component = split_id_to_component_key()

    work: list[QuestionWork] = []
    for qid in scope_ids(scope):
        ckey = split_to_component[qid]
        ans = component.get(ckey)
        if ans is None:
            raise KeyError(f"no generation answer for {qid!r} (component key {ckey!r})")
        if ans.get("abstained"):
            work.append(QuestionWork(qid, ckey, abstained=True, assertions=[]))
            continue
        assertions = [
            AssertionWork(index=i, text=a["text"], source_ids=list(a.get("source_ids", [])))
            for i, a in enumerate(ans.get("assertions", []))
        ]
        work.append(QuestionWork(qid, ckey, abstained=False, assertions=assertions))
    return work


def _generation_provenance() -> dict[str, str]:
    artifact = load_generation_artifact() or {}
    return {
        "generation_model": artifact.get("model", GENERATION_MODEL),
        "generation_prompt_version": artifact.get("prompt_version", GENERATE_PROMPT_VERSION),
    }


# --- blind label sheet (no judge dependency) ------------------------------


def emit_labelsheet(scope: str, *, path: Optional[Path] = None) -> Path:
    """Write the blind hand-label sheet for a scope: assertions + cited source text.

    One JSONL row per assertion of each non-abstaining answer, carrying the cited
    document text so the human can judge without a database, and a null
    human_verdict for them to fill. No judge verdict is present or referenced, so
    this can (and should) be emitted before the judge run.
    """
    if path is None:
        path = Path(str(LABELSHEET_TEMPLATE).format(scope=scope))
    doc_texts = resolve_doc_texts()
    rows: list[dict[str, Any]] = []
    for q in build_scope_work(scope):
        if q.abstained:
            continue
        for a in q.assertions:
            rows.append(
                {
                    "question_id": q.question_id,
                    "component_key": q.component_key,
                    "assertion_index": a.index,
                    "assertion_text": a.text,
                    "cited_source_ids": a.source_ids,
                    "cited_source_texts": {sid: doc_texts.get(sid) for sid in a.source_ids},
                    "human_verdict": None,  # fill: supported | partially_supported | not_supported
                    "human_note": "",
                }
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows) + "\n",
        encoding="utf-8",
    )
    return path


# --- probe ----------------------------------------------------------------


def _cheapest_answerable(work: list[QuestionWork]) -> Optional[QuestionWork]:
    answerable = [q for q in work if not q.abstained and q.assertions]
    if not answerable:
        return None
    return min(answerable, key=lambda q: (len(q.assertions), q.question_id))


def run_probe(client: LLMClient, *, scope: str = "holdout") -> dict[str, Any]:
    """Judge one question's assertions, measure the cost, project the full scope.

    Does not run the full scope. The projection multiplies the measured
    per-assertion cost by the total assertions to judge in the scope.
    """
    work = build_scope_work(scope)
    total_assertions = sum(len(q.assertions) for q in work if not q.abstained)
    probe = _cheapest_answerable(work)
    if probe is None:
        raise ValueError(f"no answerable question in scope {scope!r} to probe")

    doc_texts = resolve_doc_texts()
    for a in probe.assertions:
        judge_assertion(
            question_key=probe.question_id,
            assertion_index=a.index,
            assertion_text=a.text,
            source_ids=a.source_ids,
            doc_texts=doc_texts,
            client=client,
        )
    measured = client.cumulative_cost_usd
    n_probe = len(probe.assertions)
    per_assertion = measured / n_probe if n_probe else 0.0
    projected = per_assertion * total_assertions

    return {
        "scope": scope,
        "probe_question": probe.question_id,
        "probe_assertions": n_probe,
        "measured_cost_usd": measured,
        "measured_cost_per_assertion_usd": per_assertion,
        "scope_assertions": total_assertions,
        "projected_scope_cost_usd": projected,
        "spend_cap_usd": client.spend_cap_usd,
        "cost_summary": client.cost_summary(),
    }


# --- scored run -----------------------------------------------------------


def build_artifact(scope: str, work: list[QuestionWork], verdicts_by_key) -> dict[str, Any]:
    """Assemble the committed judge artifact, keyed by sealed judge-split id."""
    questions: dict[str, Any] = {}
    for q in work:
        if q.abstained:
            questions[q.question_id] = {"abstained": True, "component_key": q.component_key}
            continue
        assertions = []
        for a in q.assertions:
            v = verdicts_by_key[(q.question_id, a.index)]
            assertions.append(
                {
                    "text": a.text,
                    "source_ids": a.source_ids,
                    "verdict": v.verdict,
                    "supporting_quote": v.supporting_quote,
                    "token_usage": v.token_usage,
                }
            )
        questions[q.question_id] = {
            "abstained": False,
            "component_key": q.component_key,
            "assertions": assertions,
        }
    return {
        "model": JUDGE_MODEL,
        "prompt_version": JUDGE_PROMPT_VERSION,
        "scope": scope,
        **_generation_provenance(),
        "questions": questions,
    }


def write_artifact(artifact: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_scope(client: LLMClient, *, scope: str, iteration: Optional[int] = None) -> dict[str, Any]:
    """Judge every assertion in a scope and write the artifact.

    holdout writes the committed data/faithfulness_outputs.json; train writes a
    gitignored data/faithfulness_train_{iteration}.json. The spend cap is enforced
    by the client before each call.
    """
    if scope == "holdout":
        out_path = FAITHFULNESS_ARTIFACT
    elif scope == "train":
        if iteration is None:
            raise ValueError("train run needs an iteration number for its artifact path")
        out_path = Path(str(TRAIN_ARTIFACT_TEMPLATE).format(iteration=iteration))
    else:
        raise ValueError(f"scope must be train or holdout, got {scope!r}")

    work = build_scope_work(scope)
    doc_texts = resolve_doc_texts()
    total = sum(len(q.assertions) for q in work if not q.abstained)
    verdicts_by_key = {}
    done = 0
    for q in work:
        for a in q.assertions:
            done += 1
            # Unbuffered [done/total] counter so a live judge run over the scope
            # shows progress rather than looking like a hang on the VPS.
            print(f"[{done}/{total}] judge {q.question_id}#{a.index}", file=sys.stderr, flush=True)
            verdicts_by_key[(q.question_id, a.index)] = judge_assertion(
                question_key=q.question_id,
                assertion_index=a.index,
                assertion_text=a.text,
                source_ids=a.source_ids,
                doc_texts=doc_texts,
                client=client,
            )

    artifact = build_artifact(scope, work, verdicts_by_key)
    write_artifact(artifact, out_path)
    return {"scope": scope, "path": str(out_path), "assertions": total, **client.cost_summary()}
