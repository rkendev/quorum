"""Recompute the two generation metrics from data/generation_outputs.json.

Both scorers read the structured answers from the committed artifact and reload
the truth (the corpus source ids from the frozen snapshot, the abstention labels
from the gold) rather than trusting the artifact for it. No API call, no
database, so the numbers reproduce exactly the way the Phase 2 and Phase 3
scorers do.

- citation-coverage: over the cited (non-abstaining component) questions, the
  fraction of answer assertions whose every source_id resolves to a real corpus
  source. Gated.
- abstention-correctness: the system abstains exactly on the gold abstention
  questions and answers the rest. Gated as of v1.1 (7 abstention positives).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from ..label.paths import ROOT
from ..reasoning.corpus import load_doc_texts
from ..reasoning.evaluate import load_gold_rows

GENERATION_ARTIFACT = ROOT / "data" / "generation_outputs.json"


def load_generation_artifact(path: Path = GENERATION_ARTIFACT) -> Optional[dict[str, Any]]:
    """Read the committed generation artifact, or None if it is not present."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def resolvable_corpus_sources() -> set[str]:
    """Every source_id in the frozen corpus snapshot.

    A source_id resolves if it names a real document in the snapshot; the gold
    sources are a subset, so this is the 'real corpus/gold source' set.
    """
    return set(load_doc_texts().keys())


def _component_answers(artifact: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return artifact.get("component", {})


def score_citation_coverage(
    artifact: dict[str, Any], resolvable: Optional[set[str]] = None
) -> dict[str, Any]:
    """Fraction of cited-question assertions whose source_ids all resolve.

    Computed over the component answers that did not abstain. An assertion is
    covered when it carries at least one source_id and every source_id resolves
    to a real corpus source. Coverage is covered / total assertions; the
    no-assertion case is reported as coverage 1.0 with zero assertions, so an
    all-abstaining artifact does not read as a coverage failure (abstention
    correctness is the metric that judges that).
    """
    if resolvable is None:
        resolvable = resolvable_corpus_sources()

    total = 0
    covered = 0
    per_question: dict[str, dict[str, int]] = {}
    for qk, ans in sorted(_component_answers(artifact).items()):
        if ans.get("abstained"):
            continue
        q_total = 0
        q_covered = 0
        for a in ans.get("assertions", []):
            sids = a.get("source_ids", [])
            q_total += 1
            if sids and all(s in resolvable for s in sids):
                q_covered += 1
        per_question[qk] = {"assertions": q_total, "covered": q_covered}
        total += q_total
        covered += q_covered

    coverage = 1.0 if total == 0 else covered / total
    return {
        "coverage": coverage,
        "assertions": total,
        "covered": covered,
        "per_question": per_question,
    }


def score_abstention_correctness(
    artifact: dict[str, Any], gold_rows: Optional[list[Any]] = None
) -> dict[str, Any]:
    """Does the system abstain exactly where the gold says it should?

    The expected-abstention label is reloaded from the gold; the actual decision
    is read from the component answers. Correct when the two agree per question.
    """
    if gold_rows is None:
        gold_rows = load_gold_rows()
    answers = _component_answers(artifact)

    per_question: dict[str, dict[str, Any]] = {}
    correct = 0
    for row in gold_rows:
        qk = row.question_key
        expected = bool(row.expected_abstention)
        ans = answers.get(qk)
        actual = bool(ans.get("abstained")) if ans else None
        ok = actual is not None and actual == expected
        per_question[qk] = {"expected": expected, "actual": actual, "correct": ok}
        if ok:
            correct += 1

    total = len(gold_rows)
    return {
        "correct": correct,
        "total": total,
        "accuracy": (correct / total) if total else 0.0,
        "per_question": per_question,
    }


def score_generation(
    artifact: dict[str, Any], resolvable: Optional[set[str]] = None
) -> dict[str, Any]:
    """Both generation metrics from one artifact, no API."""
    return {
        "model": artifact.get("model"),
        "prompt_version": artifact.get("prompt_version"),
        "abstention_confidence_threshold": artifact.get("abstention_confidence_threshold"),
        "citation_coverage": score_citation_coverage(artifact, resolvable),
        "abstention_correctness": score_abstention_correctness(artifact),
    }
