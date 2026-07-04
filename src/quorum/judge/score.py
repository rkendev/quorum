"""Recompute the faithfulness metric from data/faithfulness_outputs.json.

Reads the committed judge verdicts and recomputes the number with no API call, so
it reproduces bit-stably the way the retrieval, reasoning, and generation scorers
do. Scoring is STRICT: partially_supported counts against the headline
faithfulness, and the partial rate is reported separately.

faithfulness = supported / total assertions, over the cited (non-abstaining)
answers in the artifact. Per question and mean (macro over questions) are also
reported. An abstaining answer contributes no assertions, so it does not move the
number; the all-abstaining case reads as faithfulness 1.0 over zero assertions,
mirroring the citation-coverage convention.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from ..label.paths import ROOT
from .faithfulness import VERDICTS

FAITHFULNESS_ARTIFACT = ROOT / "data" / "faithfulness_outputs.json"


def load_faithfulness_artifact(path: Path = FAITHFULNESS_ARTIFACT) -> Optional[dict[str, Any]]:
    """Read the committed faithfulness artifact, or None if it is not present."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _ratio(numerator: int, denominator: int) -> float:
    return 1.0 if denominator == 0 else numerator / denominator


def score_faithfulness(artifact: dict[str, Any]) -> dict[str, Any]:
    """Strict faithfulness plus the partial rate, per question and mean.

    Pure given the artifact: every number comes from the recorded verdicts, so the
    same artifact gives the same result on every call.
    """
    questions: dict[str, dict[str, Any]] = artifact.get("questions", {})

    total = 0
    counts = {v: 0 for v in VERDICTS}
    per_question: dict[str, dict[str, Any]] = {}
    answered = 0
    abstained = 0
    per_question_faithfulness: list[float] = []

    for qid in sorted(questions):
        q = questions[qid]
        if q.get("abstained"):
            abstained += 1
            per_question[qid] = {"abstained": True}
            continue
        answered += 1
        q_counts = {v: 0 for v in VERDICTS}
        for a in q.get("assertions", []):
            verdict = a.get("verdict")
            if verdict not in VERDICTS:
                raise ValueError(f"{qid}: unknown verdict {verdict!r} in faithfulness artifact")
            q_counts[verdict] += 1
        q_total = sum(q_counts.values())
        q_faith = _ratio(q_counts["supported"], q_total)
        per_question[qid] = {
            "abstained": False,
            "assertions": q_total,
            "supported": q_counts["supported"],
            "partially_supported": q_counts["partially_supported"],
            "not_supported": q_counts["not_supported"],
            "faithfulness": q_faith,
        }
        per_question_faithfulness.append(q_faith)
        for v in VERDICTS:
            counts[v] += q_counts[v]
        total += q_total

    mean_per_question = (
        sum(per_question_faithfulness) / len(per_question_faithfulness)
        if per_question_faithfulness
        else 1.0
    )

    return {
        "model": artifact.get("model"),
        "prompt_version": artifact.get("prompt_version"),
        "scope": artifact.get("scope"),
        "faithfulness": _ratio(counts["supported"], total),
        "partial_rate": _ratio(counts["partially_supported"], total),
        "not_supported_rate": _ratio(counts["not_supported"], total),
        "assertions": total,
        "supported": counts["supported"],
        "partially_supported": counts["partially_supported"],
        "not_supported": counts["not_supported"],
        "answered_questions": answered,
        "abstained_questions": abstained,
        "mean_per_question": mean_per_question,
        "per_question": per_question,
    }
