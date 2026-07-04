"""Human-validation gate: judge verdicts vs Roy's blind hand-labels.

Roy labels the holdout assertions against the same three-way schema, blind to the
judge (the label sheet is emitted before the holdout judge run and carries no
verdict column). This module scores raw agreement and Cohen's kappa between the
two, and applies the naming gate:

The number may be called "faithfulness" on public surfaces only if
raw agreement >= 0.85 AND kappa >= 0.7. Below that it is reported as
"judge-agreement" (an experiment) with the disagreement analysis, and the
faithfulness claim stays unclaimed. No exceptions.

No API call: both inputs are committed artifacts, so the number reproduces.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .faithfulness import VERDICTS

# The naming-gate thresholds (council-locked). Below either bar the judge number
# is published as judge-agreement, not faithfulness.
AGREEMENT_THRESHOLD = 0.85
KAPPA_THRESHOLD = 0.7


def cohen_kappa(
    judge: list[str], human: list[str], categories: tuple[str, ...] = VERDICTS
) -> float:
    """Cohen's kappa for two raters over a fixed category set.

    kappa = (po - pe) / (1 - pe), where po is observed agreement and pe is the
    agreement expected from the raters' marginal label frequencies. Returns 1.0
    for the degenerate perfect-agreement-with-no-variance case (pe == 1).
    """
    if len(judge) != len(human):
        raise ValueError("judge and human label lists must be the same length")
    n = len(judge)
    if n == 0:
        raise ValueError("no labelled assertions to compare")

    po = sum(1 for a, b in zip(judge, human) if a == b) / n
    pe = 0.0
    for c in categories:
        p_judge = sum(1 for x in judge if x == c) / n
        p_human = sum(1 for x in human if x == c) / n
        pe += p_judge * p_human
    if pe >= 1.0:
        return 1.0
    return (po - pe) / (1.0 - pe)


def _judge_labels(artifact: dict[str, Any]) -> dict[tuple[str, int], str]:
    """(question_id, assertion_index) -> judge verdict, over answered questions."""
    out: dict[tuple[str, int], str] = {}
    for qid, q in artifact.get("questions", {}).items():
        if q.get("abstained"):
            continue
        for i, a in enumerate(q.get("assertions", [])):
            out[(qid, i)] = a["verdict"]
    return out


def load_human_labels(path: Path) -> dict[tuple[str, int], str]:
    """Read Roy's filled label sheet (JSONL rows with a human_verdict field).

    Rows whose human_verdict is null/blank are skipped (unlabelled), so a partial
    hand-label sample is scored on its labelled subset. This is what supports the
    "all of them, or a random sample >= 50" wording of the gate.
    """
    labels: dict[tuple[str, int], str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        verdict = row.get("human_verdict")
        if verdict in (None, ""):
            continue
        if verdict not in VERDICTS:
            raise ValueError(f"human label {verdict!r} not in {VERDICTS}")
        labels[(row["question_id"], int(row["assertion_index"]))] = verdict
    return labels


def score_agreement(
    artifact: dict[str, Any], human_labels: dict[tuple[str, int], str]
) -> dict[str, Any]:
    """Raw agreement, kappa, the naming-gate verdict, and the disagreements."""
    judge = _judge_labels(artifact)
    keys = sorted(k for k in human_labels if k in judge)
    if not keys:
        raise ValueError("no overlap between human labels and judge verdicts")

    judge_seq = [judge[k] for k in keys]
    human_seq = [human_labels[k] for k in keys]
    n = len(keys)
    agree = sum(1 for a, b in zip(judge_seq, human_seq) if a == b)
    raw_agreement = agree / n
    kappa = cohen_kappa(judge_seq, human_seq)

    faithfulness_claimable = raw_agreement >= AGREEMENT_THRESHOLD and kappa >= KAPPA_THRESHOLD

    disagreements = [
        {"question_id": k[0], "assertion_index": k[1], "judge": judge[k], "human": human_labels[k]}
        for k in keys
        if judge[k] != human_labels[k]
    ]

    return {
        "n": n,
        "raw_agreement": raw_agreement,
        "kappa": kappa,
        "agreement_threshold": AGREEMENT_THRESHOLD,
        "kappa_threshold": KAPPA_THRESHOLD,
        "faithfulness_claimable": faithfulness_claimable,
        "public_metric_name": "faithfulness" if faithfulness_claimable else "judge-agreement",
        "disagreements": disagreements,
    }
