"""Contested-core candidate selection (a selection AID, not ground truth).

For each contested question we find documents with high topical overlap but
opposing stance signals, using a cheap lexical heuristic. The output is a set of
candidate pairs grouped by question for Roy to hand-label. Nothing here is a
label: stance is a weak signal only used to surface plausibly-opposing documents.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db.models import Document

# Each contested question carries topical terms plus weak pro/con stance lexicons.
# The lexicons only bias which documents look like they might disagree; they do
# not assign a stance label to any document.
CONTESTED_QUESTIONS: list[dict] = [
    {
        "id": "carbon_tax_effectiveness",
        "question": "Does a carbon tax measurably reduce emissions?",
        "topical": ["carbon tax", "carbon pricing", "emission", "co2"],
        "pro": ["reduc", "effective", "decline", "lower", "cut", "decrease"],
        "con": ["no effect", "ineffective", "limited", "negligible", "small", "no significant"],
    },
    {
        "id": "nuclear_decarbonization",
        "question": "Is nuclear power necessary for deep decarbonization?",
        "topical": ["nuclear", "decarboniz", "low-carbon", "baseload"],
        "pro": ["necessary", "essential", "needed", "key role", "cost-effective"],
        "con": ["not needed", "unnecessary", "too expensive", "without nuclear", "renewable-only"],
    },
    {
        "id": "renewable_grid_reliability",
        "question": "Can high-renewable grids stay reliable despite intermittency?",
        "topical": ["renewable", "grid", "intermitten", "reliability", "variable"],
        "pro": ["reliable", "feasible", "stable", "can meet", "sufficient"],
        "con": ["unreliable", "challenge", "risk", "shortfall", "insufficient", "blackout"],
    },
    {
        "id": "ccs_cost_effectiveness",
        "question": "Is carbon capture and storage cost-effective at scale?",
        "topical": ["carbon capture", "ccs", "sequestration", "storage"],
        "pro": ["cost-effective", "viable", "promising", "economic", "scalable"],
        "con": ["expensive", "costly", "not viable", "uneconomic", "limited"],
    },
    {
        "id": "ev_lifecycle_emissions",
        "question": "Do electric vehicles cut lifecycle emissions versus combustion?",
        "topical": ["electric vehicle", " ev ", "lifecycle", "life cycle", "battery"],
        "pro": ["lower emission", "reduc", "cleaner", "benefit", "less carbon"],
        "con": ["higher emission", "no benefit", "depends on grid", "comparable", "offset"],
    },
]


@dataclass
class CoreCandidate:
    question_id: str
    question: str
    source_id: str
    source: str
    title: str
    topical_score: int
    stance_signal: str  # "pro" | "con" | "mixed"
    note: str


def _count_hits(haystack: str, needles: list[str]) -> int:
    return sum(haystack.count(n) for n in needles)


def _stance(haystack: str, q: dict) -> tuple[str, int, int]:
    pro = _count_hits(haystack, q["pro"])
    con = _count_hits(haystack, q["con"])
    if pro > con:
        return "pro", pro, con
    if con > pro:
        return "con", pro, con
    return "mixed", pro, con


def select_candidates(session: Session, per_question: int = 10) -> dict[str, list[CoreCandidate]]:
    """Return up to `per_question` candidates per contested question, balanced
    across pro and con stance signals where possible."""
    docs = session.scalars(select(Document)).all()
    grouped: dict[str, list[CoreCandidate]] = {}
    for q in CONTESTED_QUESTIONS:
        scored: list[tuple[int, str, CoreCandidate]] = []
        for doc in docs:
            hay = f"{doc.title}\n{doc.abstract}".lower()
            topical = _count_hits(hay, q["topical"])
            if topical < 1:
                continue
            stance, pro, con = _stance(hay, q)
            scored.append(
                (
                    topical,
                    stance,
                    CoreCandidate(
                        question_id=q["id"],
                        question=q["question"],
                        source_id=f"{doc.source}:{doc.external_id}",
                        source=doc.source,
                        title=doc.title,
                        topical_score=topical,
                        stance_signal=stance,
                        note="heuristic selection aid; stance is a weak signal, not a label",
                    ),
                )
            )
        # Prefer documents that show a stance signal, balancing pro and con so the
        # candidate set is likely to contain genuine disagreement to label.
        pros = sorted((c for t, s, c in scored if s == "pro"), key=lambda c: -c.topical_score)
        cons = sorted((c for t, s, c in scored if s == "con"), key=lambda c: -c.topical_score)
        mixed = sorted((c for t, s, c in scored if s == "mixed"), key=lambda c: -c.topical_score)
        picks: list[CoreCandidate] = []
        half = per_question // 2
        picks.extend(pros[:half])
        picks.extend(cons[:half])
        if len(picks) < per_question:
            picks.extend(mixed[: per_question - len(picks)])
        grouped[q["id"]] = picks[:per_question]
    return grouped


def write_candidates(grouped: dict[str, list[CoreCandidate]], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [c for cands in grouped.values() for c in cands]
    with out_path.open("w", encoding="utf-8") as fh:
        for cand in rows:
            fh.write(json.dumps(asdict(cand), ensure_ascii=False) + "\n")
    return len(rows)
