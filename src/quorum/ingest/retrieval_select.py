"""Retrieval-backed contested-core candidate selection (v1.1 gold expansion).

For each new contested question we draw the top-N sources from the hybrid
retriever (dense + sparse, fused by RRF, diversified by MMR) as label candidates.
This is the pool the T-prompt asks for: it surfaces the most retrievable sources
for a question and leaves every judgment to the human labeler.

It differs from ingest/core_select.py on purpose. That path is a lexical
topical-plus-stance heuristic pinned to the five Phase 1 questions; it balances
pro and con signals. This path is stance-neutral (stance_signal is always
"mixed") and question-agnostic, so it scales to arbitrary new questions without a
hand-tuned lexicon. Nothing here is a label: topical_score records the pool rank,
not a relevance judgment, and the note marks every row as a retrieval candidate.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import yaml
from sqlalchemy.orm import Session

from ..retrieval.dense import N_DENSE
from ..retrieval.pipeline import retrieve
from ..retrieval.sparse import N_SPARSE
from .core_select import CoreCandidate

# Marks every row this module writes, so a reviewer (and the seed-vs-gold tests)
# can tell a retrieval-pool candidate from a lexical one at a glance.
POOL_NOTE = (
    "hybrid-retrieval pool candidate (top-N by RRF then MMR); topical_score is the "
    "pool rank, higher is retrieved earlier; stance not assessed"
)

# Over-fetch beyond per_question so source-level dedup can still reach the target
# even when a few documents contribute more than one chunk.
POOL_FETCH_MARGIN = 25

# Abstention-tier questions are near-empty gold by construction, so a full pool is
# labeling load with no payoff. Cap their worksheet to the top of the pool; the
# labeler confirms nothing corroborates and sets expected_abstention.
ABSTENTION_POOL_CAP = 15

VALID_TIERS = {"contested", "abstention", "rank_probe"}


def select_retrieval_candidates(
    session: Session, questions: list[dict], per_question: int = 50
) -> dict[str, list[CoreCandidate]]:
    """Return up to `per_question` unique-source candidates per question, in
    retrieval order (abstention-tier questions are capped at ABSTENTION_POOL_CAP).
    `questions` items carry at least `id` and `question`; `tier` is honored if set."""
    deep = max(N_DENSE, N_SPARSE, per_question * 2)
    grouped: dict[str, list[CoreCandidate]] = {}
    for q in questions:
        limit = ABSTENTION_POOL_CAP if q.get("tier") == "abstention" else per_question
        results = retrieve(
            q["question"],
            k_out=per_question + POOL_FETCH_MARGIN,
            n_dense=deep,
            n_sparse=deep,
            session=session,
        )
        picked = []
        seen: set[str] = set()
        for r in results:
            if r.source_id in seen:
                continue
            seen.add(r.source_id)
            picked.append(r)
            if len(picked) >= limit:
                break
        n = len(picked)
        cands = [
            CoreCandidate(
                question_id=q["id"],
                question=q["question"],
                source_id=r.source_id,
                source=r.source_id.split(":", 1)[0],
                title=r.title,
                topical_score=n - rank + 1,
                stance_signal="mixed",
                note=POOL_NOTE,
            )
            for rank, r in enumerate(picked, start=1)
        ]
        grouped[q["id"]] = cands
    return grouped


def load_new_questions(path: Path) -> list[dict]:
    """Read the new-question definitions (a YAML list of {id, question, tier}).

    Validates shape and tier so a typo fails here rather than downstream. The 5
    Phase 1 questions are not listed here; this file only carries v1.1 additions."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path}: expected a non-empty YAML list of questions")
    seen: set[str] = set()
    out: list[dict] = []
    for i, row in enumerate(data):
        where = f"{path}: questions[{i}]"
        if not isinstance(row, dict):
            raise ValueError(f"{where}: must be a mapping")
        qid = row.get("id")
        question = row.get("question")
        tier = row.get("tier")
        if not isinstance(qid, str) or not qid or ":" in qid:
            raise ValueError(f"{where}: id must be a non-empty string without ':'")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{where}: question must be a non-empty string")
        if tier not in VALID_TIERS:
            raise ValueError(f"{where}: tier '{tier}' not in {sorted(VALID_TIERS)}")
        if qid in seen:
            raise ValueError(f"{where}: duplicate id '{qid}'")
        seen.add(qid)
        out.append({"id": qid, "question": question.strip(), "tier": tier})
    return out


def merge_and_write(grouped_new: dict[str, list[CoreCandidate]], out_path: Path) -> int:
    """Append the new questions' pools to the existing candidates file, preserving
    every existing row byte-for-byte. Raises on a question_id already present so a
    re-run cannot silently duplicate or reorder the Phase 1 block.

    Returns the total row count after the merge."""
    out_path = Path(out_path)
    existing_text = out_path.read_text(encoding="utf-8") if out_path.exists() else ""
    existing_ids = {
        json.loads(ln)["question_id"] for ln in existing_text.splitlines() if ln.strip()
    }
    collisions = sorted(existing_ids & set(grouped_new))
    if collisions:
        raise ValueError(f"question_id already present in {out_path.name}: {collisions}")

    new_lines = [
        json.dumps(asdict(c), ensure_ascii=False) for cands in grouped_new.values() for c in cands
    ]
    body = existing_text
    if body and not body.endswith("\n"):
        body += "\n"
    body += "".join(line + "\n" for line in new_lines)
    out_path.write_text(body, encoding="utf-8")
    return len([ln for ln in body.splitlines() if ln.strip()])
