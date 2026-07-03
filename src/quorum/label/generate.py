"""Worksheet generator: one YAML worksheet per contested question.

Reads the frozen snapshot (for abstracts and titles) and the contested-core
candidates directly from committed files, no database. Emits one worksheet per
question, pre-populated with each candidate's source_id, title, and full abstract
and empty slots for Roy to fill. Deterministic: candidate order follows the
committed candidates file, abstracts come from the byte-stable snapshot.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from ..ingest.snapshot import load_snapshot
from .paths import CORE_CANDIDATES_PATH, SNAPSHOT_PATH, WORKSHEETS_DIR


def _load_candidates(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _group_by_question(candidates: list[dict]) -> dict[str, dict]:
    """Group candidates by question_id, preserving first-seen order of both the
    questions and the candidates within each question."""
    grouped: dict[str, dict] = {}
    for cand in candidates:
        qid = cand["question_id"]
        bucket = grouped.setdefault(qid, {"question": cand["question"], "candidates": []})
        bucket["candidates"].append(cand)
    return grouped


def _dq(value: str) -> str:
    """A JSON double-quoted string is a valid YAML double-quoted flow scalar."""
    return json.dumps(value, ensure_ascii=False)


def _block_scalar(text: str, indent: int) -> str:
    """Render text as a literal block scalar body indented by `indent` spaces.

    Each line is right-stripped so the emitted file carries no trailing
    whitespace (which pre-commit would otherwise rewrite)."""
    pad = " " * indent
    lines = text.split("\n")
    return "\n".join(f"{pad}{ln}".rstrip() for ln in lines)


def render_worksheet(
    question_id: str, question: str, candidates: list[dict], abstracts: dict
) -> str:
    """Render one worksheet to YAML text. `candidates` are dicts with source_id and
    title; `abstracts` maps source_id to the snapshot abstract."""
    out: list[str] = []
    out.append(f"question_id: {question_id}")
    out.append(f"question: {_dq(question)}")
    out.append("# For each candidate: read the abstract, write 1-3 atomic claims it makes about")
    out.append("# the question. claim_id unique within THIS file (e.g. ct1, ct2).")
    out.append("# polarity = affirms | denies | qualifies.")
    out.append("candidates:")
    for cand in candidates:
        source_id = cand["source_id"]
        out.append(f"  - source_id: {source_id}")
        out.append(f"    title: {_dq(cand['title'])}")
        out.append("    abstract: |")
        out.append(_block_scalar(abstracts[source_id], indent=6))
        out.append("    claims: []          # FILL: [{claim_id, claim_text, polarity}]")
    out.append(
        "# Contradiction pairs across the claims you wrote above (any candidate, this file)."
    )
    out.append("# label = contradicts | agrees | unrelated. List only pairs you assessed.")
    out.append("adversarial_pairs: []   # FILL: [{claim_a_id, claim_b_id, label}]")
    out.append("# Rank ALL claim_ids in this file most-to-least confident (your expert judgment).")
    out.append("expert_confidence_rank: []   # FILL: [claim_id, ...]")
    out.append("# true if the corpus does not support a confident answer.")
    out.append("expected_abstention: false")
    return "\n".join(out) + "\n"


def generate_worksheets(
    *,
    candidates_path: Path = CORE_CANDIDATES_PATH,
    snapshot_path: Path = SNAPSHOT_PATH,
    out_dir: Path = WORKSHEETS_DIR,
) -> tuple[list[Path], list[Path]]:
    """Write one empty worksheet per contested question. Returns (written, skipped)
    paths, each sorted by question_id.

    Non-destructive: a question whose worksheet file already exists is skipped, so a
    re-run never overwrites a worksheet a labeler has filled in. To regenerate one,
    delete its file first. Raises if a candidate source_id is missing from the
    snapshot (the snapshot test guards this, but the generator fails loud too)."""
    snapshot = {row.source_id: row for row in load_snapshot(snapshot_path)}
    candidates = _load_candidates(candidates_path)
    missing = sorted({c["source_id"] for c in candidates} - set(snapshot))
    if missing:
        raise ValueError(f"candidate source_ids not in snapshot: {missing}")

    grouped = _group_by_question(candidates)
    out_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    skipped: list[Path] = []
    for question_id in sorted(grouped):
        path = out_dir / f"{question_id}.yaml"
        if path.exists():
            skipped.append(path)
            continue
        bucket = grouped[question_id]
        cands = [
            {"source_id": c["source_id"], "title": snapshot[c["source_id"]].title}
            for c in bucket["candidates"]
        ]
        abstracts = {
            c["source_id"]: snapshot[c["source_id"]].abstract for c in bucket["candidates"]
        }
        text = render_worksheet(question_id, bucket["question"], cands, abstracts)
        # Defensive: a worksheet that does not round-trip through the YAML parser is
        # a generator bug, not something to ship.
        yaml.safe_load(text)
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written, skipped
