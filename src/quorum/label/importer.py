"""Strict, atomic worksheet importer.

Parses every worksheet and validates ALL of them before writing anything. On any
error it returns precise file + field messages and writes nothing. On success it
writes the two gold templates, namespacing claim_ids by question_id so they are
globally unique, and both templates validate against the eval's Pydantic models.

This is the single deterministic gate that keeps the hand-labeled gold set
consistent with the frozen corpus. It judges nothing about label content.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..ingest.snapshot import load_snapshot
from .paths import (
    ADVERSARIAL_TEMPLATE_PATH,
    GOLDEN_TEMPLATE_PATH,
    SNAPSHOT_PATH,
    WORKSHEETS_DIR,
    load_models,
)

REQUIRED_KEYS = {
    "question_id",
    "question",
    "candidates",
    "adversarial_pairs",
    "expert_confidence_rank",
    "expected_abstention",
}
POLARITIES = {"affirms", "denies", "qualifies"}
LABELS = {"contradicts", "agrees", "unrelated"}


@dataclass
class _Parsed:
    """One validated worksheet, ready to project into templates."""

    question_id: str
    question: str
    candidates: list[dict]  # each: {source_id, claims:[{claim_id, claim_text, polarity}]}
    adversarial_pairs: list[dict]
    expert_confidence_rank: list[str]
    expected_abstention: bool


@dataclass
class ImportResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    golden_written: int = 0
    adversarial_written: int = 0


def _validate_worksheet(path: Path, snapshot_ids: set[str], errors: list[str]) -> _Parsed | None:
    """Validate one worksheet. Append every problem found to `errors` and return a
    _Parsed only when the file is clean. Validation continues past the first error
    within a file so one run reports as much as possible."""
    where = path.name
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        errors.append(f"{where}: YAML does not parse: {exc}")
        return None

    if not isinstance(data, dict):
        errors.append(f"{where}: top level must be a mapping")
        return None

    missing = REQUIRED_KEYS - set(data)
    if missing:
        errors.append(f"{where}: missing required keys: {sorted(missing)}")
        return None

    ok = True
    question_id = data["question_id"]
    if not isinstance(question_id, str) or not question_id:
        errors.append(f"{where}: question_id must be a non-empty string")
        ok = False
        question_id = path.stem
    elif question_id != path.stem:
        errors.append(
            f"{where}: question_id '{question_id}' must match filename stem '{path.stem}'"
        )
        ok = False

    if not isinstance(data["question"], str) or not data["question"].strip():
        errors.append(f"{where}: question must be a non-empty string")
        ok = False

    candidates = data["candidates"]
    if not isinstance(candidates, list):
        errors.append(f"{where}: candidates must be a list")
        return None

    seen_claim_ids: set[str] = set()
    all_claim_ids: list[str] = []
    norm_candidates: list[dict] = []
    for i, cand in enumerate(candidates):
        cwhere = f"{where}: candidates[{i}]"
        if not isinstance(cand, dict):
            errors.append(f"{cwhere}: must be a mapping")
            ok = False
            continue
        source_id = cand.get("source_id")
        if not isinstance(source_id, str) or not source_id:
            errors.append(f"{cwhere}: source_id must be a non-empty string")
            ok = False
        elif source_id not in snapshot_ids:
            errors.append(f"{cwhere}: source_id '{source_id}' not in frozen snapshot")
            ok = False
        claims = cand.get("claims", [])
        if not isinstance(claims, list):
            errors.append(f"{cwhere}: claims must be a list")
            ok = False
            claims = []
        norm_claims: list[dict] = []
        for j, claim in enumerate(claims):
            jwhere = f"{cwhere}.claims[{j}]"
            if not isinstance(claim, dict):
                errors.append(f"{jwhere}: must be a mapping")
                ok = False
                continue
            claim_id = claim.get("claim_id")
            if not isinstance(claim_id, str) or not claim_id:
                errors.append(f"{jwhere}: claim_id must be a non-empty string")
                ok = False
            elif ":" in claim_id:
                # ':' is the namespacing separator; allowing it in a local id would
                # let two questions collide after namespacing.
                errors.append(f"{jwhere}: claim_id '{claim_id}' must not contain ':'")
                ok = False
            else:
                if claim_id in seen_claim_ids:
                    errors.append(f"{jwhere}: duplicate claim_id '{claim_id}' within file")
                    ok = False
                seen_claim_ids.add(claim_id)
                all_claim_ids.append(claim_id)
            claim_text = claim.get("claim_text")
            if not isinstance(claim_text, str) or not claim_text.strip():
                errors.append(f"{jwhere}: claim_text must be a non-empty string")
                ok = False
            polarity = claim.get("polarity")
            if polarity not in POLARITIES:
                errors.append(f"{jwhere}: polarity '{polarity}' not in {sorted(POLARITIES)}")
                ok = False
            norm_claims.append(
                {"claim_id": claim_id, "claim_text": claim_text, "polarity": polarity}
            )
        norm_candidates.append({"source_id": source_id, "claims": norm_claims})

    defined_ids = set(all_claim_ids)
    pairs = data["adversarial_pairs"]
    norm_pairs: list[dict] = []
    if not isinstance(pairs, list):
        errors.append(f"{where}: adversarial_pairs must be a list")
        ok = False
        pairs = []
    seen_pairs: set[frozenset[str]] = set()
    for i, pair in enumerate(pairs):
        pwhere = f"{where}: adversarial_pairs[{i}]"
        if not isinstance(pair, dict):
            errors.append(f"{pwhere}: must be a mapping")
            ok = False
            continue
        a = pair.get("claim_a_id")
        b = pair.get("claim_b_id")
        label = pair.get("label")
        for side, value in (("claim_a_id", a), ("claim_b_id", b)):
            if value not in defined_ids:
                errors.append(f"{pwhere}: {side} '{value}' is not a claim_id defined in this file")
                ok = False
        if label not in LABELS:
            errors.append(f"{pwhere}: label '{label}' not in {sorted(LABELS)}")
            ok = False
        if a == b:
            errors.append(f"{pwhere}: self-pair (claim_a_id == claim_b_id)")
            ok = False
        elif isinstance(a, str) and isinstance(b, str):
            key = frozenset((a, b))
            if key in seen_pairs:
                errors.append(f"{pwhere}: duplicate unordered pair ({a}, {b})")
                ok = False
            seen_pairs.add(key)
        norm_pairs.append({"claim_a_id": a, "claim_b_id": b, "label": label})

    rank = data["expert_confidence_rank"]
    if not isinstance(rank, list):
        errors.append(f"{where}: expert_confidence_rank must be a list")
        ok = False
    else:
        rank_set = set(rank)
        if len(rank) != len(rank_set):
            errors.append(f"{where}: expert_confidence_rank has duplicate entries")
            ok = False
        extra = rank_set - defined_ids
        absent = defined_ids - rank_set
        if extra or absent:
            errors.append(
                f"{where}: expert_confidence_rank must be a permutation of every claim_id; "
                f"extra={sorted(extra)} missing={sorted(absent)}"
            )
            ok = False

    abstention = data["expected_abstention"]
    if not isinstance(abstention, bool):
        errors.append(f"{where}: expected_abstention must be a bool")
        ok = False

    # A non-abstaining question must rest on at least one claim. Without this an
    # unfilled worksheet would import as a confident GoldenRow with no claims and no
    # citations, which is exactly the uncited-confident-answer failure the gold set
    # exists to catch. (Abstention with zero claims is fine: the corpus said nothing.)
    if abstention is False and not all_claim_ids:
        errors.append(
            f"{where}: expected_abstention is false but the worksheet defines no claims; "
            "add at least one claim or set expected_abstention: true"
        )
        ok = False

    if not ok:
        return None
    return _Parsed(
        question_id=question_id,
        question=data["question"],
        candidates=norm_candidates,
        adversarial_pairs=norm_pairs,
        expert_confidence_rank=list(rank),
        expected_abstention=abstention,
    )


def _ns(question_id: str, local_id: str) -> str:
    """Namespace a worksheet-local claim_id so it is globally unique."""
    return f"{question_id}:{local_id}"


def _build_templates(parsed: list[_Parsed], models) -> tuple[list, list]:
    """Project validated worksheets into GoldenRow and AdversarialPair model
    instances, namespacing claim_ids by question_id for global uniqueness."""
    golden_rows = []
    adversarial_pairs = []
    for ws in parsed:
        qid = ws.question_id
        gold_claims = []
        gold_sources: list[str] = []
        for cand in ws.candidates:
            if not cand["claims"]:
                continue
            if cand["source_id"] not in gold_sources:
                gold_sources.append(cand["source_id"])
            for claim in cand["claims"]:
                gold_claims.append(
                    models.Claim(
                        claim_id=_ns(qid, claim["claim_id"]),
                        claim_text=claim["claim_text"],
                        source_id=cand["source_id"],
                        polarity=claim["polarity"],
                    )
                )
        golden_rows.append(
            models.GoldenRow(
                question=ws.question,
                gold_sources=gold_sources,
                gold_claims=gold_claims,
                answer_gold_citations=list(gold_sources),
                expert_confidence_rank=[_ns(qid, c) for c in ws.expert_confidence_rank],
                expected_abstention=ws.expected_abstention,
            )
        )
        for pair in ws.adversarial_pairs:
            adversarial_pairs.append(
                models.AdversarialPair(
                    claim_a_id=_ns(qid, pair["claim_a_id"]),
                    claim_b_id=_ns(qid, pair["claim_b_id"]),
                    label=pair["label"],
                )
            )
    return golden_rows, adversarial_pairs


def _serialize_jsonl(rows: list) -> str:
    return "".join(row.model_dump_json() + "\n" for row in rows)


def _write_atomic(path: Path, text: str) -> None:
    """Write via a sibling temp file then os.replace, so a crash mid-write leaves
    the existing file intact rather than truncated."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def import_worksheets(
    *,
    worksheet_dir: Path = WORKSHEETS_DIR,
    snapshot_path: Path = SNAPSHOT_PATH,
    golden_out: Path = GOLDEN_TEMPLATE_PATH,
    adversarial_out: Path = ADVERSARIAL_TEMPLATE_PATH,
) -> ImportResult:
    """Validate every worksheet and, only if all are clean, write both templates.
    Atomic: on any error nothing is written."""
    errors: list[str] = []
    paths = sorted(worksheet_dir.glob("*.yaml"))
    if not paths:
        errors.append(f"no worksheets found in {worksheet_dir}")
        return ImportResult(ok=False, errors=errors)

    snapshot_ids = {row.source_id for row in load_snapshot(snapshot_path)}

    parsed: list[_Parsed] = []
    seen_qids: dict[str, str] = {}
    for path in paths:
        result = _validate_worksheet(path, snapshot_ids, errors)
        if result is not None:
            if result.question_id in seen_qids:
                errors.append(
                    f"{path.name}: question_id '{result.question_id}' already used by "
                    f"{seen_qids[result.question_id]}"
                )
            else:
                seen_qids[result.question_id] = path.name
                parsed.append(result)

    if errors:
        return ImportResult(ok=False, errors=errors)

    models = load_models()
    try:
        golden_rows, adversarial_pairs = _build_templates(parsed, models)
    except Exception as exc:  # a model validation failure should still write nothing
        errors.append(f"template build failed schema validation: {exc}")
        return ImportResult(ok=False, errors=errors)

    # Serialize both bodies before writing either, then replace back to back, so the
    # two templates do not diverge on disk if something fails between them.
    golden_text = _serialize_jsonl(golden_rows)
    adversarial_text = _serialize_jsonl(adversarial_pairs)
    _write_atomic(golden_out, golden_text)
    _write_atomic(adversarial_out, adversarial_text)
    return ImportResult(
        ok=True,
        golden_written=len(golden_rows),
        adversarial_written=len(adversarial_pairs),
    )
