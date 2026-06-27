"""No-DB integrity guard for the frozen corpus snapshot.

Runs in `make check` with no database. It is the durable guard that the committed
snapshot, its manifest record, the contested-core candidates, and the illustrative
seed fixtures never drift apart: the snapshot is valid JSONL, its line count and
sha256 match the manifest, every row validates against DocumentSnapshot, and every
source_id referenced by the candidates and seed fixtures resolves to a document in
the frozen corpus.
"""

import importlib.util
import json
from pathlib import Path

from quorum.ingest.snapshot import DocumentSnapshot, sha256_file

ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT = ROOT / "data" / "corpus_snapshot.jsonl"
MANIFEST = ROOT / "data" / "snapshot_manifest.json"
EX = ROOT / "examples" / "quorum_v1"
FIX = EX / "fixtures"

_spec = importlib.util.spec_from_file_location("quorum_v1_models", EX / "models.py")
_models = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_models)


def _manifest() -> dict:
    return json.loads(MANIFEST.read_text())


def _snapshot_rows() -> list[DocumentSnapshot]:
    lines = [ln for ln in SNAPSHOT.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [DocumentSnapshot.model_validate_json(ln) for ln in lines]


def _snapshot_source_ids() -> set[str]:
    return {row.source_id for row in _snapshot_rows()}


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def test_manifest_marks_frozen():
    m = _manifest()
    assert m["frozen"] is True
    assert m["snapshot_file"] == "data/corpus_snapshot.jsonl"
    assert isinstance(m["snapshot_sha256"], str) and len(m["snapshot_sha256"]) == 64
    assert isinstance(m["document_count"], int) and m["document_count"] > 0


def test_snapshot_is_valid_jsonl_and_every_row_validates():
    rows = _snapshot_rows()
    assert len(rows) > 0
    # model_validate_json above already enforced the DocumentSnapshot schema.
    sources = {r.source for r in rows}
    assert sources <= {"openalex", "arxiv"}


def test_line_count_equals_manifest_document_count():
    lines = [ln for ln in SNAPSHOT.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == _manifest()["document_count"]


def test_file_sha256_matches_manifest():
    assert sha256_file(SNAPSHOT) == _manifest()["snapshot_sha256"]


def test_snapshot_rows_are_sorted_and_unique():
    rows = _snapshot_rows()
    keys = [(r.source, r.external_id) for r in rows]
    assert keys == sorted(keys)
    assert len(keys) == len(set(keys))


def test_core_candidate_source_ids_resolve_in_snapshot():
    snapshot_ids = _snapshot_source_ids()
    rows = _load_jsonl(EX / "core_candidates.jsonl")
    assert len(rows) >= 1
    missing = {row["source_id"] for row in rows} - snapshot_ids
    assert not missing, f"core candidates reference ids not in snapshot: {sorted(missing)}"


def test_seed_fixture_source_ids_resolve_in_snapshot():
    snapshot_ids = _snapshot_source_ids()
    referenced: set[str] = set()
    for row in _load_jsonl(FIX / "golden_seed.jsonl"):
        referenced.update(row["gold_sources"])
        referenced.update(claim["source_id"] for claim in row["gold_claims"])
    missing = referenced - snapshot_ids
    assert not missing, f"seed fixtures reference ids not in snapshot: {sorted(missing)}"


def test_core_template_source_ids_resolve_in_snapshot():
    """Once Roy's import populates the core templates, every source_id they cite
    must resolve in the frozen snapshot. Empty (pre-labeling) templates pass
    trivially, so this guard is live the moment the gold set lands."""
    snapshot_ids = _snapshot_source_ids()
    referenced: set[str] = set()
    for row in _load_jsonl(FIX / "golden_core_template.jsonl"):
        referenced.update(row["gold_sources"])
        referenced.update(row["answer_gold_citations"])
        referenced.update(claim["source_id"] for claim in row["gold_claims"])
    missing = referenced - snapshot_ids
    assert not missing, f"core templates reference ids not in snapshot: {sorted(missing)}"


def test_core_template_adversarial_claim_ids_resolve_to_golden_claims():
    """Every adversarial claim_id must name a claim defined in the golden template.
    Empty templates pass trivially; the check binds once the gold set is populated."""
    golden_claim_ids: set[str] = set()
    for row in _load_jsonl(FIX / "golden_core_template.jsonl"):
        golden_claim_ids.update(claim["claim_id"] for claim in row["gold_claims"])
    referenced: set[str] = set()
    for pair in _load_jsonl(FIX / "adversarial_core_template.jsonl"):
        referenced.add(pair["claim_a_id"])
        referenced.add(pair["claim_b_id"])
    missing = referenced - golden_claim_ids
    assert not missing, f"adversarial claim_ids not in golden claims: {sorted(missing)}"
