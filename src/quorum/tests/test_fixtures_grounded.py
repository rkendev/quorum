"""Fixture grounding: every seed source_id resolves to a real ingested document.

Double-gated: skipped when DATABASE_URL is unset, and skipped when the climate
snapshot is not present in the database (so CI, whose Postgres service holds only
the migration and the integration mini-corpus, skips it). Run locally after a
full ingest, it guards the illustrative seeds against drifting away from the real
corpus before Phase 3 wires generation.
"""

import importlib.util
import json
import os
from pathlib import Path

import pytest
from sqlalchemy import func, select

from quorum.db.models import Document
from quorum.db.session import make_engine, make_sessionmaker

ROOT = Path(__file__).resolve().parents[3]
EX = ROOT / "examples" / "quorum_v1"
FIX = EX / "fixtures"
SNAPSHOT = "2026-06-27-climate-v1"

pytestmark = pytest.mark.skipif(
    not os.environ.get("DATABASE_URL"), reason="DATABASE_URL not set; grounding test skipped"
)

_spec = importlib.util.spec_from_file_location("quorum_v1_models", EX / "models.py")
models = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(models)


def _fixture_source_ids() -> set[str]:
    ids: set[str] = set()
    for row in (FIX / "golden_seed.jsonl").read_text().splitlines():
        if not row.strip():
            continue
        golden = json.loads(row)
        ids.update(golden["gold_sources"])
        ids.update(c["source_id"] for c in golden["gold_claims"])
    return ids


def test_seed_source_ids_resolve_to_real_documents():
    engine = make_engine()
    Session_ = make_sessionmaker(engine)
    with Session_() as session:
        present = session.scalar(
            select(func.count()).select_from(Document).where(Document.snapshot_id == SNAPSHOT)
        )
        if not present:
            pytest.skip(f"climate snapshot {SNAPSHOT} not loaded; run a full ingest first")

        missing = []
        for source_id in sorted(_fixture_source_ids()):
            source, _, external_id = source_id.partition(":")
            found = session.scalar(
                select(Document.id).where(
                    Document.source == source, Document.external_id == external_id
                )
            )
            if found is None:
                missing.append(source_id)
        assert not missing, f"seed source_ids not in corpus: {missing}"
