"""Validate the illustrative eval seed rows against the Pydantic source of truth."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EX = ROOT / "examples" / "quorum_v1"

_spec = importlib.util.spec_from_file_location("quorum_v1_models", EX / "models.py")
models = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(models)


def _load(name: str):
    lines = (EX / "fixtures" / name).read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_golden_seed_rows_validate():
    rows = _load("golden_seed.jsonl")
    assert len(rows) >= 2
    for row in rows:
        golden = models.GoldenRow.model_validate(row)
        gold_sources = set(golden.gold_sources)
        claim_ids = [claim.claim_id for claim in golden.gold_claims]
        for claim in golden.gold_claims:
            assert claim.source_id in gold_sources
        assert sorted(golden.expert_confidence_rank) == sorted(claim_ids)


def test_adversarial_seed_pairs_validate():
    pairs = _load("adversarial_seed.jsonl")
    assert len(pairs) >= 2
    for pair in pairs:
        models.AdversarialPair.model_validate(pair)
