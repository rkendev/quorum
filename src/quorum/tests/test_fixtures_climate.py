"""The climate/energy seed rows and core candidates validate against the models.

No DB. This replaces the Phase 0 health-seed validation. It checks the new
illustrative climate/energy fixtures, the contested-core candidate file, and that
the filled labeling templates validate structurally.
"""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EX = ROOT / "examples" / "quorum_v1"
FIX = EX / "fixtures"

_spec = importlib.util.spec_from_file_location("quorum_v1_models", EX / "models.py")
models = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(models)


def _load(path: Path):
    lines = path.read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_golden_seed_rows_validate():
    rows = _load(FIX / "golden_seed.jsonl")
    assert len(rows) >= 2
    for row in rows:
        golden = models.GoldenRow.model_validate(row)
        gold_sources = set(golden.gold_sources)
        claim_ids = [claim.claim_id for claim in golden.gold_claims]
        for claim in golden.gold_claims:
            assert claim.source_id in gold_sources
        assert sorted(golden.expert_confidence_rank) == sorted(claim_ids)


def test_adversarial_seed_pairs_validate():
    pairs = _load(FIX / "adversarial_seed.jsonl")
    assert len(pairs) >= 2
    for pair in pairs:
        models.AdversarialPair.model_validate(pair)


def test_adversarial_pairs_reference_golden_claim_ids():
    golden_claim_ids = {
        claim["claim_id"]
        for row in _load(FIX / "golden_seed.jsonl")
        for claim in row["gold_claims"]
    }
    for pair in _load(FIX / "adversarial_seed.jsonl"):
        assert pair["claim_a_id"] in golden_claim_ids
        assert pair["claim_b_id"] in golden_claim_ids


def test_seed_is_climate_energy_domain():
    text = (FIX / "golden_seed.jsonl").read_text().lower()
    keywords = ["carbon", "emission", "renewable", "nuclear", "energy", "climate", "grid"]
    assert any(k in text for k in keywords), "seed should be climate/energy, not health"


def test_core_candidates_validate():
    path = EX / "core_candidates.jsonl"
    rows = _load(path)
    assert len(rows) >= 1
    for row in rows:
        models.CoreCandidate.model_validate(row)


def test_golden_core_template_rows_validate():
    rows = _load(FIX / "golden_core_template.jsonl")
    assert len(rows) >= 1
    for row in rows:
        golden = models.GoldenRow.model_validate(row)
        gold_sources = set(golden.gold_sources)
        claim_ids = [claim.claim_id for claim in golden.gold_claims]
        for claim in golden.gold_claims:
            assert claim.source_id in gold_sources
        assert sorted(golden.expert_confidence_rank) == sorted(claim_ids)


def test_adversarial_core_pairs_validate():
    pairs = _load(FIX / "adversarial_core_template.jsonl")
    assert len(pairs) >= 1
    for pair in pairs:
        models.AdversarialPair.model_validate(pair)


def test_adversarial_core_pairs_reference_golden_core_claim_ids():
    core_claim_ids = {
        claim["claim_id"]
        for row in _load(FIX / "golden_core_template.jsonl")
        for claim in row["gold_claims"]
    }
    for pair in _load(FIX / "adversarial_core_template.jsonl"):
        assert pair["claim_a_id"] in core_claim_ids
        assert pair["claim_b_id"] in core_claim_ids
