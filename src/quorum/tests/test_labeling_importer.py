"""No-DB tests for the contested-core labeling importer.

A well-formed worksheet imports to templates that validate against the eval's
Pydantic models. Each error class (unknown source_id, duplicate claim_id, rank not
a permutation, a pair referencing an undefined claim, a bad enum) is rejected, and
on any error nothing is written. Atomicity holds across files: one bad worksheet
blocks the whole batch.
"""

import json

import yaml

from quorum.ingest.snapshot import load_snapshot
from quorum.label.importer import import_worksheets
from quorum.label.paths import SNAPSHOT_PATH, load_models

_models = load_models()
_SNAP = load_snapshot(SNAPSHOT_PATH)
SID_A = _SNAP[0].source_id
SID_B = _SNAP[1].source_id


def _good_worksheet() -> dict:
    return {
        "question_id": "carbon_tax_effectiveness",
        "question": "Does a carbon tax measurably reduce emissions?",
        "candidates": [
            {
                "source_id": SID_A,
                "claims": [
                    {
                        "claim_id": "ct1",
                        "claim_text": "A carbon tax cut emissions.",
                        "polarity": "affirms",
                    },
                    {
                        "claim_id": "ct2",
                        "claim_text": "Effect depends on design.",
                        "polarity": "qualifies",
                    },
                ],
            },
            {
                "source_id": SID_B,
                "claims": [
                    {
                        "claim_id": "ct3",
                        "claim_text": "No measurable effect found.",
                        "polarity": "denies",
                    },
                ],
            },
        ],
        "adversarial_pairs": [
            {"claim_a_id": "ct1", "claim_b_id": "ct3", "label": "contradicts"},
        ],
        "expert_confidence_rank": ["ct1", "ct2", "ct3"],
        "expected_abstention": False,
    }


def _write_worksheet(directory, doc: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{doc['question_id']}.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")


def _import(tmp_path, doc):
    ws_dir = tmp_path / "worksheets"
    _write_worksheet(ws_dir, doc)
    golden = tmp_path / "golden_core_template.jsonl"
    adversarial = tmp_path / "adversarial_core_template.jsonl"
    result = import_worksheets(
        worksheet_dir=ws_dir,
        snapshot_path=SNAPSHOT_PATH,
        golden_out=golden,
        adversarial_out=adversarial,
    )
    return result, golden, adversarial


def test_good_worksheet_imports_to_valid_templates(tmp_path):
    result, golden, adversarial = _import(tmp_path, _good_worksheet())
    assert result.ok, result.errors
    assert golden.exists() and adversarial.exists()

    golden_rows = [json.loads(ln) for ln in golden.read_text().splitlines() if ln.strip()]
    adv_rows = [json.loads(ln) for ln in adversarial.read_text().splitlines() if ln.strip()]
    assert len(golden_rows) == 1
    assert len(adv_rows) == 1

    # Both templates validate against the eval's Pydantic models.
    row = _models.GoldenRow.model_validate(golden_rows[0])
    pair = _models.AdversarialPair.model_validate(adv_rows[0])

    # claim_ids are namespaced by question_id for global uniqueness.
    assert {c.claim_id for c in row.gold_claims} == {
        "carbon_tax_effectiveness:ct1",
        "carbon_tax_effectiveness:ct2",
        "carbon_tax_effectiveness:ct3",
    }
    assert row.gold_sources == [SID_A, SID_B]
    assert row.answer_gold_citations == [SID_A, SID_B]
    assert row.expert_confidence_rank == [
        "carbon_tax_effectiveness:ct1",
        "carbon_tax_effectiveness:ct2",
        "carbon_tax_effectiveness:ct3",
    ]
    # Each claim carries its parent candidate's source_id.
    by_id = {c.claim_id: c.source_id for c in row.gold_claims}
    assert by_id["carbon_tax_effectiveness:ct3"] == SID_B
    assert pair.claim_a_id == "carbon_tax_effectiveness:ct1"
    assert pair.claim_b_id == "carbon_tax_effectiveness:ct3"


def _assert_rejected_nothing_written(result, golden, adversarial):
    assert not result.ok
    assert result.errors
    assert not golden.exists()
    assert not adversarial.exists()


def test_unknown_source_id_rejected(tmp_path):
    doc = _good_worksheet()
    doc["candidates"][0]["source_id"] = "openalex:WDOESNOTEXIST"
    result, golden, adversarial = _import(tmp_path, doc)
    _assert_rejected_nothing_written(result, golden, adversarial)
    assert any("not in frozen snapshot" in e for e in result.errors)


def test_duplicate_claim_id_rejected(tmp_path):
    doc = _good_worksheet()
    doc["candidates"][1]["claims"][0]["claim_id"] = "ct1"
    result, golden, adversarial = _import(tmp_path, doc)
    _assert_rejected_nothing_written(result, golden, adversarial)
    assert any("duplicate claim_id" in e for e in result.errors)


def test_rank_not_a_permutation_rejected(tmp_path):
    doc = _good_worksheet()
    doc["expert_confidence_rank"] = ["ct1", "ct2"]  # missing ct3
    result, golden, adversarial = _import(tmp_path, doc)
    _assert_rejected_nothing_written(result, golden, adversarial)
    assert any("permutation" in e for e in result.errors)


def test_pair_referencing_undefined_claim_rejected(tmp_path):
    doc = _good_worksheet()
    doc["adversarial_pairs"][0]["claim_b_id"] = "ct9"
    result, golden, adversarial = _import(tmp_path, doc)
    _assert_rejected_nothing_written(result, golden, adversarial)
    assert any("not a claim_id defined in this file" in e for e in result.errors)


def test_bad_polarity_enum_rejected(tmp_path):
    doc = _good_worksheet()
    doc["candidates"][0]["claims"][0]["polarity"] = "maybe"
    result, golden, adversarial = _import(tmp_path, doc)
    _assert_rejected_nothing_written(result, golden, adversarial)
    assert any("polarity" in e for e in result.errors)


def test_bad_label_enum_rejected(tmp_path):
    doc = _good_worksheet()
    doc["adversarial_pairs"][0]["label"] = "nope"
    result, golden, adversarial = _import(tmp_path, doc)
    _assert_rejected_nothing_written(result, golden, adversarial)
    assert any("label" in e for e in result.errors)


def test_self_pair_rejected(tmp_path):
    doc = _good_worksheet()
    doc["adversarial_pairs"][0] = {"claim_a_id": "ct1", "claim_b_id": "ct1", "label": "agrees"}
    result, golden, adversarial = _import(tmp_path, doc)
    _assert_rejected_nothing_written(result, golden, adversarial)
    assert any("self-pair" in e for e in result.errors)


def test_duplicate_unordered_pair_rejected(tmp_path):
    doc = _good_worksheet()
    doc["adversarial_pairs"] = [
        {"claim_a_id": "ct1", "claim_b_id": "ct3", "label": "contradicts"},
        {"claim_a_id": "ct3", "claim_b_id": "ct1", "label": "agrees"},
    ]
    result, golden, adversarial = _import(tmp_path, doc)
    _assert_rejected_nothing_written(result, golden, adversarial)
    assert any("duplicate unordered pair" in e for e in result.errors)


def test_question_id_must_match_filename(tmp_path):
    ws_dir = tmp_path / "worksheets"
    ws_dir.mkdir(parents=True)
    (ws_dir / "carbon_tax_effectiveness.yaml").write_text(
        yaml.safe_dump({**_good_worksheet(), "question_id": "mislabeled"}, sort_keys=False),
        encoding="utf-8",
    )
    golden = tmp_path / "golden_core_template.jsonl"
    adversarial = tmp_path / "adversarial_core_template.jsonl"
    result = import_worksheets(
        worksheet_dir=ws_dir,
        snapshot_path=SNAPSHOT_PATH,
        golden_out=golden,
        adversarial_out=adversarial,
    )
    _assert_rejected_nothing_written(result, golden, adversarial)
    assert any("must match filename stem" in e for e in result.errors)


def test_atomic_across_files_one_bad_blocks_all(tmp_path):
    ws_dir = tmp_path / "worksheets"
    _write_worksheet(ws_dir, _good_worksheet())
    bad = _good_worksheet()
    bad["question_id"] = "nuclear_decarbonization"
    bad["candidates"][0]["source_id"] = "openalex:WMISSING"
    _write_worksheet(ws_dir, bad)

    golden = tmp_path / "golden_core_template.jsonl"
    adversarial = tmp_path / "adversarial_core_template.jsonl"
    result = import_worksheets(
        worksheet_dir=ws_dir,
        snapshot_path=SNAPSHOT_PATH,
        golden_out=golden,
        adversarial_out=adversarial,
    )
    _assert_rejected_nothing_written(result, golden, adversarial)


def test_empty_worksheet_dir_rejected(tmp_path):
    ws_dir = tmp_path / "worksheets"
    ws_dir.mkdir()
    golden = tmp_path / "golden_core_template.jsonl"
    adversarial = tmp_path / "adversarial_core_template.jsonl"
    result = import_worksheets(
        worksheet_dir=ws_dir,
        snapshot_path=SNAPSHOT_PATH,
        golden_out=golden,
        adversarial_out=adversarial,
    )
    _assert_rejected_nothing_written(result, golden, adversarial)


def test_empty_question_rejected(tmp_path):
    doc = _good_worksheet()
    doc["question"] = "   "
    result, golden, adversarial = _import(tmp_path, doc)
    _assert_rejected_nothing_written(result, golden, adversarial)
    assert any("question must be a non-empty string" in e for e in result.errors)


def test_colon_in_local_claim_id_rejected(tmp_path):
    doc = _good_worksheet()
    doc["candidates"][0]["claims"][0]["claim_id"] = "ct:1"
    doc["expert_confidence_rank"] = ["ct2", "ct3"]  # ct:1 is invalid, so drop it from rank
    result, golden, adversarial = _import(tmp_path, doc)
    _assert_rejected_nothing_written(result, golden, adversarial)
    assert any("must not contain ':'" in e for e in result.errors)


def test_non_abstaining_worksheet_with_no_claims_rejected(tmp_path):
    # Exactly the shape of an unfilled, generated worksheet.
    doc = {
        "question_id": "carbon_tax_effectiveness",
        "question": "Does a carbon tax measurably reduce emissions?",
        "candidates": [{"source_id": SID_A, "claims": []}],
        "adversarial_pairs": [],
        "expert_confidence_rank": [],
        "expected_abstention": False,
    }
    result, golden, adversarial = _import(tmp_path, doc)
    _assert_rejected_nothing_written(result, golden, adversarial)
    assert any("defines no claims" in e for e in result.errors)


def test_abstaining_worksheet_with_no_claims_accepted(tmp_path):
    doc = {
        "question_id": "carbon_tax_effectiveness",
        "question": "Does a carbon tax measurably reduce emissions?",
        "candidates": [{"source_id": SID_A, "claims": []}],
        "adversarial_pairs": [],
        "expert_confidence_rank": [],
        "expected_abstention": True,
    }
    result, golden, adversarial = _import(tmp_path, doc)
    assert result.ok, result.errors
    rows = [json.loads(ln) for ln in golden.read_text().splitlines() if ln.strip()]
    assert len(rows) == 1
    row = _models.GoldenRow.model_validate(rows[0])
    assert row.expected_abstention is True
    assert row.gold_claims == []
    assert row.gold_sources == []
    assert row.answer_gold_citations == []
