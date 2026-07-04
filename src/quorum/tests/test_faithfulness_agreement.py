"""Judge-vs-human agreement, kappa, and the naming gate."""

import json

import pytest

from quorum.judge.agreement import (
    AGREEMENT_THRESHOLD,
    KAPPA_THRESHOLD,
    cohen_kappa,
    load_human_labels,
    score_agreement,
)


def test_kappa_perfect_and_chance():
    assert cohen_kappa(["supported"] * 4, ["supported"] * 4) == 1.0
    # Judge always says supported, human is split 50/50: observed agreement 0.5,
    # but expected agreement is also 0.5, so kappa collapses to 0.
    judge = ["supported"] * 4
    human = ["supported", "supported", "not_supported", "not_supported"]
    assert cohen_kappa(judge, human) == pytest.approx(0.0)


def _artifact(verdicts):
    return {
        "questions": {"q": {"abstained": False, "assertions": [{"verdict": v} for v in verdicts]}}
    }


def test_naming_gate_passes_when_agreement_and_kappa_clear():
    # 10 assertions spread across all three verdicts, human agrees on every one:
    # raw agreement 1.0, kappa 1.0, so the number may be called faithfulness.
    verdicts = ["supported"] * 6 + ["partially_supported"] * 2 + ["not_supported"] * 2
    artifact = _artifact(verdicts)
    human = {("q", i): v for i, v in enumerate(verdicts)}
    result = score_agreement(artifact, human)
    assert result["raw_agreement"] == 1.0
    assert result["kappa"] == 1.0
    assert result["faithfulness_claimable"] is True
    assert result["public_metric_name"] == "faithfulness"


def test_naming_gate_falls_back_below_threshold():
    verdicts = ["supported"] * 6 + ["partially_supported"] * 2 + ["not_supported"] * 2
    artifact = _artifact(verdicts)
    # Human disagrees on 3 of 10 (agreement 0.7 < 0.85): report as judge-agreement.
    human = {("q", i): v for i, v in enumerate(verdicts)}
    human[("q", 0)] = "not_supported"
    human[("q", 1)] = "partially_supported"
    human[("q", 6)] = "supported"
    result = score_agreement(artifact, human)
    assert result["raw_agreement"] == pytest.approx(0.7)
    assert result["raw_agreement"] < AGREEMENT_THRESHOLD
    assert result["faithfulness_claimable"] is False
    assert result["public_metric_name"] == "judge-agreement"
    assert len(result["disagreements"]) == 3


def test_load_human_labels_skips_unlabelled(tmp_path):
    sheet = tmp_path / "sheet.jsonl"
    rows = [
        {"question_id": "q", "assertion_index": 0, "human_verdict": "supported"},
        {"question_id": "q", "assertion_index": 1, "human_verdict": None},
        {"question_id": "q", "assertion_index": 2, "human_verdict": ""},
        {"question_id": "q", "assertion_index": 3, "human_verdict": "not_supported"},
    ]
    sheet.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    labels = load_human_labels(sheet)
    assert labels == {("q", 0): "supported", ("q", 3): "not_supported"}


def test_thresholds_are_the_locked_gate():
    assert AGREEMENT_THRESHOLD == 0.85
    assert KAPPA_THRESHOLD == 0.7
