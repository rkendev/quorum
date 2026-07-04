"""Phase 4 eval-harness tests: gate passes at the locked thresholds, fails on a
planted regression and on staleness, the canary holds, and recompute is
deterministic. No API, no DB. The committed artifacts are never mutated; planted
regressions are written to a tmp copy.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from quorum.eval import harness
from quorum.reasoning import metrics as reasoning_metrics

REAL_RETRIEVAL = harness.RETRIEVAL_ARTIFACT
REAL_REASONING = harness.REASONING_ARTIFACT
REAL_GENERATION = harness.GENERATION_ARTIFACT
REAL_SNAPSHOT = harness.SNAPSHOT_MANIFEST
REAL_THRESHOLDS = harness.THRESHOLDS_PATH


def _write(path: Path, obj: dict) -> Path:
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    return path


# --- gate passes at the locked thresholds ---------------------------------


def test_gate_passes_on_committed_artifacts():
    result = harness.run_gate()
    assert result.passed, [f"{c.name}: {c.detail}" for c in result.checks if not c.passed]
    # The gated metric, both staleness checks, and all four canary checks present.
    names = {c.name for c in result.checks}
    assert "floor:context_recall_at_10" in names
    assert "staleness:reasoning-artifact" in names
    assert "staleness:retrieval-artifact" in names
    assert sum(n.startswith("canary:") for n in names) == 4


# --- gate FAILS on a planted context-recall regression --------------------


def test_gate_fails_on_planted_recall_regression(tmp_path):
    artifact = json.loads(REAL_RETRIEVAL.read_text(encoding="utf-8"))
    # Strip every retrieved source so recall@10 collapses to 0.0, below floor.
    planted = copy.deepcopy(artifact)
    for q in planted["questions"]:
        q["ranked_source_ids"] = []
    planted_path = _write(tmp_path / "retrieval_regressed.json", planted)

    result = harness.run_gate(
        retrieval_path=planted_path,
        reasoning_path=REAL_REASONING,
        snapshot_path=REAL_SNAPSHOT,
        thresholds_path=REAL_THRESHOLDS,
    )
    assert not result.passed
    floor = next(c for c in result.checks if c.name == "floor:context_recall_at_10")
    assert not floor.passed
    # The committed artifact is untouched.
    assert json.loads(REAL_RETRIEVAL.read_text(encoding="utf-8")) == artifact


def test_gated_floor_fails_just_below(tmp_path):
    # A value just under the 0.45 floor must fail; the floor has teeth, not just
    # the degenerate empty case. One question, recall@10 = 1/3 = 0.333 < 0.45.
    thresholds = harness.load_thresholds()
    synthetic = {
        "config": {},
        "questions": [
            {"question": "q", "gold_sources": ["a", "b", "c"], "ranked_source_ids": ["a"]}
        ],
    }
    reasoning_artifact = json.loads(REAL_REASONING.read_text(encoding="utf-8"))
    report = harness.build_report(synthetic, reasoning_artifact, thresholds)
    row = next(r for r in report["metrics"] if r.key == "context_recall_at_10")
    assert abs(row.value - 1 / 3) < 1e-9
    assert row.value < row.floor
    assert row.passed is False


# --- below-floor gate tests for the three v1.1 flips ----------------------
# Each newly gated metric (contradiction_recall, abstention_correctness,
# confidence_rank_spearman) gets a planted sub-floor value and must fail the
# gate. The committed artifacts are never mutated; regressions live on a copy.


def _gated_row(report, key):
    return next(r for r in report["metrics"] if r.key == key)


def test_gated_floor_fails_contradiction_recall():
    # Flip every detection to `agrees`: no gold contradict pair is flagged, so
    # contradiction_recall collapses to 0.0, well below the 0.35 floor.
    thresholds = harness.load_thresholds()
    retrieval = json.loads(REAL_RETRIEVAL.read_text(encoding="utf-8"))
    reasoning = json.loads(REAL_REASONING.read_text(encoding="utf-8"))
    planted = copy.deepcopy(reasoning)
    for d in planted["detections"]:
        d["verdict"] = "agrees"

    report = harness.build_report(retrieval, planted, thresholds)
    row = _gated_row(report, "contradiction_recall")
    assert row.status == "gated"
    assert row.value < row.floor
    assert row.passed is False
    # Committed reasoning artifact untouched.
    assert json.loads(REAL_REASONING.read_text(encoding="utf-8")) == reasoning


def test_gated_floor_fails_abstention_correctness():
    # Flip two questions that abstain correctly (carbon_tax, battery) to answer:
    # accuracy drops 23/25 -> 21/25 = 0.84, just below the 0.85 floor.
    thresholds = harness.load_thresholds()
    retrieval = json.loads(REAL_RETRIEVAL.read_text(encoding="utf-8"))
    reasoning = json.loads(REAL_REASONING.read_text(encoding="utf-8"))
    generation = json.loads(REAL_GENERATION.read_text(encoding="utf-8"))
    planted = copy.deepcopy(generation)
    for qk in ("carbon_tax_effectiveness", "battery_cost_learning_rate"):
        planted["component"][qk]["abstained"] = False

    report = harness.build_report(retrieval, reasoning, thresholds, planted)
    row = _gated_row(report, "abstention_correctness")
    assert row.status == "gated"
    assert abs(row.value - 0.84) < 1e-9
    assert row.value < row.floor
    assert row.passed is False
    assert json.loads(REAL_GENERATION.read_text(encoding="utf-8")) == generation


def test_gated_floor_fails_confidence_rank_spearman(monkeypatch):
    # Force every per-question Spearman to 0.0: the mean falls to 0.0, below the
    # 0.10 floor. Monkeypatching the closed-form scorer is the cleanest way to
    # plant a sub-floor rank correlation without hand-crafting rankings.
    monkeypatch.setattr(reasoning_metrics, "spearman", lambda pred, gold: 0.0)
    thresholds = harness.load_thresholds()
    retrieval = json.loads(REAL_RETRIEVAL.read_text(encoding="utf-8"))
    reasoning = json.loads(REAL_REASONING.read_text(encoding="utf-8"))

    report = harness.build_report(retrieval, reasoning, thresholds)
    row = _gated_row(report, "confidence_rank_spearman")
    assert row.status == "gated"
    assert row.value < row.floor
    assert row.passed is False


def test_confidence_rank_flip_criterion_both_branches():
    # The conditional flip criterion (n >= 15 rankable questions AND bootstrap
    # 90% CI half-width <= 0.15) is exercised in both directions.
    reasoning = json.loads(REAL_REASONING.read_text(encoding="utf-8"))
    conf = harness.score_outputs(reasoning)["confidence_rank"]
    # Branch A (met): the committed artifact clears both arms of the criterion.
    assert conf["rankable_n"] >= 15
    assert conf["spearman_ci90_half_width"] <= 0.15
    # Branch B (not met): a high-variance signal widens the CI past the bar, so
    # the criterion would keep the metric report-only.
    noisy = [1.0, -1.0] * 9
    ci = reasoning_metrics.bootstrap_mean_ci(noisy, confidence=0.90)
    assert ci["n"] >= 15
    assert ci["half_width"] > 0.15


# --- gate FAILS on staleness ----------------------------------------------


def test_gate_fails_on_missing_artifact(tmp_path):
    result = harness.run_gate(
        retrieval_path=tmp_path / "does_not_exist.json",
        reasoning_path=REAL_REASONING,
        snapshot_path=REAL_SNAPSHOT,
        thresholds_path=REAL_THRESHOLDS,
    )
    assert not result.passed
    stale = next(c for c in result.checks if c.name == "staleness:retrieval-artifact")
    assert not stale.passed
    assert "missing" in stale.detail


def test_gate_fails_on_wrong_model(tmp_path):
    artifact = json.loads(REAL_REASONING.read_text(encoding="utf-8"))
    stale_artifact = copy.deepcopy(artifact)
    stale_artifact["model"] = "claude-opus-4-8"  # not the pinned model
    stale_path = _write(tmp_path / "reasoning_wrong_model.json", stale_artifact)

    result = harness.run_gate(
        retrieval_path=REAL_RETRIEVAL,
        reasoning_path=stale_path,
        snapshot_path=REAL_SNAPSHOT,
        thresholds_path=REAL_THRESHOLDS,
    )
    assert not result.passed
    stale = next(c for c in result.checks if c.name == "staleness:reasoning-artifact")
    assert not stale.passed


def test_gate_fails_on_wrong_prompt_version(tmp_path):
    artifact = json.loads(REAL_REASONING.read_text(encoding="utf-8"))
    stale_artifact = copy.deepcopy(artifact)
    stale_artifact["prompt_version"] = "reason-v2"
    stale_path = _write(tmp_path / "reasoning_wrong_prompt.json", stale_artifact)

    result = harness.run_gate(
        retrieval_path=REAL_RETRIEVAL,
        reasoning_path=stale_path,
        snapshot_path=REAL_SNAPSHOT,
        thresholds_path=REAL_THRESHOLDS,
    )
    assert not result.passed


def test_gate_fails_on_wrong_embedding_revision(tmp_path):
    artifact = json.loads(REAL_RETRIEVAL.read_text(encoding="utf-8"))
    stale_artifact = copy.deepcopy(artifact)
    stale_artifact["config"]["embedding_model_revision"] = "deadbeef"
    stale_path = _write(tmp_path / "retrieval_wrong_rev.json", stale_artifact)

    result = harness.run_gate(
        retrieval_path=stale_path,
        reasoning_path=REAL_REASONING,
        snapshot_path=REAL_SNAPSHOT,
        thresholds_path=REAL_THRESHOLDS,
    )
    assert not result.passed
    stale = next(c for c in result.checks if c.name == "staleness:retrieval-artifact")
    assert not stale.passed


def test_committed_artifact_records_snapshot_id_and_passes():
    # The committed retrieval artifact records its corpus snapshot id, and it
    # matches the manifest, so the snapshot arm of the guard is live (not
    # dormant) and green on the real artifacts.
    artifact = json.loads(REAL_RETRIEVAL.read_text(encoding="utf-8"))
    manifest = json.loads(REAL_SNAPSHOT.read_text(encoding="utf-8"))
    recorded = artifact["config"].get("corpus_snapshot_id")
    assert recorded == manifest["snapshot_id"]
    stale = next(
        c
        for c in harness.check_staleness(artifact, None, manifest)
        if c.name == "staleness:retrieval-artifact"
    )
    assert stale.passed
    assert "snapshot_id" in stale.detail


def test_recorded_snapshot_id_is_enforced(tmp_path):
    # If a retrieval artifact records a corpus snapshot id, it must match the
    # manifest. A wrong recorded id fails even with the right embedding pin.
    artifact = json.loads(REAL_RETRIEVAL.read_text(encoding="utf-8"))
    tagged = copy.deepcopy(artifact)
    tagged["config"]["corpus_snapshot_id"] = "not-the-real-snapshot"
    tagged_path = _write(tmp_path / "retrieval_bad_snapshot.json", tagged)

    result = harness.run_gate(
        retrieval_path=tagged_path,
        reasoning_path=REAL_REASONING,
        snapshot_path=REAL_SNAPSHOT,
        thresholds_path=REAL_THRESHOLDS,
    )
    assert not result.passed
    stale = next(c for c in result.checks if c.name == "staleness:retrieval-artifact")
    assert not stale.passed


# --- canary ---------------------------------------------------------------


def test_canary_passes_on_real_artifact():
    artifact = json.loads(REAL_REASONING.read_text(encoding="utf-8"))
    checks = harness.check_canary(artifact)
    assert len(checks) == 4
    assert all(c.passed for c in checks)


def test_canary_fails_if_a_confident_contradict_drops(tmp_path):
    artifact = json.loads(REAL_REASONING.read_text(encoding="utf-8"))
    flipped = copy.deepcopy(artifact)
    target = tuple(sorted(harness.CANARY_CONTRADICTS[0]))
    for d in flipped["detections"]:
        if tuple(sorted([d["claim_a_id"], d["claim_b_id"]])) == target:
            d["verdict"] = "unrelated"
    checks = harness.check_canary(flipped)
    assert not all(c.passed for c in checks)


def test_canary_fails_if_a_source_id_is_dropped(tmp_path):
    # Verdict stays `contradicts` but a source id is dropped: a grounding
    # regression the canary must catch (both source ids name the disagreement).
    artifact = json.loads(REAL_REASONING.read_text(encoding="utf-8"))
    stripped = copy.deepcopy(artifact)
    target = tuple(sorted(harness.CANARY_CONTRADICTS[0]))
    for d in stripped["detections"]:
        if tuple(sorted([d["claim_a_id"], d["claim_b_id"]])) == target:
            assert d["verdict"] == "contradicts"
            d["source_b_id"] = ""
    checks = harness.check_canary(stripped)
    assert not all(c.passed for c in checks)
    bad = next(c for c in checks if not c.passed)
    assert "missing source id" in bad.detail


# --- determinism ----------------------------------------------------------


def test_recompute_is_deterministic():
    thresholds = harness.load_thresholds()
    retrieval_artifact = json.loads(REAL_RETRIEVAL.read_text(encoding="utf-8"))
    reasoning_artifact = json.loads(REAL_REASONING.read_text(encoding="utf-8"))

    def values(report):
        return [(r.key, r.value, r.passed) for r in report["metrics"]]

    first = harness.build_report(retrieval_artifact, reasoning_artifact, thresholds)
    second = harness.build_report(retrieval_artifact, reasoning_artifact, thresholds)
    assert values(first) == values(second)
    assert first["confidence_rank_kendall"] == second["confidence_rank_kendall"]


# --- v1.2 faithfulness judge: staleness guard + report-only ----------------

REAL_FAITHFULNESS = harness.FAITHFULNESS_ARTIFACT


def test_gate_fails_on_missing_faithfulness_artifact(tmp_path):
    result = harness.run_gate(faithfulness_path=tmp_path / "absent.json")
    assert not result.passed
    stale = next(c for c in result.checks if c.name == "staleness:faithfulness-artifact")
    assert not stale.passed and "missing" in stale.detail


def test_gate_fails_on_wrong_judge_model(tmp_path):
    artifact = json.loads(REAL_FAITHFULNESS.read_text(encoding="utf-8"))
    artifact["model"] = "claude-sonnet-4-6"  # judge grading its own pipeline family
    planted = _write(tmp_path / "faith_wrongmodel.json", artifact)
    result = harness.run_gate(faithfulness_path=planted)
    assert not result.passed
    stale = next(c for c in result.checks if c.name == "staleness:faithfulness-artifact")
    assert not stale.passed


def test_gate_fails_on_wrong_judge_prompt_version(tmp_path):
    artifact = json.loads(REAL_FAITHFULNESS.read_text(encoding="utf-8"))
    artifact["prompt_version"] = "judge-v0"
    planted = _write(tmp_path / "faith_wrongprompt.json", artifact)
    result = harness.run_gate(faithfulness_path=planted)
    assert not result.passed
    stale = next(c for c in result.checks if c.name == "staleness:faithfulness-artifact")
    assert not stale.passed


def test_faithfulness_is_report_only_and_never_floors(tmp_path):
    # Doctor every verdict to not_supported (faithfulness would crater to 0.0) but
    # keep the judge pins intact. Report-only: staleness still passes and there is
    # no floor:faithfulness check, so the gate stays green.
    artifact = json.loads(REAL_FAITHFULNESS.read_text(encoding="utf-8"))
    for q in artifact["questions"].values():
        if not q.get("abstained"):
            for a in q["assertions"]:
                a["verdict"] = "not_supported"
                a["supporting_quote"] = None
    planted = _write(tmp_path / "faith_zero.json", artifact)
    result = harness.run_gate(faithfulness_path=planted)
    assert result.passed
    assert not any(c.name == "floor:faithfulness" for c in result.checks)


def test_faithfulness_row_present_and_report_status():
    thresholds = harness.load_thresholds()
    retrieval = json.loads(REAL_RETRIEVAL.read_text(encoding="utf-8"))
    reasoning = json.loads(REAL_REASONING.read_text(encoding="utf-8"))
    faithfulness = json.loads(REAL_FAITHFULNESS.read_text(encoding="utf-8"))
    report = harness.build_report(retrieval, reasoning, thresholds, None, faithfulness)
    row = next(r for r in report["metrics"] if r.key == "faithfulness")
    assert row.status == "report" and row.floor is None and row.passed is None
    assert row.value == report["faithfulness"]["faithfulness"]
