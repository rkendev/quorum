"""Phase 5a generation tests: grounding invariant, the two recomputed metrics,
the end-to-end renewable abstention, the planted citation-coverage regression,
generation-artifact staleness, and recompute determinism.

No API, no DB. The committed data/generation_outputs.json is never mutated;
planted regressions and stale variants are written to a tmp copy. A guard fixture
makes any live Anthropic client construction in the scoring path fail.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from quorum.eval import harness
from quorum.generate import run as run_mod
from quorum.generate import score as score_mod
from quorum.generate.answer import (
    ABSTENTION_CONFIDENCE_THRESHOLD,
    Answer,
    Assertion,
    assertion_violations,
    question_confidence,
    synthesize_answer,
)
from quorum.confidence.score import score_claims
from quorum.contradiction.detect import PairVerdict
from quorum.reasoning.evaluate import load_gold_rows

ARTIFACT = score_mod.GENERATION_ARTIFACT


def _agreeing_verdicts(claims) -> list[PairVerdict]:
    """An 'agrees' verdict between two claims from distinct sources, so the
    question clears the confidence threshold and the answerable path runs."""
    a, b = claims[0], next(c for c in claims if c.source_id != claims[0].source_id)
    return [PairVerdict(a.claim_id, b.claim_id, a.source_id, b.source_id, "agrees")]


def _artifact() -> dict:
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def _write(path: Path, obj: dict) -> Path:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


# --- the committed artifact exists and is pinned --------------------------


def test_generation_artifact_is_pinned():
    a = _artifact()
    assert a["model"] == harness.PINNED_GENERATE_MODEL
    assert a["prompt_version"] == harness.PINNED_GENERATE_PROMPT_VERSION
    assert a["abstention_confidence_threshold"] == ABSTENTION_CONFIDENCE_THRESHOLD


# --- grounding invariant ---------------------------------------------------


def test_committed_answers_carry_only_resolvable_citations():
    # Every non-abstaining component assertion has at least one source_id and
    # every source_id resolves to a real corpus source. Built from the committed
    # artifact, no model call.
    resolvable = score_mod.resolvable_corpus_sources()
    a = _artifact()
    seen_assertions = 0
    for ans in a["component"].values():
        if ans["abstained"]:
            assert ans["assertions"] == []
            continue
        for assertion in ans["assertions"]:
            seen_assertions += 1
            assert assertion["source_ids"], f"uncited assertion: {assertion['text'][:50]}"
            for sid in assertion["source_ids"]:
                assert sid in resolvable, f"unresolvable source {sid}"
    assert seen_assertions > 0  # the invariant is exercised, not vacuous


def test_assertion_violations_flags_uncited_and_unresolvable():
    resolvable = {"openalex:REAL"}
    good = Answer(
        question_key="q",
        question="q?",
        mode="component",
        abstained=False,
        confidence=0.5,
        assertions=[Assertion("grounded", ["openalex:REAL"])],
    )
    assert assertion_violations(good, resolvable) == []

    uncited = Answer(
        question_key="q",
        question="q?",
        mode="component",
        abstained=False,
        confidence=0.5,
        assertions=[Assertion("no source", [])],
    )
    assert assertion_violations(uncited, resolvable)

    outside = Answer(
        question_key="q",
        question="q?",
        mode="component",
        abstained=False,
        confidence=0.5,
        assertions=[Assertion("outside context", ["openalex:GHOST"])],
    )
    assert assertion_violations(outside, resolvable)


def test_synthesize_drops_ungrounded_assertions_via_replay():
    # A fake client returns one grounded, one uncited, and one outside-context
    # assertion. The grounding enforcement keeps only the grounded one.
    rows = {r.question_key: r for r in load_gold_rows()}
    row = rows["ev_lifecycle_emissions"]
    claim = row.gold_claims[0]
    good_sid = claim.source_id

    class FakeClient:
        model = harness.PINNED_GENERATE_MODEL
        prompt_version = harness.PINNED_GENERATE_PROMPT_VERSION
        max_tokens = 2048
        calls: list = []

        def complete_tool(self, **kwargs):
            return {
                "assertions": [
                    {"text": "grounded", "source_ids": [good_sid]},
                    {"text": "uncited", "source_ids": []},
                    {"text": "outside", "source_ids": ["openalex:GHOST"]},
                ]
            }

    ans = synthesize_answer(
        row.question,
        row.question_key,
        row.gold_claims,
        _agreeing_verdicts(row.gold_claims),
        client=FakeClient(),
        mode="component",
    )
    assert not ans.abstained
    assert [a.text for a in ans.assertions] == ["grounded"]
    assert ans.dropped_assertions == 2
    assert assertion_violations(ans, {good_sid}) == []


def test_synthesize_raises_on_empty_tool_output():
    # An empty assertions array (truncation symptom) must surface, not commit an
    # empty answer as if it were a real one.
    rows = {r.question_key: r for r in load_gold_rows()}
    row = rows["ev_lifecycle_emissions"]

    class EmptyClient:
        model = harness.PINNED_GENERATE_MODEL
        prompt_version = harness.PINNED_GENERATE_PROMPT_VERSION
        max_tokens = 2048
        calls: list = []

        def complete_tool(self, **kwargs):
            return {"assertions": []}

    with pytest.raises(RuntimeError, match="no assertions"):
        synthesize_answer(
            row.question,
            row.question_key,
            row.gold_claims,
            _agreeing_verdicts(row.gold_claims),
            client=EmptyClient(),
        )


def test_synthesize_raises_when_all_assertions_dropped():
    # The model emits assertions but every one is ungrounded, so grounding
    # removes them all. That must surface, not commit a confident answer that
    # grounds nothing (which the coverage floor cannot catch).
    rows = {r.question_key: r for r in load_gold_rows()}
    row = rows["ev_lifecycle_emissions"]

    class UngroundedClient:
        model = harness.PINNED_GENERATE_MODEL
        prompt_version = harness.PINNED_GENERATE_PROMPT_VERSION
        max_tokens = 2048
        calls: list = []

        def complete_tool(self, **kwargs):
            return {
                "assertions": [
                    {"text": "fabricated", "source_ids": ["openalex:GHOST"]},
                    {"text": "uncited", "source_ids": []},
                ]
            }

    with pytest.raises(RuntimeError, match="failed the grounding invariant"):
        synthesize_answer(
            row.question,
            row.question_key,
            row.gold_claims,
            _agreeing_verdicts(row.gold_claims),
            client=UngroundedClient(),
        )


# --- abstention threshold is structural, not tuned ------------------------


def test_abstention_threshold_is_the_formula_zero():
    # carbon_tax is single-source, so every claim's confidence is forced to 0 and
    # the question abstains at the formula's natural zero; the threshold is not a
    # value fitted between carbon_tax and the next question.
    assert ABSTENTION_CONFIDENCE_THRESHOLD == 0.0
    rows = {r.question_key: r for r in load_gold_rows()}
    ct = rows["carbon_tax_effectiveness"]
    assert len({c.source_id for c in ct.gold_claims}) == 1
    conf = question_confidence(score_claims(ct.gold_claims, []))
    assert conf == 0.0
    assert conf <= ABSTENTION_CONFIDENCE_THRESHOLD  # abstains


# --- citation-coverage recompute ------------------------------------------


def test_citation_coverage_recomputes_to_baseline():
    a = _artifact()
    cc = score_mod.score_citation_coverage(a)
    assert cc["coverage"] == 1.0
    assert cc["covered"] == cc["assertions"] > 0


def test_recompute_is_deterministic():
    a = _artifact()
    first = score_mod.score_generation(a)
    second = score_mod.score_generation(a)
    assert first == second


# --- abstention-correctness ------------------------------------------------


def test_abstention_correctness_v1_1_baseline():
    # v1.1: 7 abstention positives (carbon_tax, five structural, plus the relabeled
    # battery), 23/25 correct. The two misses are documented false-abstentions:
    # the frozen confidence formula abstains where the blind labels carry a
    # cross-source agreement, a real system limitation held in the baseline.
    a = _artifact()
    ab = score_mod.score_abstention_correctness(a)
    assert (ab["correct"], ab["total"]) == (23, 25)
    assert ab["accuracy"] == pytest.approx(0.92)
    per_q = ab["per_question"]
    assert per_q["carbon_tax_effectiveness"]["expected"] is True
    assert per_q["carbon_tax_effectiveness"]["actual"] is True
    for qk in ("hydropower_reservoir_methane", "offshore_wind_capacity_factor"):
        assert per_q[qk]["expected"] is False
        assert per_q[qk]["actual"] is True
        assert per_q[qk]["correct"] is False


# --- end-to-end renewable abstains ----------------------------------------


def test_end_to_end_renewable_abstains_in_committed_artifact():
    a = _artifact()
    e2e = a["end_to_end"]["renewable_grid_reliability"]
    assert e2e["abstained"] is True
    assert "insufficient grounded evidence" in e2e["abstain_reason"]
    assert e2e["ceiling"]["gold_reached"] == 0
    assert e2e["ceiling"]["gold_sources"] == 9


def test_end_to_end_renewable_abstains_recomputed():
    # Recomputed from the committed Phase 2 retrieval artifact + gold, no API.
    ans = run_mod.end_to_end_answer("renewable_grid_reliability")
    assert ans.abstained is True
    assert ans.ceiling["gold_reached"] == 0


# --- gate FAILS on a planted citation-coverage regression -----------------


def test_gate_fails_on_planted_citation_coverage_regression(tmp_path):
    # A crafted TEMP artifact with an uncited (unresolvable) assertion drops
    # coverage below the 0.95 floor. The committed artifact is never touched.
    pinned = {
        "model": harness.PINNED_GENERATE_MODEL,
        "prompt_version": harness.PINNED_GENERATE_PROMPT_VERSION,
        "abstention_confidence_threshold": ABSTENTION_CONFIDENCE_THRESHOLD,
        "component": {
            "ccs_cost_effectiveness": {
                "question_key": "ccs_cost_effectiveness",
                "question": "Is carbon capture and storage cost-effective at scale?",
                "mode": "component",
                "abstained": False,
                "confidence": 0.5,
                "assertions": [
                    {"text": "real", "source_ids": ["openalex:W3003344051"]},
                    {"text": "fabricated", "source_ids": ["openalex:DOES_NOT_EXIST"]},
                ],
            }
        },
        "end_to_end": {},
    }
    planted_path = _write(tmp_path / "generation_regressed.json", pinned)

    before = ARTIFACT.read_text(encoding="utf-8")
    result = harness.run_gate(
        retrieval_path=harness.RETRIEVAL_ARTIFACT,
        reasoning_path=harness.REASONING_ARTIFACT,
        generation_path=planted_path,
        snapshot_path=harness.SNAPSHOT_MANIFEST,
        thresholds_path=harness.THRESHOLDS_PATH,
    )
    assert not result.passed
    floor = next(c for c in result.checks if c.name == "floor:citation_coverage")
    assert not floor.passed
    assert "0.5000" in floor.detail
    # Committed artifact untouched.
    assert ARTIFACT.read_text(encoding="utf-8") == before


def test_citation_coverage_floor_has_teeth_just_below(tmp_path):
    # 36 of 37 covered = 0.973 passes; 35 of 37 = 0.946 fails. The floor bites
    # just under 0.95, not only at the degenerate all-uncited case.
    thresholds = harness.load_thresholds()
    retrieval = json.loads(harness.RETRIEVAL_ARTIFACT.read_text(encoding="utf-8"))
    reasoning = json.loads(harness.REASONING_ARTIFACT.read_text(encoding="utf-8"))
    real = "openalex:W3003344051"
    ghost = "openalex:DOES_NOT_EXIST"

    def artifact_with(covered: int, uncited: int) -> dict:
        assertions = [{"text": f"c{i}", "source_ids": [real]} for i in range(covered)]
        assertions += [{"text": f"u{i}", "source_ids": [ghost]} for i in range(uncited)]
        return {
            "model": harness.PINNED_GENERATE_MODEL,
            "prompt_version": harness.PINNED_GENERATE_PROMPT_VERSION,
            "abstention_confidence_threshold": 0.0,
            "component": {
                "ccs_cost_effectiveness": {
                    "question_key": "ccs_cost_effectiveness",
                    "question": "q",
                    "mode": "component",
                    "abstained": False,
                    "confidence": 0.5,
                    "assertions": assertions,
                }
            },
            "end_to_end": {},
        }

    passing = harness.build_report(retrieval, reasoning, thresholds, artifact_with(36, 1))
    row = next(r for r in passing["metrics"] if r.key == "citation_coverage")
    assert abs(row.value - 36 / 37) < 1e-9
    assert row.passed is True

    failing = harness.build_report(retrieval, reasoning, thresholds, artifact_with(35, 2))
    row = next(r for r in failing["metrics"] if r.key == "citation_coverage")
    assert abs(row.value - 35 / 37) < 1e-9
    assert row.passed is False


# --- gate FAILS on generation-artifact staleness --------------------------


def test_gate_fails_on_missing_generation_artifact(tmp_path):
    result = harness.run_gate(
        retrieval_path=harness.RETRIEVAL_ARTIFACT,
        reasoning_path=harness.REASONING_ARTIFACT,
        generation_path=tmp_path / "does_not_exist.json",
        snapshot_path=harness.SNAPSHOT_MANIFEST,
        thresholds_path=harness.THRESHOLDS_PATH,
    )
    assert not result.passed
    stale = next(c for c in result.checks if c.name == "staleness:generation-artifact")
    assert not stale.passed
    assert "missing" in stale.detail


def test_gate_fails_on_wrong_generation_model(tmp_path):
    stale = copy.deepcopy(_artifact())
    stale["model"] = "claude-opus-4-8"  # not the pinned generation model
    stale_path = _write(tmp_path / "generation_wrong_model.json", stale)
    result = harness.run_gate(
        retrieval_path=harness.RETRIEVAL_ARTIFACT,
        reasoning_path=harness.REASONING_ARTIFACT,
        generation_path=stale_path,
        snapshot_path=harness.SNAPSHOT_MANIFEST,
        thresholds_path=harness.THRESHOLDS_PATH,
    )
    assert not result.passed
    check = next(c for c in result.checks if c.name == "staleness:generation-artifact")
    assert not check.passed


def test_gate_fails_on_wrong_generation_prompt_version(tmp_path):
    stale = copy.deepcopy(_artifact())
    stale["prompt_version"] = "generate-v0-unpinned"  # not the pinned generation prompt version
    stale_path = _write(tmp_path / "generation_wrong_prompt.json", stale)
    result = harness.run_gate(
        retrieval_path=harness.RETRIEVAL_ARTIFACT,
        reasoning_path=harness.REASONING_ARTIFACT,
        generation_path=stale_path,
        snapshot_path=harness.SNAPSHOT_MANIFEST,
        thresholds_path=harness.THRESHOLDS_PATH,
    )
    assert not result.passed


# --- committed gate stays green -------------------------------------------


def test_committed_gate_passes_with_generation():
    result = harness.run_gate()
    assert result.passed, [f"{c.name}: {c.detail}" for c in result.checks if not c.passed]
    names = {c.name for c in result.checks}
    assert "floor:citation_coverage" in names
    assert "staleness:generation-artifact" in names


# --- no-API guard ----------------------------------------------------------


def test_score_path_constructs_no_anthropic_client(monkeypatch):
    import anthropic

    def _boom(*args, **kwargs):
        raise AssertionError("live Anthropic client constructed in a no-API path")

    monkeypatch.setattr(anthropic, "Anthropic", _boom)
    scored = score_mod.score_generation(_artifact())
    assert scored["citation_coverage"]["coverage"] == 1.0
    assert scored["abstention_correctness"]["accuracy"] == pytest.approx(0.92)
