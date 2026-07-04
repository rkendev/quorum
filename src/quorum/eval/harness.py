"""Consolidated Phase 4 eval harness: recompute every metric from committed
artifacts, hold them against the locked thresholds, and run the regression gate.

One entry point loads the two committed artifacts and the gold, recomputes each
available metric with no API call and no database, and returns a structured
report. The same recompute drives both the unified report (`make eval`) and the
regression gate (`make eval-gate`); the gate adds a per-artifact staleness guard
and the contradiction canary.

The numbers reproduce because scoring reuses the Phase 2 retrieval scorer
(:func:`quorum.retrieval.evaluate.score_artifact`) and the Phase 3 reasoning
scorer (:func:`quorum.reasoning.evaluate.score_outputs`), both of which recompute
from stored model outputs rather than re-calling the model.

The gate is forward-looking regression protection. It is green-by-construction on
Phase 4's frozen artifacts and bites only when the scorer code, the confidence
formula, the gold, or the artifacts change. It does not validate current quality;
the printed numbers are recomputed, not asserted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from ..generate.answer import GENERATE_PROMPT_VERSION as PINNED_GENERATE_PROMPT_VERSION
from ..generate.answer import GENERATION_MODEL as PINNED_GENERATE_MODEL
from ..generate.score import score_generation
from ..ingest.embeddings import MODEL_NAME as PINNED_EMBED_MODEL
from ..ingest.embeddings import MODEL_REVISION as PINNED_EMBED_REVISION
from ..judge.faithfulness import JUDGE_MODEL as PINNED_JUDGE_MODEL
from ..judge.faithfulness import JUDGE_PROMPT_VERSION as PINNED_JUDGE_PROMPT_VERSION
from ..judge.score import FAITHFULNESS_ARTIFACT, score_faithfulness
from ..llm.client import DEFAULT_MODEL as PINNED_CLAUDE_MODEL
from ..llm.client import PROMPT_VERSION as PINNED_PROMPT_VERSION
from ..reasoning.evaluate import score_outputs
from ..retrieval.evaluate import score_artifact

ROOT = Path(__file__).resolve().parents[3]
RETRIEVAL_ARTIFACT = ROOT / "data" / "retrieval_eval_results.json"
REASONING_ARTIFACT = ROOT / "data" / "reasoning_outputs.json"
GENERATION_ARTIFACT = ROOT / "data" / "generation_outputs.json"
SNAPSHOT_MANIFEST = ROOT / "data" / "snapshot_manifest.json"
THRESHOLDS_PATH = ROOT / "eval" / "thresholds.yaml"

PRIMARY_RECALL_K = 10

# The 4 confident contradicts of the Phase 4a re-curated gold. Each must stay
# flagged `contradicts` in the reasoning artifact; this guards against a future
# verdict regeneration silently dropping a real disagreement.
CANARY_CONTRADICTS = [
    ("ccs_cost_effectiveness:cc8", "ccs_cost_effectiveness:cc9"),
    ("ccs_cost_effectiveness:cc4", "ccs_cost_effectiveness:cc9"),
    ("ccs_cost_effectiveness:cc7", "ccs_cost_effectiveness:cc9"),
    ("nuclear_decarbonization:nd6", "nuclear_decarbonization:nd8"),
]


# --- thresholds -----------------------------------------------------------


def load_thresholds(path: Path = THRESHOLDS_PATH) -> dict[str, Any]:
    """Load the committed thresholds config."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# --- recompute (no API, no DB) --------------------------------------------


@dataclass
class MetricRow:
    """One metric in the unified report.

    `value` is None for pending (uncomputed) metrics. `floor` and `passed` are
    set only for gated metrics; passed is None for report/pending rows.
    """

    key: str
    status: str
    value: Optional[float] = None
    floor: Optional[float] = None
    passed: Optional[bool] = None
    note: str = ""


def _metric_value(
    key: str,
    recall: dict,
    reasoning: dict,
    generation: Optional[dict],
    faithfulness: Optional[dict] = None,
) -> Optional[float]:
    """The recomputed value for a metric key, or None if not yet computed."""
    if key == "context_recall_at_10":
        return recall["mean"][PRIMARY_RECALL_K]
    if key == "confidence_rank_spearman":
        return reasoning["confidence_rank"]["spearman_mean"]
    if key == "contradiction_recall":
        return reasoning["contradiction_recall"]["mean"]
    if generation is not None:
        if key == "citation_coverage":
            return generation["citation_coverage"]["coverage"]
        if key == "abstention_correctness":
            return generation["abstention_correctness"]["accuracy"]
    if faithfulness is not None and key == "faithfulness":
        # Report-only (v1.2). Strict: supported / total over the holdout artifact.
        return faithfulness["faithfulness"]
    # Generation or faithfulness artifact absent: those metrics stay uncomputed.
    return None


def build_report(
    retrieval_artifact: dict[str, Any],
    reasoning_artifact: dict[str, Any],
    thresholds: dict[str, Any],
    generation_artifact: Optional[dict[str, Any]] = None,
    faithfulness_artifact: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Recompute every available metric and hold it against the thresholds.

    Pure given its inputs: the metric values come from the Phase 2, Phase 3,
    Phase 5a, and Phase 6 (v1.2 judge) scorers over the passed artifacts, so the
    same artifacts give the same report on every call.
    """
    recall = score_artifact(retrieval_artifact)
    reasoning = score_outputs(reasoning_artifact)
    generation = score_generation(generation_artifact) if generation_artifact is not None else None
    faithfulness = (
        score_faithfulness(faithfulness_artifact) if faithfulness_artifact is not None else None
    )

    rows: list[MetricRow] = []
    for key, cfg in thresholds["metrics"].items():
        status = cfg["status"]
        value = _metric_value(key, recall, reasoning, generation, faithfulness)
        row = MetricRow(key=key, status=status, value=value)
        if status == "gated":
            row.floor = cfg["floor"]
            row.passed = value is not None and value >= cfg["floor"]
        elif status == "pending":
            row.note = "Phase 5 (generation)"
        rows.append(row)

    return {
        "metrics": rows,
        "recall": recall,
        "reasoning": reasoning,
        "generation": generation,
        "faithfulness": faithfulness,
        "confidence_rank_kendall": reasoning["confidence_rank"]["kendall_mean"],
        "extraction_spot_check": reasoning["extraction_spot_check"],
        "model": reasoning_artifact.get("model"),
        "prompt_version": reasoning_artifact.get("prompt_version"),
    }


# --- gate checks ----------------------------------------------------------


@dataclass
class Check:
    """A single named pass/fail check in the gate."""

    name: str
    passed: bool
    detail: str


@dataclass
class GateResult:
    """Outcome of the full gate: ordered checks plus the overall verdict."""

    checks: list[Check] = field(default_factory=list)
    report: Optional[dict[str, Any]] = None

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def add(self, name: str, passed: bool, detail: str) -> None:
        self.checks.append(Check(name, passed, detail))


def _load_json(path: Path) -> Optional[dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def check_staleness(
    retrieval_artifact: Optional[dict[str, Any]],
    reasoning_artifact: Optional[dict[str, Any]],
    snapshot_manifest: Optional[dict[str, Any]],
    generation_artifact: Optional[dict[str, Any]] = None,
    faithfulness_artifact: Optional[dict[str, Any]] = None,
) -> list[Check]:
    """Per-artifact provenance guard against the pinned model and revisions.

    Any missing artifact, or any artifact whose recorded provenance does not
    match the pin, fails. The corpus snapshot id is checked only if the retrieval
    artifact records one (it is optional in the Phase 2 config). The faithfulness
    metric is report-only, but its artifact is still guarded like the other arms:
    a missing or stale judge artifact fails the gate the same way.
    """
    checks: list[Check] = []

    # reasoning_outputs.json: pinned Claude model + prompt version.
    if reasoning_artifact is None:
        checks.append(Check("staleness:reasoning-artifact", False, "missing reasoning artifact"))
    else:
        model = reasoning_artifact.get("model")
        prompt = reasoning_artifact.get("prompt_version")
        ok = model == PINNED_CLAUDE_MODEL and prompt == PINNED_PROMPT_VERSION
        checks.append(
            Check(
                "staleness:reasoning-artifact",
                ok,
                f"model={model} prompt={prompt} "
                f"(pinned {PINNED_CLAUDE_MODEL} / {PINNED_PROMPT_VERSION})",
            )
        )

    # generation_outputs.json: pinned generation model + prompt version.
    if generation_artifact is None:
        checks.append(Check("staleness:generation-artifact", False, "missing generation artifact"))
    else:
        model = generation_artifact.get("model")
        prompt = generation_artifact.get("prompt_version")
        ok = model == PINNED_GENERATE_MODEL and prompt == PINNED_GENERATE_PROMPT_VERSION
        checks.append(
            Check(
                "staleness:generation-artifact",
                ok,
                f"model={model} prompt={prompt} "
                f"(pinned {PINNED_GENERATE_MODEL} / {PINNED_GENERATE_PROMPT_VERSION})",
            )
        )

    # faithfulness_outputs.json: pinned judge model + prompt version (v1.2).
    # Report-only, but a stale or missing judge artifact fails the gate the same
    # way, so the committed number cannot silently drift or disappear.
    if faithfulness_artifact is None:
        checks.append(
            Check("staleness:faithfulness-artifact", False, "missing faithfulness artifact")
        )
    else:
        model = faithfulness_artifact.get("model")
        prompt = faithfulness_artifact.get("prompt_version")
        ok = model == PINNED_JUDGE_MODEL and prompt == PINNED_JUDGE_PROMPT_VERSION
        checks.append(
            Check(
                "staleness:faithfulness-artifact",
                ok,
                f"model={model} prompt={prompt} "
                f"(pinned {PINNED_JUDGE_MODEL} / {PINNED_JUDGE_PROMPT_VERSION})",
            )
        )

    # retrieval_eval_results.json: pinned embedding model + revision, and the
    # corpus snapshot id if the config records one.
    if retrieval_artifact is None:
        checks.append(Check("staleness:retrieval-artifact", False, "missing retrieval artifact"))
    else:
        cfg = retrieval_artifact.get("config", {})
        model = cfg.get("embedding_model")
        rev = cfg.get("embedding_model_revision")
        ok = model == PINNED_EMBED_MODEL and rev == PINNED_EMBED_REVISION
        detail = (
            f"embedding_model={model} revision={rev} "
            f"(pinned {PINNED_EMBED_MODEL} / {PINNED_EMBED_REVISION})"
        )
        recorded_snapshot = cfg.get("corpus_snapshot_id") or cfg.get("snapshot_id")
        if recorded_snapshot is not None:
            manifest_snapshot = (snapshot_manifest or {}).get("snapshot_id")
            snap_ok = recorded_snapshot == manifest_snapshot
            ok = ok and snap_ok
            detail += f"; snapshot_id={recorded_snapshot} (manifest {manifest_snapshot})"
        checks.append(Check("staleness:retrieval-artifact", ok, detail))

    return checks


def check_canary(reasoning_artifact: Optional[dict[str, Any]]) -> list[Check]:
    """The 4 confident contradicts must still be flagged `contradicts`.

    Each canary detection must also keep both source ids: the corroboration
    thesis is that a flagged disagreement names the two sources it is between, so
    a future regeneration that kept the verdict but dropped a source id is a
    grounding regression the gate should catch.
    """
    if reasoning_artifact is None:
        return [Check("canary:confident-contradicts", False, "missing reasoning artifact")]
    det_by_pair = {
        tuple(sorted([d["claim_a_id"], d["claim_b_id"]])): d
        for d in reasoning_artifact.get("detections", [])
    }
    checks: list[Check] = []
    for pair in CANARY_CONTRADICTS:
        det = det_by_pair.get(tuple(sorted(pair)))
        verdict = det["verdict"] if det else None
        has_sources = bool(det and det.get("source_a_id") and det.get("source_b_id"))
        passed = verdict == "contradicts" and has_sources
        detail = f"{pair[0]} | {pair[1]} -> {verdict}"
        if det and not has_sources:
            detail += " (missing source id)"
        checks.append(
            Check(f"canary:{pair[0].split(':')[1]}/{pair[1].split(':')[1]}", passed, detail)
        )
    return checks


def run_gate(
    *,
    retrieval_path: Path = RETRIEVAL_ARTIFACT,
    reasoning_path: Path = REASONING_ARTIFACT,
    generation_path: Path = GENERATION_ARTIFACT,
    faithfulness_path: Path = FAITHFULNESS_ARTIFACT,
    snapshot_path: Path = SNAPSHOT_MANIFEST,
    thresholds_path: Path = THRESHOLDS_PATH,
) -> GateResult:
    """Recompute gated metrics and enforce staleness + canary. No API, no DB.

    Returns a GateResult with one Check per gate condition. Missing or stale
    artifacts fail without raising, so the gate reports cleanly instead of
    crashing on a deleted file.
    """
    thresholds = load_thresholds(thresholds_path)
    retrieval_artifact = _load_json(retrieval_path)
    reasoning_artifact = _load_json(reasoning_path)
    generation_artifact = _load_json(generation_path)
    faithfulness_artifact = _load_json(faithfulness_path)
    snapshot_manifest = _load_json(snapshot_path)

    result = GateResult()

    # Staleness first: a stale or missing artifact invalidates the metrics. A
    # failure here is recorded as a check, so it folds into result.passed.
    result.checks.extend(
        check_staleness(
            retrieval_artifact,
            reasoning_artifact,
            snapshot_manifest,
            generation_artifact,
            faithfulness_artifact,
        )
    )

    # Gated metric floors. Only recompute if all required artifacts loaded;
    # otherwise the staleness failures above already fail the gate.
    if (
        retrieval_artifact is not None
        and reasoning_artifact is not None
        and generation_artifact is not None
    ):
        report = build_report(
            retrieval_artifact,
            reasoning_artifact,
            thresholds,
            generation_artifact,
            faithfulness_artifact,
        )
        result.report = report
        for row in report["metrics"]:
            if row.status != "gated":
                continue
            result.add(
                f"floor:{row.key}",
                bool(row.passed),
                f"{row.value:.4f} >= floor {row.floor:.4f}"
                if row.value is not None
                else "metric not computed",
            )
    else:
        result.add("floor:context_recall_at_10", False, "artifact unavailable")

    # Canary.
    result.checks.extend(check_canary(reasoning_artifact))

    return result


# --- formatting -----------------------------------------------------------


def _fmt_value(value: Optional[float]) -> str:
    return "    n/a" if value is None else f"{value:.3f}"


def _fmt_floor(row: MetricRow) -> str:
    return f"{row.floor:.3f}" if row.floor is not None else "  -"


def _fmt_passfail(row: MetricRow) -> str:
    if row.status != "gated":
        return "  -"
    return "PASS" if row.passed else "FAIL"


def format_report(report: dict[str, Any]) -> str:
    """Render the unified metric table plus the report-only companions."""
    lines: list[str] = []
    lines.append(
        f"Quorum eval (recomputed from committed artifacts; "
        f"model={report['model']} prompt={report['prompt_version']})"
    )
    lines.append("")
    header = f"  {'metric':<26}{'value':>8}{'status':>9}{'floor':>8}{'gate':>7}"
    lines.append(header)
    lines.append(f"  {'-' * 26}{'-' * 8}{'-' * 9}{'-' * 8}{'-' * 7}")
    for row in report["metrics"]:
        note = f"   {row.note}" if row.note else ""
        lines.append(
            f"  {row.key:<26}{_fmt_value(row.value):>8}{row.status:>9}"
            f"{_fmt_floor(row):>8}{_fmt_passfail(row):>7}{note}"
        )
    lines.append("")
    lines.append(
        f"  report-only companion: confidence_rank_kendall = "
        f"{_fmt_value(report['confidence_rank_kendall'])} "
        f"(small-n, directional; not gated)"
    )
    gen = report.get("generation")
    if gen is not None:
        cc = gen["citation_coverage"]
        ab = gen["abstention_correctness"]
        lines.append("")
        lines.append("  generation metrics (recomputed from data/generation_outputs.json)")
        lines.append(
            f"    citation-coverage   {cc['coverage']:.3f}  "
            f"({cc['covered']}/{cc['assertions']} cited-question assertions resolve) [gated]"
        )
        lines.append(
            f"    abstention-correct  {ab['accuracy']:.3f}  "
            f"({ab['correct']}/{ab['total']} questions abstain as the gold expects) [gated]"
        )
        thr = gen.get("abstention_confidence_threshold")
        if thr is not None:
            lines.append(
                f"    abstention threshold = {thr} (max claim confidence > threshold to answer)"
            )
    fai = report.get("faithfulness")
    if fai is not None:
        lines.append("")
        lines.append("  faithfulness judge (report-only, v1.2; recomputed from the artifact)")
        lines.append(
            f"    faithfulness (strict)  {fai['faithfulness']:.3f}  "
            f"({fai['supported']}/{fai['assertions']} cited assertions supported by their "
            f"source) [report]"
        )
        lines.append(
            f"    partial rate {fai['partial_rate']:.3f}, not-supported rate "
            f"{fai['not_supported_rate']:.3f}; judge {fai['model']} / {fai['prompt_version']}, "
            f"scope {fai['scope']} ({fai['answered_questions']} answered, "
            f"{fai['abstained_questions']} abstained)"
        )
        lines.append(
            "    naming: called faithfulness only if human validation clears "
            "agreement >= 0.85 and kappa >= 0.7; otherwise judge-agreement"
        )
    lines.append("")
    lines.append("  extraction spot-check (gold vs extracted claim counts, qualitative)")
    lines.append(f"    {'question':<28}{'sources':>8}{'gold':>7}{'extracted':>11}")
    lines.append(f"    {'-' * 28}{'-' * 8}{'-' * 7}{'-' * 11}")
    spot = report["extraction_spot_check"]
    for qk in sorted(spot):
        s = spot[qk]
        lines.append(
            f"    {qk:<28}{s['sources']:>8}{s['gold_claims']:>7}{s['extracted_claims']:>11}"
        )
    return "\n".join(lines)


def format_gate(result: GateResult) -> str:
    """Render the gate as one pass/fail line per check plus the verdict."""
    lines: list[str] = ["Quorum eval-gate (no API, no DB)"]
    lines.append("")
    for c in result.checks:
        mark = "PASS" if c.passed else "FAIL"
        lines.append(f"  [{mark}] {c.name:<34} {c.detail}")
    lines.append("")
    lines.append(f"  GATE: {'PASS' if result.passed else 'FAIL'}")
    return "\n".join(lines)


# --- CLI ------------------------------------------------------------------


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="quorum-eval", description="Consolidated eval harness and regression gate"
    )
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("report", help="print the unified metric report (default)")
    sub.add_parser("gate", help="run the regression gate; non-zero exit on failure")
    args = parser.parse_args(argv)

    if args.cmd == "gate":
        result = run_gate()
        print(format_gate(result))
        return 0 if result.passed else 1

    # default: report
    thresholds = load_thresholds()
    retrieval_artifact = _load_json(RETRIEVAL_ARTIFACT)
    reasoning_artifact = _load_json(REASONING_ARTIFACT)
    generation_artifact = _load_json(GENERATION_ARTIFACT)
    faithfulness_artifact = _load_json(FAITHFULNESS_ARTIFACT)
    report = build_report(
        retrieval_artifact,
        reasoning_artifact,
        thresholds,
        generation_artifact,
        faithfulness_artifact,
    )
    print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
