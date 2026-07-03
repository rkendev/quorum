"""Reasoning eval: component level (gated) and end-to-end (reported).

Component level is the gated, primary measure. Gold claims and gold adversarial
pairs are fed in directly so all five questions run regardless of the retrieval
ceiling. The detector runs over the needed gold pairs (live, capped); every
verdict plus the extraction spot-check is written to data/reasoning_outputs.json
with the model and prompt version. A separate scorer recomputes the metrics from
that artifact with no API call, so the numbers reproduce.

Metrics:
- contradiction-recall: of the gold ``contradicts`` pairs, the fraction the
  detector flags. Per question + mean.
- confidence-rank agreement: Spearman and Kendall between the code-computed
  ranking and the gold ``expert_confidence_rank``, per question + mean. The
  abstention question (carbon tax) is excluded; you do not rank claims you are
  abstaining on. Small-n and noisy, reported as directional and NOT tuned to.
- extraction spot-check: extractor over the gold docs, coverage vs gold_claims,
  qualitative, not a gate.

End-to-end (retrieve -> extract -> detect -> confidence) is built and reported
separately and qualitatively; the renewable-grid question shows the Phase 2
retrieval ceiling.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

from ..claims.extract import extract_claims, extraction_cache_key
from ..confidence.score import ranked_claim_ids, score_claims
from ..contradiction.detect import PairVerdict, detect_pair, detection_cache_key
from ..label.paths import (
    ADVERSARIAL_TEMPLATE_PATH,
    GOLDEN_TEMPLATE_PATH,
    ROOT,
    load_models,
)
from ..llm.client import LLMClient
from . import metrics
from .corpus import load_doc_texts

OUTPUTS_PATH = ROOT / "data" / "reasoning_outputs.json"

_models = load_models()


def question_key(claim_id: str) -> str:
    """The question id is the prefix before ':' in a claim id."""
    return claim_id.split(":", 1)[0]


def abstention_question_key(question: str) -> str:
    """A stable key for a structural-abstention row, which has zero claims and so
    no claim id to take a prefix from. Slugged from the question text: it never
    contains ':' and never collides with a claim-prefix key."""
    slug = re.sub(r"[^a-z0-9]+", "_", question.lower()).strip("_")
    return f"abstain_{slug}"


class GoldRow:
    """A gold question with its claims, expert rank, and abstention flag."""

    def __init__(self, raw: dict[str, Any]) -> None:
        row = _models.GoldenRow(**raw)
        self.question = row.question
        self.gold_sources = list(row.gold_sources)
        self.gold_claims = list(row.gold_claims)
        self.expert_confidence_rank = list(row.expert_confidence_rank)
        self.expected_abstention = row.expected_abstention
        # A zero-corroboration abstention question carries no claims; key it off the
        # question text instead of a (non-existent) first claim.
        self.question_key = (
            question_key(self.gold_claims[0].claim_id)
            if self.gold_claims
            else abstention_question_key(self.question)
        )


def load_gold_rows(path: Path = GOLDEN_TEMPLATE_PATH) -> list[GoldRow]:
    rows: list[GoldRow] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(GoldRow(json.loads(line)))
    return rows


def load_adversarial(path: Path = ADVERSARIAL_TEMPLATE_PATH) -> list[Any]:
    pairs: list[Any] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            pairs.append(_models.AdversarialPair(**json.loads(line)))
    return pairs


# --- planning -------------------------------------------------------------


def build_plan(rows: list[GoldRow], adversarial: list[Any]) -> dict[str, Any]:
    """Enumerate the full component-eval work without running anything.

    Returns the ordered extraction sources, the source->question map, the
    per-source gold-claim counts, and the deduped detection pairs (canonical by
    claim-id order), each tagged with its kinds and gold label.
    """
    claim_by_id = {c.claim_id: c for row in rows for c in row.gold_claims}

    sources: list[str] = []
    src_question: dict[str, str] = {}
    gold_count: dict[str, int] = {}
    for row in rows:
        for c in row.gold_claims:
            gold_count[c.source_id] = gold_count.get(c.source_id, 0) + 1
            if c.source_id not in src_question:
                src_question[c.source_id] = row.question_key
                sources.append(c.source_id)

    pairs: dict[tuple[str, str], dict[str, Any]] = {}

    def add_pair(a: Any, b: Any, kind: str, gold_label: Optional[str] = None) -> None:
        key = tuple(sorted([a.claim_id, b.claim_id]))
        if key not in pairs:
            ca, cb = (a, b) if a.claim_id <= b.claim_id else (b, a)
            pairs[key] = {"claim_a": ca, "claim_b": cb, "kinds": set(), "gold_label": None}
        pairs[key]["kinds"].add(kind)
        if gold_label is not None:
            pairs[key]["gold_label"] = gold_label

    for row in rows:
        cl = row.gold_claims
        for i in range(len(cl)):
            for j in range(i + 1, len(cl)):
                if cl[i].source_id != cl[j].source_id:
                    add_pair(cl[i], cl[j], "cross_source")

    for ap in adversarial:
        add_pair(claim_by_id[ap.claim_a_id], claim_by_id[ap.claim_b_id], "adversarial", ap.label)

    return {
        "claim_by_id": claim_by_id,
        "sources": sources,
        "src_question": src_question,
        "gold_count": gold_count,
        "pairs": pairs,
    }


# --- running --------------------------------------------------------------


def _progress(kind: str, i: int, total: int, detail: str) -> None:
    """Unbuffered one-line [i/total] counter to stderr. Long regen runs over the
    full pair set need visible progress; a silent loop reads as a hang on the VPS."""
    print(f"[{i}/{total}] {kind} {detail}", file=sys.stderr, flush=True)


def run_extractions(
    client: LLMClient,
    sources: list[str],
    plan: dict[str, Any],
    rows: list[GoldRow],
) -> list[dict[str, Any]]:
    doc_texts = load_doc_texts()
    question_by_key = {r.question_key: r.question for r in rows}
    records: list[dict[str, Any]] = []
    total = len(sources)
    for i, sid in enumerate(sources, start=1):
        _progress("extract", i, total, sid)
        text = doc_texts.get(sid, "")
        qk = plan["src_question"][sid]
        claims = extract_claims(text, sid, client=client, question=question_by_key[qk])
        records.append(
            {
                "cache_key": extraction_cache_key(sid, text, client.prompt_version),
                "source_id": sid,
                "question_key": qk,
                "gold_claim_count": plan["gold_count"][sid],
                "extracted_count": len(claims),
                "claims": [{"claim_text": c.claim_text, "polarity": c.polarity} for c in claims],
            }
        )
    return records


def run_detections(
    client: LLMClient, pair_keys: list[tuple[str, str]], plan: dict[str, Any]
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    keys = sorted(pair_keys)
    total = len(keys)
    for i, key in enumerate(keys, start=1):
        p = plan["pairs"][key]
        a, b = p["claim_a"], p["claim_b"]
        _progress("detect", i, total, f"{a.claim_id} vs {b.claim_id}")
        verdict = detect_pair(a, b, client=client)
        records.append(
            {
                "cache_key": detection_cache_key(
                    a.claim_id, b.claim_id, a.claim_text, b.claim_text, client.prompt_version
                ),
                "claim_a_id": verdict.claim_a_id,
                "claim_b_id": verdict.claim_b_id,
                "source_a_id": verdict.source_a_id,
                "source_b_id": verdict.source_b_id,
                "verdict": verdict.verdict,
                "kinds": sorted(p["kinds"]),
                "gold_label": p["gold_label"],
            }
        )
    return records


def run_component_eval(client: LLMClient, *, outputs_path: Path = OUTPUTS_PATH) -> dict[str, Any]:
    """Run the full component eval (extract spot-check + detect), write artifact."""
    rows = load_gold_rows()
    adversarial = load_adversarial()
    plan = build_plan(rows, adversarial)

    extractions = run_extractions(client, plan["sources"], plan, rows)
    detections = run_detections(client, list(plan["pairs"].keys()), plan)

    artifact = {
        "model": client.model,
        "prompt_version": client.prompt_version,
        "generated_with_api": not client.is_replay,
        "questions": [
            {
                "question_key": r.question_key,
                "question": r.question,
                "expected_abstention": r.expected_abstention,
                "expert_confidence_rank": r.expert_confidence_rank,
            }
            for r in rows
        ],
        "detections": detections,
        "extractions": extractions,
    }
    outputs_path.parent.mkdir(parents=True, exist_ok=True)
    outputs_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    return artifact


# --- scoring (no API) -----------------------------------------------------


def score_outputs(artifact: dict[str, Any]) -> dict[str, Any]:
    """Recompute contradiction-recall and confidence-rank from a stored artifact.

    Gold (claims, expert rank, adversarial labels) is reloaded from the fixtures;
    the detector verdicts come from the artifact. No API call, so live and
    score-only paths return identical numbers.
    """
    rows = load_gold_rows()
    adversarial = load_adversarial()
    detections = artifact["detections"]

    verdict_by_pair: dict[tuple[str, str], str] = {
        tuple(sorted([d["claim_a_id"], d["claim_b_id"]])): d["verdict"] for d in detections
    }

    # contradiction-recall over the gold contradicts pairs, per question.
    flag: dict[str, int] = {}
    total: dict[str, int] = {}
    for ap in adversarial:
        if ap.label != "contradicts":
            continue
        qk = question_key(ap.claim_a_id)
        total[qk] = total.get(qk, 0) + 1
        key = tuple(sorted([ap.claim_a_id, ap.claim_b_id]))
        if verdict_by_pair.get(key) == "contradicts":
            flag[qk] = flag.get(qk, 0) + 1

    recall_per_q = {qk: metrics.recall(flag.get(qk, 0), total[qk]) for qk in total}
    recall_values = [recall_per_q[qk] for qk in recall_per_q]
    recall_mean = metrics.mean_ignoring_nan(recall_values)

    # confidence-rank over non-abstention questions.
    pv_list = [
        PairVerdict(
            d["claim_a_id"], d["claim_b_id"], d["source_a_id"], d["source_b_id"], d["verdict"]
        )
        for d in detections
    ]
    conf_per_q: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.expected_abstention:
            continue
        ids = {c.claim_id for c in row.gold_claims}
        verdicts = [v for v in pv_list if v.claim_a_id in ids and v.claim_b_id in ids]
        scores = score_claims(row.gold_claims, verdicts)
        pred = ranked_claim_ids(scores)
        conf_per_q[row.question_key] = {
            "spearman": metrics.spearman(pred, row.expert_confidence_rank),
            "kendall": metrics.kendall_tau(pred, row.expert_confidence_rank),
            "pred_rank": pred,
            "gold_rank": row.expert_confidence_rank,
        }
    spearman_values = [c["spearman"] for c in conf_per_q.values()]
    spearman_mean = metrics.mean_ignoring_nan(spearman_values)
    kendall_mean = metrics.mean_ignoring_nan([c["kendall"] for c in conf_per_q.values()])
    # Bootstrap 90 percent CI for the Spearman mean: the v1.1 flip criterion is a
    # half-width small enough that the mean is not an artifact of a handful of
    # noisy per-question rankings. Seeded, so the recompute stays bit-stable.
    spearman_ci = metrics.bootstrap_mean_ci(spearman_values, confidence=0.90)

    # extraction spot-check, qualitative coverage by question.
    spot: dict[str, dict[str, int]] = {}
    for ext in artifact.get("extractions", []):
        qk = ext["question_key"]
        agg = spot.setdefault(qk, {"sources": 0, "gold_claims": 0, "extracted_claims": 0})
        agg["sources"] += 1
        agg["gold_claims"] += ext["gold_claim_count"]
        agg["extracted_claims"] += ext["extracted_count"]

    return {
        "model": artifact.get("model"),
        "prompt_version": artifact.get("prompt_version"),
        "contradiction_recall": {
            "per_question": recall_per_q,
            "mean": recall_mean,
        },
        "confidence_rank": {
            "per_question": conf_per_q,
            "spearman_mean": spearman_mean,
            "kendall_mean": kendall_mean,
            "rankable_n": spearman_ci["n"],
            "spearman_ci90_low": spearman_ci["low"],
            "spearman_ci90_high": spearman_ci["high"],
            "spearman_ci90_half_width": spearman_ci["half_width"],
        },
        "extraction_spot_check": spot,
    }


# --- probe ----------------------------------------------------------------


def smallest_question(plan: dict[str, Any]) -> str:
    """The question with the fewest planned calls, for the cheapest probe."""
    sizes: dict[str, int] = {}
    for sid, qk in plan["src_question"].items():
        sizes[qk] = sizes.get(qk, 0) + 1
    for p in plan["pairs"].values():
        qk = question_key(p["claim_a"].claim_id)
        sizes[qk] = sizes.get(qk, 0) + 1
    return min(sizes, key=lambda k: (sizes[k], k))


def run_probe(client: LLMClient, *, probe_question: Optional[str] = None) -> dict[str, Any]:
    """Run extract + detect on one question, measure per-call cost, project full spend.

    Does not run the full eval. The projection multiplies the measured mean
    per-call cost by the full plan's exact call counts (about 30 extractions plus
    the deduped within-question cross-source and adversarial pairs).
    """
    rows = load_gold_rows()
    adversarial = load_adversarial()
    plan = build_plan(rows, adversarial)

    probe_q = probe_question or smallest_question(plan)
    probe_sources = [s for s in plan["sources"] if plan["src_question"][s] == probe_q]
    probe_pairs = [
        k for k, p in plan["pairs"].items() if question_key(p["claim_a"].claim_id) == probe_q
    ]

    run_extractions(client, probe_sources, plan, rows)
    run_detections(client, probe_pairs, plan)

    extract_calls = [c for c in client.calls if c.kind == "extract"]
    detect_calls = [c for c in client.calls if c.kind == "detect"]
    mean_extract = (
        sum(c.cost_usd for c in extract_calls) / len(extract_calls) if extract_calls else 0.0
    )
    mean_detect = sum(c.cost_usd for c in detect_calls) / len(detect_calls) if detect_calls else 0.0

    total_extractions = len(plan["sources"])
    total_detections = len(plan["pairs"])
    projected = mean_extract * total_extractions + mean_detect * total_detections

    return {
        "probe_question": probe_q,
        "probe_extractions": len(extract_calls),
        "probe_detections": len(detect_calls),
        "mean_extract_cost_usd": mean_extract,
        "mean_detect_cost_usd": mean_detect,
        "measured_cost_usd": client.cumulative_cost_usd,
        "full_extractions": total_extractions,
        "full_detections": total_detections,
        "full_calls": total_extractions + total_detections,
        "projected_full_cost_usd": projected,
        "spend_cap_usd": client.spend_cap_usd,
        "cost_summary": client.cost_summary(),
    }


# --- end-to-end (reported, qualitative) -----------------------------------


# End-to-end is qualitative, so its cost is bounded explicitly rather than left
# to the C(n,2) fan-out over freshly extracted claims. Dropped pairs are logged,
# not silently truncated.
E2E_MAX_SOURCES = 6
E2E_MAX_CLAIMS_PER_SOURCE = 3
E2E_MAX_PAIRS = 60


RETRIEVAL_ARTIFACT_PATH = ROOT / "data" / "retrieval_eval_results.json"


def _end_to_end_over_sources(
    client: LLMClient,
    question: str,
    ranked_sources: list[str],
    retrieval_source: str,
    *,
    gold_sources: Optional[list[str]] = None,
    max_sources: int = E2E_MAX_SOURCES,
    max_claims_per_source: int = E2E_MAX_CLAIMS_PER_SOURCE,
    max_pairs: int = E2E_MAX_PAIRS,
) -> dict[str, Any]:
    """extract -> detect -> confidence over a ranked source list (bounded)."""
    used_sources = ranked_sources[:max_sources]
    doc_texts = load_doc_texts()

    claims: list[Any] = []
    for sid in used_sources:
        text = doc_texts.get(sid, "")
        if not text:
            continue
        extracted = extract_claims(text, sid, client=client, question=question)
        claims.extend(extracted[:max_claims_per_source])

    candidate_pairs = [
        (claims[i], claims[j])
        for i in range(len(claims))
        for j in range(i + 1, len(claims))
        if claims[i].source_id != claims[j].source_id
    ]
    detected_pairs = candidate_pairs[:max_pairs]
    verdicts: list[PairVerdict] = [detect_pair(a, b, client=client) for a, b in detected_pairs]

    scores = score_claims(claims, verdicts)
    top = scores[0] if scores else None
    result: dict[str, Any] = {
        "question": question,
        "retrieval_source": retrieval_source,
        "retrieved_sources": ranked_sources,
        "used_sources": used_sources,
        "extracted_claims": len(claims),
        "candidate_cross_source_pairs": len(candidate_pairs),
        "detected_pairs": len(detected_pairs),
        "pairs_dropped_by_cap": max(0, len(candidate_pairs) - len(detected_pairs)),
        "top_claim_id": top.claim_id if top else None,
        "top_confidence": round(top.confidence, 4) if top else None,
        "scores": scores,
    }
    if gold_sources is not None:
        gold_in_used = sum(1 for g in gold_sources if g in used_sources)
        result["gold_sources"] = gold_sources
        result["gold_sources_used"] = gold_in_used
        result["retrieval_ceiling"] = f"{gold_in_used}/{len(gold_sources)} gold sources reached"
    return result


def run_end_to_end(
    client: LLMClient,
    question: str,
    *,
    session: Any,
    k_out: int = 10,
    **bounds: int,
) -> dict[str, Any]:
    """question -> retrieve (live Phase 2 pipeline) -> extract -> detect -> confidence.

    Used when a loaded database is available. Reported qualitatively; the
    renewable-grid question shows the retrieval ceiling.
    """
    from ..retrieval.pipeline import dedup_source_ids, retrieve

    results = retrieve(question, k_out=k_out, session=session)
    ranked = dedup_source_ids(results)
    return _end_to_end_over_sources(client, question, ranked, "live retrieval", **bounds)


def load_retrieval_artifact_row(
    question: str, path: Path = RETRIEVAL_ARTIFACT_PATH
) -> Optional[dict[str, Any]]:
    """The Phase 2 retrieval-artifact row for a question, or None."""
    artifact = json.loads(path.read_text(encoding="utf-8"))
    for q in artifact["questions"]:
        if q["question"] == question:
            return q
    return None


def run_end_to_end_from_artifact(client: LLMClient, question: str, **bounds: int) -> dict[str, Any]:
    """End-to-end over the committed Phase 2 retrieval output (no live database).

    The ranked source ids come from data/retrieval_eval_results.json, which is
    the recorded output of the Phase 2 hybrid retriever, so this is faithfully
    'retrieve (Phase 2)' and reproduces without standing up pgvector.
    """
    row = load_retrieval_artifact_row(question)
    if row is None:
        raise KeyError(f"no Phase 2 retrieval row for question {question!r}")
    return _end_to_end_over_sources(
        client,
        question,
        row["ranked_source_ids"],
        "phase-2 retrieval artifact",
        gold_sources=row.get("gold_sources"),
        **bounds,
    )


# --- formatting -----------------------------------------------------------


def _fmt(value: Optional[float]) -> str:
    return (
        "  n/a"
        if value is None or (isinstance(value, float) and value != value)
        else f"{value:.3f}"
    )


def format_report(scored: dict[str, Any]) -> str:
    """Plain-text contradiction-recall and confidence-rank tables."""
    lines: list[str] = []
    lines.append(f"model: {scored['model']}  prompt: {scored['prompt_version']}")
    lines.append("")
    lines.append("contradiction-recall (gold contradicts pairs flagged by the detector)")
    lines.append(f"  {'question':<28}{'recall':>8}")
    lines.append(f"  {'-' * 28}{'-' * 8}")
    cr = scored["contradiction_recall"]
    for qk in sorted(cr["per_question"]):
        lines.append(f"  {qk:<28}{_fmt(cr['per_question'][qk]):>8}")
    lines.append(f"  {'mean':<28}{_fmt(cr['mean']):>8}")
    lines.append("")
    lines.append("confidence-rank agreement vs gold expert rank (abstention question excluded)")
    lines.append(f"  {'question':<28}{'spearman':>10}{'kendall':>10}")
    lines.append(f"  {'-' * 28}{'-' * 10}{'-' * 10}")
    conf = scored["confidence_rank"]
    for qk in sorted(conf["per_question"]):
        c = conf["per_question"][qk]
        lines.append(f"  {qk:<28}{_fmt(c['spearman']):>10}{_fmt(c['kendall']):>10}")
    lines.append(f"  {'mean':<28}{_fmt(conf['spearman_mean']):>10}{_fmt(conf['kendall_mean']):>10}")
    lines.append("  (small-n, directional; the confidence formula is not tuned to these numbers)")
    lines.append("")
    lines.append("extraction spot-check (gold vs extracted claim counts, qualitative)")
    lines.append(f"  {'question':<28}{'sources':>8}{'gold':>7}{'extracted':>11}")
    lines.append(f"  {'-' * 28}{'-' * 8}{'-' * 7}{'-' * 11}")
    for qk in sorted(scored["extraction_spot_check"]):
        s = scored["extraction_spot_check"][qk]
        lines.append(f"  {qk:<28}{s['sources']:>8}{s['gold_claims']:>7}{s['extracted_claims']:>11}")
    return "\n".join(lines)
