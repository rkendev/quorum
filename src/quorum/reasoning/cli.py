"""`quorum-reason` CLI: probe, eval, score-only, plus extract/detect debug.

- ``probe``: measured per-call cost + projected full-eval spend, then stops.
- ``eval``: full component eval (live, capped), writes the artifact, prints the
  metric tables and the actual spend. ``--end-to-end "<question>"`` additionally
  runs the qualitative end-to-end path (needs DATABASE_URL + a loaded corpus).
- ``score-only``: recompute the metrics from the committed artifact, no API.
- ``extract`` / ``detect``: single-call debug helpers.

The full run honors QUORUM_SPEND_CAP_USD and aborts on breach; the actual spend
is printed at the end.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..llm.client import DEFAULT_MODEL, LLMClient, SpendCapExceeded
from . import evaluate
from .corpus import load_doc_texts

DEFAULT_MAX_TOKENS = 2048


def _live_client(args: argparse.Namespace) -> LLMClient:
    cap = args.cap if args.cap is not None else None
    return LLMClient(model=args.model, max_tokens=args.max_tokens, spend_cap_usd=cap)


def _print_probe(report: dict) -> None:
    print("=" * 64)
    print("PROBE (dry run): does not run the full eval")
    print("=" * 64)
    print(f"probe question:        {report['probe_question']}")
    print(
        f"probe calls:           {report['probe_extractions']} extract + "
        f"{report['probe_detections']} detect"
    )
    print(f"mean extract cost:     ${report['mean_extract_cost_usd']:.5f} / call")
    print(f"mean detect cost:      ${report['mean_detect_cost_usd']:.5f} / call")
    print(f"measured probe spend:  ${report['measured_cost_usd']:.5f}")
    print("-" * 64)
    print(
        f"full plan:             {report['full_extractions']} extractions + "
        f"{report['full_detections']} detections = {report['full_calls']} calls"
    )
    print(f"PROJECTED full spend:  ${report['projected_full_cost_usd']:.4f}")
    cap = report["spend_cap_usd"]
    print(f"spend cap:             {'unset' if cap is None else f'${cap:.2f}'}")
    if cap is not None:
        head = cap - report["projected_full_cost_usd"]
        verdict = "COMFORTABLE under cap" if head > 0 else "OVER cap, do not run"
        print(f"headroom:              ${head:.4f}  ({verdict})")
    print("=" * 64)


def cmd_probe(args: argparse.Namespace) -> int:
    client = _live_client(args)
    try:
        report = evaluate.run_probe(client, probe_question=args.question)
    except SpendCapExceeded as exc:
        print(f"spend cap hit during probe: {exc}", file=sys.stderr)
        return 2
    _print_probe(report)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    client = _live_client(args)
    try:
        artifact = evaluate.run_component_eval(client, outputs_path=args.outputs)
    except SpendCapExceeded as exc:
        print(f"ABORTED: {exc}", file=sys.stderr)
        return 2
    scored = evaluate.score_outputs(artifact)
    print(evaluate.format_report(scored))
    print()
    summary = client.cost_summary()
    cap = summary["spend_cap_usd"]
    cap_str = "unset" if cap is None else f"${cap:.2f}"
    print(
        f"actual spend: ${summary['total_cost_usd']:.4f} over "
        f"{summary['live_calls']} live calls (cap {cap_str})"
    )
    print(f"artifact: {args.outputs}")

    if args.end_to_end:
        _run_end_to_end(client, args.end_to_end, from_db=args.from_db)
    return 0


def _run_end_to_end(client: LLMClient, question: str, *, from_db: bool) -> None:
    print()
    print("end-to-end (qualitative, reported separately):")
    try:
        if from_db:
            from ..db.session import make_sessionmaker

            with make_sessionmaker()() as session:
                result = evaluate.run_end_to_end(client, question, session=session)
        else:
            result = evaluate.run_end_to_end_from_artifact(client, question)
    except SpendCapExceeded as exc:
        print(f"  spend cap hit during end-to-end: {exc}")
        return
    print(f"  question:             {result['question']}")
    print(f"  retrieval source:     {result['retrieval_source']}")
    print(
        f"  retrieved sources:    {len(result['retrieved_sources'])} (used {len(result['used_sources'])})"
    )
    if "retrieval_ceiling" in result:
        print(f"  retrieval ceiling:    {result['retrieval_ceiling']}")
    print(f"  extracted claims:     {result['extracted_claims']}")
    print(
        f"  detected pairs:       {result['detected_pairs']} "
        f"(of {result['candidate_cross_source_pairs']} candidate; "
        f"{result['pairs_dropped_by_cap']} dropped by cap)"
    )
    print(f"  top claim:            {result['top_claim_id']}  (conf {result['top_confidence']})")
    print("  the claims trace only the retrieved sources, not the gold set.")


def cmd_end_to_end(args: argparse.Namespace) -> int:
    client = _live_client(args)
    _run_end_to_end(client, args.question, from_db=args.from_db)
    print()
    print(f"end-to-end spend: ${client.cumulative_cost_usd:.4f}")
    return 0


def cmd_score_only(args: argparse.Namespace) -> int:
    artifact = json.loads(Path(args.outputs).read_text(encoding="utf-8"))
    scored = evaluate.score_outputs(artifact)
    print(evaluate.format_report(scored))
    print(f"\n(recomputed from {args.outputs} with no API call)")
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    client = _live_client(args)
    text = load_doc_texts().get(args.source_id, "")
    if not text:
        print(f"no snapshot text for {args.source_id}", file=sys.stderr)
        return 1
    claims = evaluate.extract_claims(text, args.source_id, client=client)
    for c in claims:
        print(f"[{c.polarity}] {c.claim_text}")
    print(f"\n{len(claims)} claims; spend ${client.cumulative_cost_usd:.5f}")
    return 0


def cmd_detect(args: argparse.Namespace) -> int:
    client = _live_client(args)
    claim_by_id = {c.claim_id: c for row in evaluate.load_gold_rows() for c in row.gold_claims}
    if args.a not in claim_by_id or args.b not in claim_by_id:
        print("unknown claim id(s); use gold claim ids", file=sys.stderr)
        return 1
    verdict = evaluate.detect_pair(claim_by_id[args.a], claim_by_id[args.b], client=client)
    print(f"{verdict.claim_a_id} vs {verdict.claim_b_id}: {verdict.verdict}")
    print(f"sources: {verdict.source_a_id} | {verdict.source_b_id}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="quorum-reason", description="Phase 3 reasoning eval")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="pinned model (default sonnet 4.6)")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument(
        "--cap",
        type=float,
        default=None,
        help="USD spend cap (default: QUORUM_SPEND_CAP_USD env)",
    )
    parser.add_argument("--outputs", type=Path, default=evaluate.OUTPUTS_PATH)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe", help="measure per-call cost, project full spend, stop")
    p_probe.add_argument("--question", default=None, help="probe question key (default: cheapest)")
    p_probe.set_defaults(func=cmd_probe)

    p_eval = sub.add_parser("eval", help="run full component eval (live, capped)")
    p_eval.add_argument("--end-to-end", default=None, help="also run end-to-end for this question")
    p_eval.add_argument(
        "--from-db",
        action="store_true",
        help="end-to-end retrieves live from the database (default: Phase 2 artifact)",
    )
    p_eval.set_defaults(func=cmd_eval)

    p_e2e = sub.add_parser("end-to-end", help="run only the qualitative end-to-end path")
    p_e2e.add_argument("--question", required=True, help="question text to run end-to-end")
    p_e2e.add_argument(
        "--from-db",
        action="store_true",
        help="retrieve live from the database (default: Phase 2 retrieval artifact)",
    )
    p_e2e.set_defaults(func=cmd_end_to_end)

    p_score = sub.add_parser("score-only", help="recompute metrics from the artifact, no API")
    p_score.set_defaults(func=cmd_score_only)

    p_ext = sub.add_parser("extract", help="debug: extract claims from one snapshot source")
    p_ext.add_argument("--source-id", required=True)
    p_ext.set_defaults(func=cmd_extract)

    p_det = sub.add_parser("detect", help="debug: detect a gold claim pair")
    p_det.add_argument("--a", required=True, help="gold claim id A")
    p_det.add_argument("--b", required=True, help="gold claim id B")
    p_det.set_defaults(func=cmd_detect)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
