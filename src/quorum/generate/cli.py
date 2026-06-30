"""`quorum-answer` CLI: probe, full run, single answer, and zero-API score.

- ``probe``: generate one answerable question, measure its cost, project the full
  run, then stop. No full run, no artifact write.
- ``run``: full generation (all component questions plus the end-to-end demo),
  honoring QUORUM_SPEND_CAP_USD and the per-call max_tokens ceiling, then write
  data/generation_outputs.json (the no-API recompute source).
- ``ask``: generate (or abstain on) one question and print it. ``--replay`` reads
  the committed artifact instead of calling the model.
- ``score``: recompute citation-coverage and abstention-correctness from the
  committed artifact, no API.

The full run and probe are the only paid paths; ``score`` and ``ask --replay``
make no network call.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..llm.client import LLMClient, SpendCapExceeded
from .answer import Answer, Assertion, GENERATE_PROMPT_VERSION
from . import run as run_mod
from . import score as score_mod

# 2048 matches the reasoning step's ceiling. The ccs answer (9 claims, several
# cross-source contradictions to flag) overran a 1024 budget mid-tool-call, so the
# ceiling is set above the longest observed answer with headroom.
DEFAULT_MAX_TOKENS = 2048
DEFAULT_ANSWER_QUESTION = "nuclear_decarbonization"


def _live_client(args: argparse.Namespace) -> LLMClient:
    return LLMClient(
        model=args.model,
        max_tokens=args.max_tokens,
        spend_cap_usd=args.cap,
        prompt_version=GENERATE_PROMPT_VERSION,
    )


def _print_answer(ans: Answer) -> None:
    print(f"question:    {ans.question_key}  ({ans.mode})")
    print(f"             {ans.question}")
    conf = "n/a" if ans.confidence is None else f"{ans.confidence:.3f}"
    print(f"confidence:  {conf}  (abstain threshold {run_mod.ABSTENTION_CONFIDENCE_THRESHOLD})")
    if ans.abstained:
        print(f"ABSTAINED:   {ans.abstain_reason}")
        if ans.ceiling:
            print(f"             {ans.ceiling['summary']}")
        return
    print(
        f"answer ({len(ans.assertions)} assertions"
        + (f", {ans.dropped_assertions} dropped" if ans.dropped_assertions else "")
        + "):"
    )
    for a in ans.assertions:
        cites = ", ".join(a.source_ids)
        print(f"  - {a.text}")
        print(f"    [{cites}]")


def cmd_probe(args: argparse.Namespace) -> int:
    client = _live_client(args)
    try:
        report = run_mod.run_probe(client, probe_question=args.question)
    except SpendCapExceeded as exc:
        print(f"spend cap hit during probe: {exc}", file=sys.stderr)
        return 2
    print("=" * 64)
    print("PROBE (dry run): does not run the full set or write the artifact")
    print("=" * 64)
    print(
        f"probe question:        {report['probe_question']}  (conf {report['probe_confidence']:.3f})"
    )
    print(
        f"assertions emitted:    {report['probe_assertions']}  (dropped {report['probe_dropped']})"
    )
    u = report["token_usage"]
    if u:
        print(f"probe tokens:          {u.get('input_tokens')} in / {u.get('output_tokens')} out")
    print(f"measured probe spend:  ${report['measured_cost_usd']:.5f}")
    print("-" * 64)
    print(
        f"full plan:             {report['answerable_questions']} answerable + "
        f"{report['abstaining_questions']} abstaining = {report['full_calls']} calls"
    )
    print(f"PROJECTED full spend:  ${report['projected_full_cost_usd']:.4f}")
    cap = report["spend_cap_usd"]
    print(f"spend cap:             {'unset' if cap is None else f'${cap:.2f}'}")
    if cap is not None:
        head = cap - report["projected_full_cost_usd"]
        verdict = "COMFORTABLE under cap" if head > 0 else "OVER cap, do not run"
        print(f"headroom:              ${head:.4f}  ({verdict})")
    print("=" * 64)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    client = _live_client(args)
    try:
        artifact = run_mod.run_full(client, outputs_path=args.outputs)
    except SpendCapExceeded as exc:
        print(f"ABORTED: {exc}", file=sys.stderr)
        return 2
    scored = score_mod.score_generation(artifact)
    cc = scored["citation_coverage"]
    ab = scored["abstention_correctness"]
    print(
        f"component answers: {len(artifact['component'])}, end-to-end: {len(artifact['end_to_end'])}"
    )
    print(
        f"citation-coverage: {cc['coverage']:.3f} ({cc['covered']}/{cc['assertions']} assertions)"
    )
    print(f"abstention-correctness: {ab['accuracy']:.3f} ({ab['correct']}/{ab['total']})")
    summary = client.cost_summary()
    cap = summary["spend_cap_usd"]
    cap_str = "unset" if cap is None else f"${cap:.2f}"
    print(
        f"actual spend: ${summary['total_cost_usd']:.4f} over "
        f"{summary['live_calls']} live calls (cap {cap_str})"
    )
    print(f"artifact: {args.outputs}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    if args.replay:
        artifact = score_mod.load_generation_artifact(args.outputs)
        if artifact is None:
            print(f"no committed artifact at {args.outputs}", file=sys.stderr)
            return 1
        stored = artifact.get("component", {}).get(args.question)
        if stored is None:
            print(f"no committed answer for {args.question!r}", file=sys.stderr)
            return 1
        ans = Answer(
            question_key=stored["question_key"],
            question=stored["question"],
            mode=stored["mode"],
            abstained=stored["abstained"],
            confidence=stored.get("confidence"),
            assertions=[Assertion(**a) for a in stored.get("assertions", [])],
            abstain_reason=stored.get("abstain_reason"),
            dropped_assertions=stored.get("dropped_assertions", 0),
            ceiling=stored.get("ceiling"),
        )
        _print_answer(ans)
        print("\n(replayed from the committed artifact, no API call)")
        return 0

    client = _live_client(args)
    try:
        ans = run_mod.single_answer(client, args.question)
    except SpendCapExceeded as exc:
        print(f"spend cap hit: {exc}", file=sys.stderr)
        return 2
    _print_answer(ans)
    print(f"\nspend: ${client.cumulative_cost_usd:.5f}")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    artifact = json.loads(Path(args.outputs).read_text(encoding="utf-8"))
    scored = score_mod.score_generation(artifact)
    cc = scored["citation_coverage"]
    ab = scored["abstention_correctness"]
    print(f"model: {scored['model']}  prompt: {scored['prompt_version']}")
    print(f"abstention threshold: {scored['abstention_confidence_threshold']}")
    print()
    print(f"citation-coverage: {cc['coverage']:.3f} ({cc['covered']}/{cc['assertions']})")
    for qk, d in cc["per_question"].items():
        print(f"  {qk:<28}{d['covered']:>4}/{d['assertions']}")
    print()
    print(f"abstention-correctness: {ab['accuracy']:.3f} ({ab['correct']}/{ab['total']})")
    for qk, d in ab["per_question"].items():
        mark = "ok" if d["correct"] else "MISS"
        print(f"  {qk:<28} expected={d['expected']!s:<6} actual={d['actual']!s:<6} {mark}")
    print(f"\n(recomputed from {args.outputs} with no API call)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="quorum-answer", description="Phase 5a generation")
    parser.add_argument("--model", default=run_mod.GENERATION_MODEL, help="pinned model")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument(
        "--cap", type=float, default=None, help="USD spend cap (default: QUORUM_SPEND_CAP_USD env)"
    )
    parser.add_argument("--outputs", type=Path, default=run_mod.GENERATION_ARTIFACT)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe", help="generate one question, project full spend, stop")
    p_probe.add_argument(
        "--question", default=None, help="question key (default: cheapest answerable)"
    )
    p_probe.set_defaults(func=cmd_probe)

    p_run = sub.add_parser("run", help="full generation run, write the artifact (capped)")
    p_run.set_defaults(func=cmd_run)

    p_ask = sub.add_parser("ask", help="generate (or abstain on) one question and print it")
    p_ask.add_argument("--question", default=DEFAULT_ANSWER_QUESTION, help="question key")
    p_ask.add_argument("--replay", action="store_true", help="read the committed artifact, no API")
    p_ask.set_defaults(func=cmd_ask)

    p_score = sub.add_parser("score", help="recompute the generation metrics from the artifact")
    p_score.set_defaults(func=cmd_score)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
