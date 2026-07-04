"""quorum-judge: probe, run (train/holdout), labelsheet, agreement, score.

Live subcommands (probe, run) construct a Haiku-pinned client and make judge
calls; they are the gated VPS step and need ANTHROPIC_API_KEY. Offline
subcommands (labelsheet, score, agreement) touch no network and run in CI.
"""

from __future__ import annotations

import argparse
import json
from typing import Optional

from ..llm.client import LLMClient
from .agreement import load_human_labels, score_agreement
from .faithfulness import JUDGE_MODEL, JUDGE_PROMPT_VERSION
from .run import emit_labelsheet, run_probe, run_scope
from .score import load_faithfulness_artifact, score_faithfulness

# Judge output is a short verdict plus a minimal quote, so a small ceiling bounds
# each call's worst-case output cost tightly.
JUDGE_MAX_TOKENS = 512


def _judge_client() -> LLMClient:
    return LLMClient(
        model=JUDGE_MODEL,
        prompt_version=JUDGE_PROMPT_VERSION,
        max_tokens=JUDGE_MAX_TOKENS,
        temperature=0.0,
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="quorum-judge", description="Faithfulness judge (v1.2), report-only"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe", help="judge one question, project the scope cost, stop")
    p_probe.add_argument("--scope", default="holdout", choices=["train", "holdout"])

    p_run = sub.add_parser("run", help="judge a scope and write its artifact (live)")
    p_run.add_argument("--scope", required=True, choices=["train", "holdout"])
    p_run.add_argument(
        "--iteration", type=int, default=None, help="train artifact iteration number"
    )

    p_sheet = sub.add_parser("labelsheet", help="emit the blind hand-label sheet (offline)")
    p_sheet.add_argument("--scope", default="holdout", choices=["train", "holdout"])

    sub.add_parser("score", help="recompute faithfulness from the committed artifact (offline)")

    p_agree = sub.add_parser("agreement", help="judge vs human labels + naming gate (offline)")
    p_agree.add_argument("--labels", required=True, help="path to the filled label sheet (JSONL)")

    args = parser.parse_args(argv)

    if args.cmd == "probe":
        result = run_probe(_judge_client(), scope=args.scope)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.cmd == "run":
        result = run_scope(_judge_client(), scope=args.scope, iteration=args.iteration)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.cmd == "labelsheet":
        path = emit_labelsheet(args.scope)
        print(f"wrote blind label sheet: {path}")
        return 0

    if args.cmd == "score":
        artifact = load_faithfulness_artifact()
        if artifact is None:
            print("no data/faithfulness_outputs.json committed yet")
            return 1
        print(json.dumps(score_faithfulness(artifact), indent=2, sort_keys=True))
        return 0

    if args.cmd == "agreement":
        from pathlib import Path

        artifact = load_faithfulness_artifact()
        if artifact is None:
            print("no data/faithfulness_outputs.json committed yet")
            return 1
        human = load_human_labels(Path(args.labels))
        print(json.dumps(score_agreement(artifact, human), indent=2, sort_keys=True))
        return 0

    parser.error(f"unknown command {args.cmd!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
