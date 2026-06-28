"""MMR lambda sweep over the context-recall eval.

Runs the eval for lambda in {0.0, 0.3, 0.5, 0.7, 1.0}, tabulates
context-recall@5/@10/@20 (mean over the gold questions) per lambda, and writes
data/mmr_sweep.json. The best lambda by mean recall@10 is reported as the
proposed default. This is a proposed default only; thresholds are locked at
Phase 4, not here.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from sqlalchemy.orm import Session

from .evaluate import RECALL_K, ROOT, run_eval, score_artifact

SWEEP_LAMBDAS = (0.0, 0.3, 0.5, 0.7, 1.0)
PRIMARY_K = 10
INCUMBENT_LAMBDA = 0.5
SWEEP_PATH = ROOT / "data" / "mmr_sweep.json"


def run_sweep(
    session: Session,
    *,
    lambdas: tuple[float, ...] = SWEEP_LAMBDAS,
    sweep_path: Path = SWEEP_PATH,
) -> dict:
    """Sweep lambda, record mean recall@k per lambda, return the summary."""
    rows = []
    # Re-run the eval per lambda into a throwaway artifact so the canonical
    # data/retrieval_eval_results.json (written by `make eval-retrieval` at the
    # default lambda) is not clobbered. The sweep summary is the durable record.
    with tempfile.TemporaryDirectory() as tmp:
        tmp_results = Path(tmp) / "sweep_eval.json"
        for lambda_ in lambdas:
            artifact = run_eval(session, lambda_=lambda_, results_path=tmp_results)
            scored = score_artifact(artifact)
            rows.append({"lambda": lambda_, "mean_recall": scored["mean"]})

    # Best by primary recall@10. When the thin 5-query set cannot separate
    # several lambdas on the primary metric (a tie), do not move off the
    # incumbent default on noise: break ties toward the lambda closest to the
    # incumbent, then toward the lower lambda.
    best = max(
        rows,
        key=lambda r: (
            r["mean_recall"][PRIMARY_K],
            -abs(r["lambda"] - INCUMBENT_LAMBDA),
            -r["lambda"],
        ),
    )
    top = max(r["mean_recall"][PRIMARY_K] for r in rows)
    tied = [r["lambda"] for r in rows if r["mean_recall"][PRIMARY_K] == top]
    summary = {
        "recall_k": list(RECALL_K),
        "primary_k": PRIMARY_K,
        "incumbent_lambda": INCUMBENT_LAMBDA,
        "rows": rows,
        "proposed_default_lambda": best["lambda"],
        "tied_on_primary": tied,
        "note": (
            "Proposed default by mean recall@10 over the 5 gold questions. "
            "When several lambdas tie on the primary metric, the tie breaks "
            "toward the incumbent default rather than moving on noise. "
            "Not a locked threshold; thresholds are locked at Phase 4."
        ),
    }
    sweep_path.parent.mkdir(parents=True, exist_ok=True)
    sweep_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def format_table(summary: dict, ks: tuple[int, ...] = RECALL_K) -> str:
    head = ["lambda".rjust(7)] + [f"r@{k}".rjust(7) for k in ks]
    lines = ["  ".join(head), "  ".join(["-" * 7 for _ in range(len(ks) + 1)])]
    for row in summary["rows"]:
        cells = [f"{row['lambda']:.1f}".rjust(7)] + [
            f"{row['mean_recall'][k]:.3f}".rjust(7) for k in ks
        ]
        lines.append("  ".join(cells))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="quorum-sweep-mmr", description="Sweep MMR lambda against context-recall"
    )
    parser.add_argument("--sweep", type=Path, default=SWEEP_PATH)
    args = parser.parse_args(argv)

    from ..db.session import make_sessionmaker

    with make_sessionmaker()() as session:
        summary = run_sweep(session, sweep_path=args.sweep)

    print("MMR lambda sweep (mean context-recall over the gold questions)")
    print(format_table(summary))
    tied = summary["tied_on_primary"]
    if len(tied) > 1:
        print(f"\nlambdas tied on recall@{PRIMARY_K}: {tied}")
    print(
        f"proposed default lambda: {summary['proposed_default_lambda']} (by mean recall@{PRIMARY_K})"
    )
    print(f"sweep: {args.sweep}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
