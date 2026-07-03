"""Context-recall evaluation over the 5 gold contested questions.

Runs the hybrid retriever to top-20 for each gold question, dedups results to
source_id, and stores the ranked source_ids plus the run config to
data/retrieval_eval_results.json. Recall is recomputed from that stored
artifact by a separate scorer, so the metric reproduces without re-running
retrieval (no model call in the scoring path).

Context-recall@k: per question, the fraction of gold sources whose chunk
appears among the first k deduped result source_ids. recall@10 is primary;
@5 and @20 are logged. The 5-question set is thin by design; expansion is a
v1.1 deferral (see docs/EVALUATION.md).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from sqlalchemy.orm import Session

from ..ingest.embeddings import MODEL_NAME, MODEL_REVISION
from .dense import N_DENSE
from .fusion import RRF_K
from .pipeline import dedup_source_ids, retrieve
from .sparse import N_SPARSE

ROOT = Path(__file__).resolve().parents[3]
GOLD_PATH = ROOT / "examples" / "quorum_v1" / "fixtures" / "golden_core_template.jsonl"
RESULTS_PATH = ROOT / "data" / "retrieval_eval_results.json"
SNAPSHOT_MANIFEST_PATH = ROOT / "data" / "snapshot_manifest.json"

RECALL_K = (5, 10, 20)
EVAL_TOP_K = 20
DEFAULT_LAMBDA = 0.5


def load_gold(path: Path = GOLD_PATH) -> list[dict]:
    """Load the gold questions as {question, gold_sources} dicts."""
    rows: list[dict] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows.append({"question": row["question"], "gold_sources": list(row["gold_sources"])})
    return rows


def recall_at_k(ranked_source_ids: list[str], gold_sources: list[str], k: int) -> float:
    """Fraction of gold sources present in the first k ranked source_ids.

    Returns NaN when there are no gold sources: an expected-abstention question
    carries no gold sources, so retrieval recall is undefined for it rather than a
    zero. The mean ignores these NaNs (the same convention as the Spearman mean),
    so abstention rows do not drag context-recall down as if retrieval had failed.
    """
    if not gold_sources:
        return math.nan
    top = set(ranked_source_ids[:k])
    hit = sum(1 for g in gold_sources if g in top)
    return hit / len(gold_sources)


def corpus_snapshot_id(path: Path = SNAPSHOT_MANIFEST_PATH) -> str | None:
    """The frozen corpus snapshot id from the manifest, or None if absent."""
    if not path.exists():
        return None
    return json.loads(path.read_text()).get("snapshot_id")


def run_eval(
    session: Session,
    *,
    lambda_: float = DEFAULT_LAMBDA,
    gold_path: Path = GOLD_PATH,
    results_path: Path = RESULTS_PATH,
) -> dict:
    """Retrieve top-20 per gold question, write the results artifact, return it."""
    gold = load_gold(gold_path)
    questions = []
    for item in gold:
        results = retrieve(item["question"], k_out=EVAL_TOP_K, lambda_=lambda_, session=session)
        ranked = dedup_source_ids(results)
        questions.append(
            {
                "question": item["question"],
                "gold_sources": item["gold_sources"],
                "ranked_source_ids": ranked,
            }
        )

    artifact = {
        "config": {
            "lambda": lambda_,
            "k_out": EVAL_TOP_K,
            "n_dense": N_DENSE,
            "n_sparse": N_SPARSE,
            "rrf_k": RRF_K,
            "recall_k": list(RECALL_K),
            "embedding_model": MODEL_NAME,
            "embedding_model_revision": MODEL_REVISION,
            "corpus_snapshot_id": corpus_snapshot_id(),
        },
        "questions": questions,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(artifact, indent=2) + "\n")
    return artifact


def score_artifact(artifact: dict, ks: tuple[int, ...] = RECALL_K) -> dict:
    """Recompute per-question and mean recall@k from a stored results artifact."""
    per_question = []
    for q in artifact["questions"]:
        recalls = {k: recall_at_k(q["ranked_source_ids"], q["gold_sources"], k) for k in ks}
        per_question.append({"question": q["question"], "recall": recalls})
    mean = {k: _nanmean([pq["recall"][k] for pq in per_question]) for k in ks}
    return {"per_question": per_question, "mean": mean}


def _nanmean(values: list[float]) -> float:
    """Mean of the non-NaN values (NaN if there are none)."""
    real = [v for v in values if not math.isnan(v)]
    return sum(real) / len(real) if real else math.nan


def format_table(scored: dict, ks: tuple[int, ...] = RECALL_K) -> str:
    """Render the per-question + mean recall table as plain text."""
    head = ["question".ljust(52)] + [f"r@{k}".rjust(7) for k in ks]
    lines = ["  ".join(head), "  ".join(["-" * 52] + ["-" * 7 for _ in ks])]
    for pq in scored["per_question"]:
        q = pq["question"]
        q = q if len(q) <= 52 else q[:49] + "..."
        cells = [q.ljust(52)] + [f"{pq['recall'][k]:.3f}".rjust(7) for k in ks]
        lines.append("  ".join(cells))
    mean_cells = ["mean".ljust(52)] + [f"{scored['mean'][k]:.3f}".rjust(7) for k in ks]
    lines.append("  ".join(["-" * 52] + ["-" * 7 for _ in ks]))
    lines.append("  ".join(mean_cells))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="quorum-eval-retrieval", description="Context-recall over the gold questions"
    )
    parser.add_argument("--lambda", dest="lambda_", type=float, default=DEFAULT_LAMBDA)
    parser.add_argument("--results", type=Path, default=RESULTS_PATH)
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="recompute recall from the existing artifact without re-running retrieval",
    )
    args = parser.parse_args(argv)

    if args.score_only:
        artifact = json.loads(args.results.read_text())
    else:
        from ..db.session import make_sessionmaker

        with make_sessionmaker()() as session:
            artifact = run_eval(session, lambda_=args.lambda_, results_path=args.results)

    scored = score_artifact(artifact)
    print(
        f"context-recall (lambda={artifact['config']['lambda']}, top-{EVAL_TOP_K}, deduped to source_id)"
    )
    print(format_table(scored))
    print(f"\nartifact: {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
