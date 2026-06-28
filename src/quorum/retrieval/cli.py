"""Debug CLI: `quorum-retrieve "<query>" [--k 10] [--lambda 0.5]`.

Prints the ranked diversified results (source_id, title, RRF and MMR position)
for a query against the loaded corpus. A thin wrapper over the retrieval
pipeline for eyeballing retrieval quality.
"""

from __future__ import annotations

import argparse

from .pipeline import retrieve


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="quorum-retrieve", description="Hybrid + RRF + MMR retrieval over the corpus"
    )
    parser.add_argument("query", help="the query string")
    parser.add_argument("--k", type=int, default=10, help="number of results (default 10)")
    parser.add_argument(
        "--lambda", dest="lambda_", type=float, default=0.5, help="MMR lambda (default 0.5)"
    )
    args = parser.parse_args(argv)

    results = retrieve(args.query, k_out=args.k, lambda_=args.lambda_)
    if not results:
        print("no results (is the corpus loaded?)")
        return 0

    print(f"query: {args.query!r}  (k={args.k}, lambda={args.lambda_})")
    print(f"{'#':>2}  {'source_id':<24}  {'rrf':>7}  title")
    print(f"{'-' * 2}  {'-' * 24}  {'-' * 7}  {'-' * 40}")
    for r in results:
        title = r.title if len(r.title) <= 60 else r.title[:57] + "..."
        print(f"{r.mmr_rank:>2}  {r.source_id:<24}  {r.rrf_score:>7.4f}  {title}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
