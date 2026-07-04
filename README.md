# Quorum

**Confidence, not popularity.** Quorum is a citation-grounded answer engine: it
answers a contested question by citing the sources behind each claim, flagging
where independent sources disagree, ranking answers by how strongly the evidence
corroborates them, and abstaining when the evidence is too thin to stand behind. A
single viral post does not outrank a claim corroborated by four independent
reviews.

## Try it

Live demo: https://quorum.85-215-55-99.sslip.io

A gold question is served from a committed answer (`source: replay`): free, no API
key, no spend.

```bash
curl -s -X POST https://quorum.85-215-55-99.sslip.io/answer \
  -H 'Content-Type: application/json' \
  -d '{"question":"Do electric vehicles cut lifecycle emissions versus combustion?"}'
```

A novel question runs the full pipeline live (`source: live`). It takes about 35
seconds because it fans out per-source claim extraction and pairwise contradiction
detection. The live path is capped by a durable demo budget; when the budget is
spent it degrades to a graceful unavailable response rather than failing, and gold
questions still replay for free.

```bash
curl -s -X POST https://quorum.85-215-55-99.sslip.io/answer \
  -H 'Content-Type: application/json' \
  -d '{"question":"Does reforestation remove carbon as durably as geological storage?"}'
```

## Scorecard

Recomputed from committed artifacts by `make eval`. Each number carries its caveat;
none is presented as more than it is.

Recomputed over the v1.1 gold set: 25 questions and 184 adversarial pairs, up from
5 and 49. The expansion turned three canary-thin numbers into real, and weaker,
measurements, and flipped them from report-only to gated. Where a number fell, that
is the metric starting to discriminate, not a regression.

| Metric | Value | What it means, and its caveat |
| --- | --- | --- |
| context-recall@10 | 0.5194 | Fraction of gold-relevant sources retrieved in the top 10, meaned over the 20 questions that have gold sources (the 5 structural-abstention questions have none and score NaN, not 0). Gated. |
| citation-coverage | 1.000 | Every assertion in a cited answer resolves to a real retrieved source id. This is source-resolution, not faithfulness: it checks that the citation points at a real source, not that the source supports the claim. Whether the source actually supports the claim is measured separately, report-only, by the judge-agreement row below. Gated. |
| confidence-rank | 0.1872 | Spearman correlation between the code-computed confidence and the gold ranking, over 18 rankable questions. The old 0.455 was a 4-question directional number; 0.1872 (bootstrap 90% CI [0.0699, 0.2991], excluding zero) is the honest weak-but-positive replacement. Tuning the confidence formula to lift it is named future work, not done here. Gated. |
| contradiction-recall | 0.4167 | Fraction of confident gold contradictions flagged with both source ids kept. The old 1.000 was 4 already-caught pairs; over 23 confident positives the metric discriminates again, and a value below 1.000 is the healthy outcome. Gated. |
| abstention-correctness | 0.92 | The system abstains where the gold says it should, 23 of 25. The 2 misses are documented false-abstentions (hydropower-reservoir-methane, offshore-wind-capacity-factor): the frozen confidence formula abstains where the blind labels carry a cross-source agreement, a real limitation held honestly in the baseline. Gated. |
| judge-agreement (v1.2) | 0.876, report-only | An independent judge (claude-haiku-4-5, judge-v1) marked 92 of 105 holdout answer assertions as supported against their cited source text; 0.876 is that unvalidated judge score, not a faithfulness measurement. Blind human validation agreed on 92.4% of rows, but Cohen's kappa was 0.562, below the pre-registered 0.7 naming gate, so this ships as judge-agreement, not faithfulness. Report-only, never gated. See docs/EVALUATION.md (v1.2) and docs/adr/ADR-0011. |

Two honesty notes. The eval-gate (`make eval-gate`) is forward-looking regression
protection: it is green-by-construction on the frozen artifacts and bites when the
scorer code, the confidence formula, the gold, or the artifacts change. It is not a
current-quality score. And the confidence-rank and contradiction-recall numbers,
though now measured on real gold rather than a canary, are weak-but-honest signals,
not strong ones; lifting them is future work. See docs/EVALUATION.md (v1.1) and
docs/adr/ADR-0010 for the expansion protocol and the gate flips.

## Architecture

```mermaid
flowchart TD
    Q[Question] --> R[Hybrid retrieval: dense + sparse, RRF, MMR]
    R --> C[Claim extraction: atomic, source-attributed]
    C --> X[Contradiction detection: pairwise entailment, source IDs kept]
    X --> S[Confidence scoring: code, agreement minus contradiction penalty]
    S --> G[Generation: cite inline, surface disagreement, abstain if low]
    G --> E[Eval harness: metrics recomputed from stored outputs]
```

A question runs through hybrid retrieval (dense plus sparse, fused with RRF and
diversified with MMR), per-source atomic claim extraction, pairwise contradiction
detection that keeps both source ids, code-computed confidence (agreement minus a
contradiction penalty), and a generation step that cites inline, surfaces
disagreement, and abstains when confidence is low. The stack is FastAPI, Postgres
with pgvector, and the Claude API direct, with a single-agent deterministic
pipeline and no orchestration framework. It is self-hosted on a single VPS; the
Fly.io deploy assets are retained as the cloud-later path.

## Scope

Quorum v1 is the reasoning core, built and gated. The production-scale shell drawn
in the design diagram is deferred by design and not claimed as built: a global load
balancer and CDN, a response cache, streaming ingestion, a reinforcement-learning
feedback loop, and full observability. v1 is a thin vertical slice over a two-tier
corpus, deterministic and eval-gated, rather than a scaled service.

Authoritative scope: `docs/SCOPE.md`. Architecture detail: `docs/ARCHITECTURE.md`.
Evaluation method and caveats: `docs/EVALUATION.md`. Corpus license:
`docs/DATA_LICENSE.md`. Decisions: `docs/adr/`.

## Run it locally

```bash
uv sync --extra dev
make check      # ruff + package tests
make lattice    # convention and house-style guard tests

docker compose up -d db
make migrate
make load        # rebuild the corpus from the frozen snapshot, no network call
```

## Corpus

The retrieval corpus is a committed frozen snapshot at
`data/corpus_snapshot.jsonl`: 1000 documents (549 from OpenAlex, 451 from arXiv),
stored as descriptive metadata only and rebuilt into the database with no network
call. Both sources dedicate this metadata to the public domain under CC0 1.0; the
provenance and license review is in `docs/DATA_LICENSE.md`. `make ingest` is the
refresh path that re-fetches the sources and would produce a new snapshot.
