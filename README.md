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

| Metric | Value | What it means, and its caveat |
| --- | --- | --- |
| context-recall@10 | 0.509 | Fraction of gold-relevant sources retrieved in the top 10. The gold is thin at 5 questions, so this is directional. |
| citation-coverage | 1.000 | Every assertion in a cited answer resolves to a real retrieved source id. This is source-resolution, not faithfulness: it checks that the citation points at a real source, not that the source supports the claim. The faithfulness judge is v1.1 and is not the scored metric here. |
| confidence-rank | 0.455 | Spearman correlation between the code-computed confidence and the gold ranking. Small-n and directional, not a strong signal. |
| contradiction-recall | 1.000 | The confident gold contradictions are all flagged, with both source ids kept. Measured on 4 confident pairs, so it is a canary, not a broad score. |
| abstention-correctness | 1.000 | The system abstains exactly when it should over the gold set (the carbon-tax question abstains). 5 questions, directional. |

Two honesty notes. The eval-gate (`make eval-gate`) is forward-looking regression
protection: it is green-by-construction on the frozen artifacts and bites when the
scorer code, the confidence formula, the gold, or the artifacts change. It is not a
current-quality score. And the gold set is small (5 questions, 4 confident
contradiction pairs), so several metrics above are directional rather than
conclusive.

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
