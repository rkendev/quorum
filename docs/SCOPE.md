# Quorum v1 - Scope (locked)

## In v1 (all four sub-problems, minimum depth)
- Diverse retrieval: hybrid dense (pgvector) + sparse (Postgres full-text) via
  Reciprocal Rank Fusion, then Maximum Marginal Relevance.
- Claim extraction: atomic, source-attributed claims at temperature 0, fixed
  schema.
- Contradiction detection: pairwise entailment over claims, flags keep both
  source IDs, recall-only scoring.
- Confidence scoring: computed in code from agreement count minus a contradiction
  penalty; drives ranking and a low-confidence abstention path.

## Corpus (two-tier)
- Full retrieval corpus: about 1,000 documents (real distractors).
- Contested core: about 50 hand-labeled documents; the adversarial set (about 50
  pairs) and the expert confidence ranking are built over the core.

## Eval surface (deterministic, recomputed from stored outputs)
Context recall and citation-coverage over the full corpus; contradiction-recall
and confidence-rank agreement over the core. Confidence-rank agreement is the
primary gate. Abstention-correctness rides the confidence fixture.

## Deferred
Source-authority weighting; cross-encoder reranker; query expansion or HyDE;
continuous corpus refresh beyond the floor; subjective rubric-graded answer
quality; semantic or Redis caching; crawling and queue ingestion; reinforcement
feedback loop; graph or multi-hop retrieval; self-hosted GPU serving; multi-region
or CDN. Also deferred: neutralize AI-tool brand names in public-facing docs before
the repo goes public. Also deferred: license review before the repo goes public,
which now also covers data/corpus_snapshot.jsonl (committed abstracts: OpenAlex is
CC0, arXiv per-item terms vary).
