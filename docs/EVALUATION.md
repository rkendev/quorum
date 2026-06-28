# Quorum v1 - Evaluation

Four deterministic metrics over one fixture, all recomputed from stored model
outputs. The model is never re-called during scoring, so a run is reproducible.
Axes are the Stanford CS230 triage (objective vs subjective, component vs
end-to-end, quantitative vs qualitative).

| Metric | What | Axes | Scope |
|---|---|---|---|
| Context recall | gold source_ids returned by the retriever | objective / component / quantitative | full corpus |
| Citation-coverage | emitted claims carrying a valid source_id | objective / component / quantitative | full corpus |
| Contradiction-recall | known conflicting pairs flagged | objective / component / quantitative | contested core |
| Confidence-rank agreement | rank correlation vs expert ranking (primary gate) | objective / end-to-end / quantitative | contested core |

Abstention-correctness rides the confidence fixture. A subjective rubric-graded
answer-quality channel is deferred to v1.1.

## Corpus (frozen snapshot)
The retrieval corpus is a committed frozen snapshot, data/corpus_snapshot.jsonl: one
DocumentSnapshot per line (the fetched documents, the only non-deterministic step).
Load it into a database with `make load`, which rebuilds chunks, embeddings, and
indexes from the pinned embedding revision with no network call and is idempotent.
`make ingest` is the refresh path: it re-fetches OpenAlex and arXiv and would
produce a new snapshot, so it is run only to deliberately roll the corpus forward.
data/snapshot_manifest.json records frozen=true, the snapshot path, its sha256, and
the document_count; a no-DB integrity test (src/quorum/tests/test_snapshot.py) holds
the snapshot, manifest, candidates, and seed fixtures in lockstep. The hand-labeled
contested core references source_ids in this frozen snapshot, so the labels stay
valid as long as the snapshot is unchanged.

## Fixture
Schema in examples/quorum_v1/models.py. Seed rows (illustrative, not data) in
examples/quorum_v1/fixtures/golden_seed.jsonl and adversarial_seed.jsonl, built
from real climate/energy documents in the frozen corpus snapshot. The worked example
is a contested climate/energy question: does a carbon tax measurably cut emissions.

The full set (about 50-100 question rows, about 50 adversarial pairs) is built at
Phase 1/3. Phase 1 emits ~50 contested-core candidates
(examples/quorum_v1/core_candidates.jsonl) grouped by question, plus empty
labeling templates (golden_core_template.jsonl, adversarial_core_template.jsonl).
Hand-labeling the core with Roy is the Phase 1 completion item before Phase 2.

## Context recall (Phase 2)
The retriever is hybrid: dense (pgvector cosine, top 50) and sparse (Postgres
full-text, top 50) merged by Reciprocal Rank Fusion (k = 60, equal weight), then
diversified with MMR over the fused pool (chunk-embedding cosine for the
diversity term). The query is embedded with the pinned BAAI/bge-base-en-v1.5
revision used at ingest, so retrieval shares the corpus vector space.

Context-recall@k is defined over source-set coverage, not chunk identity. For
each gold question the top-20 results are deduped to source_id in result order; a
gold source is recalled at k if it appears among the first k deduped source_ids.
Per question, recall@k = (gold sources in the first k) / (total gold sources).
recall@10 is the primary number; @5 and @20 are logged. The run stores the ranked
source_ids and the run config to data/retrieval_eval_results.json, and a separate
scorer recomputes recall from that artifact with no model call, so the metric
reproduces. `make eval-retrieval` runs it; `make sweep-mmr` sweeps lambda in
{0.0, 0.3, 0.5, 0.7, 1.0} and writes data/mmr_sweep.json.

The 5-question gold set is thin by design; expanding the eval query set is a v1.1
deferral. Report the actual numbers, including an honestly low one, rather than
tuning to inflate a thin set.

MMR lambda: the sweep records a proposed default, not a locked threshold
(thresholds are locked at Phase 4). On the current corpus recall@10 is flat for
lambda >= 0.3 and only collapses at lambda = 0.0 (pure diversity), so the proposed
default stays at the incumbent 0.5 rather than moving on noise within a 5-query
set.

KB basis: Minimal RAG Evaluation Pipeline: Dataset, Three Metrics, Tracked
Aggregates; RAG Evaluation Pipeline and Hallucination Guardrails; GenAI Evaluation
and Monitoring; Beyond-LLM Optimization Stack: Autonomy Levels, Fuzzy Engineering,
Evaluation Axes (Stanford CS230).
