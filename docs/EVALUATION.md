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

## Fixture
Schema in examples/quorum_v1/models.py. Seed rows (illustrative, not data) in
examples/quorum_v1/fixtures/golden_seed.jsonl and adversarial_seed.jsonl, built
from real climate/energy documents in the ingested corpus. The worked example is a
contested climate/energy question: does a carbon tax measurably cut emissions.

The full set (about 50-100 question rows, about 50 adversarial pairs) is built at
Phase 1/3. Phase 1 emits ~50 contested-core candidates
(examples/quorum_v1/core_candidates.jsonl) grouped by question, plus empty
labeling templates (golden_core_template.jsonl, adversarial_core_template.jsonl).
Hand-labeling the core with Roy is the Phase 1 completion item before Phase 2.

KB basis: Minimal RAG Evaluation Pipeline: Dataset, Three Metrics, Tracked
Aggregates; RAG Evaluation Pipeline and Hallucination Guardrails; GenAI Evaluation
and Monitoring; Beyond-LLM Optimization Stack: Autonomy Levels, Fuzzy Engineering,
Evaluation Axes (Stanford CS230).
