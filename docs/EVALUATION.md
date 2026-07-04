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

## Reasoning (Phase 3)
Phase 3 adds the three reasoning components (claim extraction, pairwise
contradiction detection, code-only confidence scoring) and a component-level
reasoning eval. This is the first phase that calls the Claude API, so cost
discipline (probe, hard cap, committed replay fixtures, zero-API scoring) is part
of the design, not an afterthought.

Model pin: `claude-sonnet-4-6` at temperature 0 with forced tool-use output
[volatile: 2026-06-27, verify rates]. The per-token rate table lives in
src/quorum/llm/client.py and must be checked against Anthropic's live pricing
before any dollar figure is trusted, because a wrong rate makes both the cap and
the reported cost wrong.

### Component vs end-to-end
The component level is the gated, primary measure. Gold claims and gold
adversarial pairs are fed to the detector and the confidence stage directly, so
all five questions run regardless of what retrieval can surface. This is
deliberate: Phase 2 recorded a retrieval ceiling (the renewable-grid question
recalls a fraction of its nine gold sources at top-10), so an end-to-end-only
reasoning metric would be capped by retrieval rather than measuring reasoning.
The end-to-end path (question, retrieve, extract, detect, confidence) is built
and reported separately and qualitatively; the renewable-grid question is where
the retrieval ceiling shows.

### Metrics
- Contradiction-recall (recall only): of the gold `contradicts` pairs, the
  fraction the detector flags as `contradicts`, per question and mean. Recall,
  not precision, because the product claim is that real disagreement is not
  hidden; the adversarial gold has no precision target this phase.
- Confidence-rank agreement (primary): Spearman (and Kendall as a second view)
  between the code-computed per-question ranking and the gold
  `expert_confidence_rank`, per question and mean. The abstention question
  (carbon tax, `expected_abstention` true) is excluded; you do not rank claims
  you are abstaining on. With 3 to 9 claims across 4 non-abstaining questions the
  correlation is small-n and noisy, so it is reported as directional with the
  small-n caveat and the confidence formula is not tuned to these numbers.
- Extraction spot-check: the extractor runs over the gold docs and its coverage
  versus `gold_claims` is reported as counts per question. Qualitative, not a
  gate.

### Gold re-curation (Phase 4a)
The first contradiction-recall number, 0.552 (ccs 0.750, nuclear 0.571,
renewable 0.333, mean over the three questions with positives), was measured
against an over-labeled gold. A blind rubric review of all 14 gold `contradicts`
pairs, decided independent of the detector's verdict, found 10 of them to be
over-calls: scope-different, jurisdiction-different, or useful-versus-necessary
mismatches labeled as head-to-head contradictions. The review was symmetric
across the detector's behavior: of the 8 pairs the detector had flagged, 4 were
also downgraded, and all 6 it had missed were over-calls. Downgrading on both
sides of the detector's verdict is what keeps the correction rubric-driven and
not score-driven. Full reasoning is recorded in the design-phase gold-set review notes, kept
outside this repository.

The 10 over-calls were relabeled (8 to `unrelated`, 2 to `agrees`); claims and
per-question confidence ranks were untouched. The corrected contested core has
4 confident `contradicts` pairs (ccs cc8/cc9, cc4/cc9, cc7/cc9; nuclear
nd6/nd8), all of which the detector already flags. Re-scoring the unchanged
detector verdicts in data/reasoning_outputs.json against the corrected gold
gives contradiction-recall 1.000 (ccs 3/3, nuclear 1/1; renewable now has zero
gold positives and drops out of the mean). This is a gold fix, not a model or
prompt change: the same stored verdicts move the number purely because the gold
was wrong before.

The 1.000 is not a headline win. On only 4 positives, all of them already
caught, contradiction-recall has stopped discriminating between detector
variants; it cannot distinguish a good detector from a lucky one at this scale.
The real result of this task is that a gold-labeling defect was surfaced and
fixed. For contradiction-recall to mean anything again, the contested core has
to grow toward more confident, genuinely head-to-head contradiction pairs; that
expansion is the priority Phase 4 item gating this metric. Confidence-rank
agreement is unchanged by the relabel (spearman mean 0.455, kendall mean 0.333):
confidence reads the detector's pairwise verdicts, not the gold labels, so
relabeling adversarial pairs does not touch it.

### Confidence formula (proposed default)
Confidence is pure code; the model does no arithmetic. For each claim, over the
detector's verdicts against claims from other sources only:

    confidence = agreement_count / n_other_sources - PENALTY_WEIGHT * contradiction_count

`agreement_count` and `contradiction_count` count distinct other sources, not raw
pair counts, so two agreeing claims from one source do not inflate confidence;
this is the corroboration-by-independent-sources thesis in code. `PENALTY_WEIGHT`
and the normalization denominator are named constants in
src/quorum/confidence/score.py. This is a proposed default to be tuned against
the gold confidence-rank at Phase 4, not a locked threshold, and it is not
overfit to the current five-question gold.

### Cost discipline
- Probe: `make reason-probe` runs extraction and detection on one question only,
  prints the measured per-call cost, and projects the full-component-eval spend
  (about 30 extraction calls plus the deduped within-question cross-source and
  adversarial pairs, on the order of 150 one-time calls). It does not proceed to
  the full run.
- Hard cap: the full run (`make reason-eval`) reads `QUORUM_SPEND_CAP_USD` and,
  before each call, aborts if the running total plus that call's bounded
  worst-case output cost would exceed the cap. The `max_tokens` ceiling bounds
  each call's worst-case output in advance and is the reliable floor; the dollar
  cap rides on the rate table. The actual spend is printed at the end.
- Replay fixtures: every extraction and verdict is written to
  data/reasoning_outputs.json with the model and prompt version. A separate
  scorer (`make reason-score`) recomputes contradiction-recall and
  confidence-rank from that artifact with no API call and identical numbers, so
  the metric reproduces. Keeping the model and prompt version in the artifact
  makes a future prompt or model change detectably stale.
- Zero-API CI: CI has no Anthropic key. The reasoning unit and replay tests run
  in the no-API job and score from the committed artifact; a guard test makes any
  attempt to construct a live Anthropic client in the scoring path fail. The live
  extraction and detection is a VPS-only step. `make check` stays green with no
  key and no database.

### Model pin (Sonnet vs Opus on the hard pairs)
The Sonnet 4.6 run was honest but modest, weakest on the renewable-grid
contradiction pairs. Switching the pin to Opus 4.8 is a one-line config change,
so it was probed before deciding. Over the 14 gold `contradicts` pairs, Opus
recall was 0.500 versus Sonnet 0.571 (Opus 0/3 on renewable-grid versus Sonnet
1/3), at about 1.66 times the per-call cost (a full eval projects to about $1.62
versus Sonnet's $0.918). Both models miss almost the same pairs and both label
them `unrelated`: a shared scope-judgment behavior, not a capability gap Opus
closes. The pin stays on `claude-sonnet-4-6`; the renewable weakness is a Phase 4
prompt and label item (tighten the detector's scope guidance, or revisit those
gold labels), not a model-tier swap. The client omits `temperature` for the Opus
and Fable families (which reject sampling parameters), so the pin flip stays a
one-line change if Phase 4 decides differently.

KB basis: RAG Evaluation Pipeline and Hallucination Guardrails; GenAI Evaluation
and Monitoring; Minimal RAG Evaluation Pipeline: Dataset, Three Metrics, Tracked
Aggregates.

## Consolidated harness and regression gate (Phase 4)
Phase 4 folds the per-phase scorers into one harness, src/quorum/eval/harness.py,
that recomputes every available metric from the committed artifacts and holds
them against a locked thresholds config. It calls no model and stands up no
database: context-recall is recomputed from data/retrieval_eval_results.json with
the Phase 2 scorer, and contradiction-recall plus confidence-rank are recomputed
from data/reasoning_outputs.json and the gold with the Phase 3 scorer. Both
scorers read stored model outputs, so the numbers reproduce. `make eval` prints
the unified report; `make eval-gate` runs the gate and exits non-zero on failure.

### Thresholds config and the baseline-minus-margin rule
Thresholds live in eval/thresholds.yaml, one entry per metric with a `status` of
`gated`, `report`, or `pending`, and a `floor` for gated metrics. Floors are set
by baseline minus a fixed margin (0.05 absolute), rounded down to a round number:
context-recall@10 baseline 0.509 minus 0.05 is 0.459, floored to 0.45. The config
records each baseline and the margin rule in a comment so every floor is
traceable. The baselines recomputed at Phase 4 entry are context-recall@10 mean
0.509, confidence-rank Spearman 0.455 (Kendall 0.333, a report-only companion),
and contradiction-recall 1.000.

### Gated, report-only, pending
Only context-recall is gated in v1. It is the stable, deterministic retrieval
signal: a source-set coverage number over a fixed corpus that moves only when
retrieval or the gold moves. confidence-rank and contradiction-recall are
report-only: confidence-rank is a noisy mean over four questions, so a tight
floor would false-fail a legitimate future confidence-formula change, and
contradiction-recall sits at 1.000 over four already-caught positives, so it no
longer discriminates between detector variants. Both flip to gated after the gold
expansion (v1.1) stabilizes them. citation-coverage and abstention-correctness
are reserved `pending` slots, gated at Phase 5 once generation exists; they are
shown in the report as pending, not computed.

### Per-artifact staleness guard
The gate checks each artifact against its own provenance before trusting its
numbers. data/reasoning_outputs.json must carry the pinned Claude model
(`claude-sonnet-4-6`) and prompt version (`reason-v1`);
data/retrieval_eval_results.json must carry the pinned embedding model and
revision plus the corpus snapshot id, and that id must match
data/snapshot_manifest.json (the Phase 2 evaluator stamps `corpus_snapshot_id`
into its config, so a corpus re-ingest under the same embedding revision still
trips the guard rather than leaving stale recall numbers undetected; the check
stays conditional for any older artifact that predates the stamp). Any missing
or mismatched artifact fails the gate.
The pins are imported from the same constants the pipeline uses
(src/quorum/llm/client.py and src/quorum/ingest/embeddings.py), so a future pin
change makes the committed artifact detectably stale without a second hand-edited
copy of the version string.

### Canary
The four confident contradicts of the Phase 4a re-curated gold (ccs cc8/cc9,
cc4/cc9, cc7/cc9; nuclear nd6/nd8) must stay flagged `contradicts` in the stored
verdicts, and context-recall must stay at or above its floor. The canary is a
guard against a future verdict regeneration silently dropping a real
disagreement; on today's committed artifact it is trivially green.

### Forward-looking by design
The gate is regression protection, not a quality certificate. It is
green-by-construction on Phase 4's frozen artifacts and bites only when the
scorer code, the confidence formula, the gold, or the artifacts change. It does
not validate current quality; the printed numbers are recomputed, not asserted.
It grows full teeth at Phase 5, when generation adds citation-coverage and
abstention-correctness and when the gold expansion flips confidence-rank and
contradiction-recall to gated. The confidence formula and the detector prompt are
unchanged this phase; gold expansion is the v1.1 trigger to gate the two
report-only metrics.

### CI
`make eval-gate` runs in the existing no-key, no-database job alongside the unit
and lattice tests. It recomputes from the committed artifacts, so CI never calls
the model or stands up Postgres. The build and integration jobs are unchanged.

## Generation and abstention (Phase 5a)
Phase 5a adds the generation surface: a citation-grounded answer step and a
code-driven abstention, plus the two generation-dependent metrics wired into the
Phase 4 harness. It is a paid-API phase, kept spend-bounded; the metrics
recompute from a committed artifact at zero cost thereafter.

### The generation step
`quorum.generate` takes a question and its reasoned context (the claims with
source_ids, the cross-source contradiction verdicts, and the pure-code confidence
score) and produces a structured answer: the answer text decomposed into atomic
assertions, each carrying the source_id(s) it is grounded in, an `abstained`
flag, and the confidence value. The model is the pinned `claude-sonnet-4-6` at
temperature 0 through the existing `quorum.llm` client; the prompt version is
`generate-v1`, recorded on the output so a future prompt or model change is
detectably stale. Component generation is primary: each gold question is fed its
gold reasoned context directly (gold claims plus the committed verdicts from
data/reasoning_outputs.json), so every answerable question exercises the metrics
regardless of the retrieval ceiling, and only the generation call is new spend.

### Grounding invariant (enforced in code, not trusted to the model)
A non-abstaining answer keeps only assertions that carry at least one source_id
and whose every source_id resolves to a supplied claim's source. Assertions that
cite nothing, or cite a source outside the supplied claims, are dropped, and the
dropped count is recorded on the answer; a fact outside the reasoned context is
never admitted. An empty tool result (the symptom of a response truncated at
max_tokens) is raised loudly rather than committed as an empty answer.

### Abstention threshold (value and rationale, untuned)
A question is answered only if its locked confidence score clears the threshold
constant `ABSTENTION_CONFIDENCE_THRESHOLD = 0.0`, read as: the question's best
claim must have strictly positive cross-source corroboration (max claim
confidence > 0). The value is the confidence formula's natural zero, the point at
which no independent source corroborates a claim net of the contradiction
penalty. It is structural, not fitted to the single gold abstention case: a
single-source question can never exceed it, because n_other_sources is 0 for every
claim and the agreement term is forced to 0. The gold carbon_tax question is
exactly that case (one gold source, max claim confidence 0.000), so it abstains;
the four multi-source questions clear the zero (0.286 to 0.833) and answer. The
confidence formula stays locked; the threshold only reads it, and it is not tuned
to carbon_tax.

### Component vs end-to-end, and the renewable honest ceiling
Component generation is the primary, gated arm. The end-to-end (retrieval-fed)
arm is reported separately, and the renewable-grid question is its honest-ceiling
demonstration: Phase 2 retrieval reaches none of its nine gold sources at top-10
(0/9), so the system has no grounded evidence and abstains with "insufficient
grounded evidence" rather than answering from ungrounded context. That abstention
is driven by the committed retrieval artifact and the gold, so it recomputes with
no API call. An answerable end-to-end path is deferred to a later phase; component
is where the metrics live this phase.

### The two metrics, recomputed from the artifact
The full run writes data/generation_outputs.json keyed by question, recording the
model, prompt version, the structured answer, the abstained flag, the confidence,
and the token usage. Both scorers read the answers from that artifact and reload
the truth (the corpus source ids from the frozen snapshot, the abstention labels
from the gold), so the numbers reproduce with no API and no database.

- citation-coverage (gated): over the cited (non-abstaining component) questions,
  the fraction of answer assertions whose every source_id resolves to a real
  corpus source. Measured baseline 1.000 (37/37), so the floor is 1.000 minus the
  0.05 margin = 0.95, recorded in eval/thresholds.yaml the same way as
  context-recall. Because generation drops ungrounded assertions, the committed
  artifact is 1.000 by construction; the floor is a live regression target that
  bites if a future generation run admits an uncited or fabricated citation.
- abstention-correctness (report-only): the system abstains on carbon_tax
  (expected_abstention true) and answers the rest; baseline 1.000 (5/5). It stays
  report-only at one gold positive and flips to gated at gold expansion, once
  there is more than one abstention case to discriminate on.

### Spend discipline (probe-bounded, then zero)
`make answer-probe` generates one answerable question, measures its cost, projects
the full run (the answerable count, the only calls the run makes), and stops. The
full run (`make answer-eval`) honors QUORUM_SPEND_CAP_USD (it aborts before a
breaching call) and the per-call max_tokens ceiling. The committed run spent about
six cents over four live generation calls; everything downstream (`make eval`,
`make eval-gate`, `make answer-score`, `make answer` with `--replay`) recomputes
from the committed artifact at zero cost. The one-time generation run is not in
CI; it is a gated manual/VPS step, and the no-API guard keeps CI from ever calling
the model.

### Gate status
The gate stays forward-looking regression protection, green-by-construction on the
frozen artifacts. citation-coverage now adds a live regression target on
generation: the gate fails if coverage drops below 0.95, and it fails on a stale
or missing generation artifact (wrong or absent model/prompt version) the same way
the reasoning and retrieval arms already do.

### MCP restraint
This phase introduces no external tool surface, so no `.mcp.json` is added;
docs/adr/ADR-0007 records the deliberate restraint and points back to the
ADR-0006 triggers that would justify one.

## Live answer and deploy (Phase 5b)
Phase 5b puts the pipeline behind a live HTTP endpoint and writes the deploy
assets, without running the deploy (that is a gated manual step after merge,
documented in docs/RUNBOOK.md).

### The /answer endpoint: live versus replay
`POST /answer` takes a question and returns the structured answer (the assertions
with their source_ids, the confidence, the `abstained` flag) plus a `source`
marker:

- `replay`: the question matches a committed gold question, so the answer in
  data/generation_outputs.json is served verbatim. No API key, no database, no
  spend. The carbon-tax gold question replays its abstention; the four answerable
  gold questions replay their cited answers.
- `live`: a novel question runs the full pipeline end to end (embed the query,
  hybrid retrieve from pgvector, extract claims, detect cross-source
  contradictions, score confidence in code, then synthesize a cited answer or
  abstain). The 5a invariants are preserved: the abstention threshold is
  unchanged, and the grounding invariant still drops ungrounded assertions and
  refuses a contentless answer (on the live surface that surfaces as an
  abstention, never a fabricated answer).
- `unavailable`: the live path could not run (no API key, no reachable database,
  or the demo budget is reached) and there is no committed answer to fall back to.
  The endpoint returns this graceful shape rather than a 500. A gold question is
  always answerable from replay regardless.

### Cost and abuse guards
- Durable cumulative spend cap: the running USD total of live generation spend is
  persisted in a Postgres table (`live_spend`), not a per-process counter. Before
  a live call the endpoint checks `total + projected_worst_case` against
  `QUORUM_SPEND_CAP_USD`; over the cap, the live path is disabled and the request
  falls back. Each live call's actual cost is appended to the table, so a restart
  or redeploy re-reads the budget instead of resetting it.
- Per-call max_tokens ceiling: reused from 5a (2048), bounding each call's
  worst-case output cost in advance.
- Per-IP rate limit: `QUORUM_RATE_LIMIT_PER_MIN` requests per minute per client
  IP, returning HTTP 429 over the limit. In-process and per-machine.
- `/healthz` exposes the live diagnostics: database reachability, key presence,
  the spend cap, the durable total, the remaining budget, and the derived
  `live_enabled` state.

### generate-v2 (house style on the answer surface)
The generation prompt gains the house-style constraint (no em-dashes, no banned
words), and its version constant is bumped to `generate-v2`. The banned-word list
is loaded from the single source (tools/banned_words.py) and folded into the
prompt, so the prompt and the guard never drift and the list still lives in one
file. The committed data/generation_outputs.json was regenerated once under
generate-v2 (probe-confirmed under the cap, about seven cents over four live
calls); the answer text is now house-clean, verified by the same banned-word guard
over the artifact. citation-coverage stays 1.000 (39/39) and abstention-
correctness stays 1.000 (5/5); the floor is unchanged at 0.95, since the change is
wording only, not grounding. The harness staleness guard is pinned to
generate-v2, so the prior artifact would read as stale.

### The gate is unchanged
The regression gate is the same forward-looking protection: it recomputes from the
committed artifacts with no key and no database, and it bites only when the scorer
code, the confidence formula, the gold, or the artifacts change. The live endpoint
and the spend ledger add no model call or database to CI: the `/answer` tests use
the key-absent, replay, and stubbed-total paths, so CI never calls the model or
stands up Postgres. Deploy is not in CI.

### MCP restraint at deploy
The deployed app reads its own Postgres directly as application infrastructure,
not as a model-driven external tool surface, so still no `.mcp.json`;
docs/adr/ADR-0008 records the decision and supersedes the "revisit at deploy" line
in ADR-0007.

## Gold expansion and gate flips (v1.1)

The v1.1 gold set grew from 5 questions and 49 adversarial pairs to 25 questions
and 184 pairs. The point was not a bigger number; it was to give the three
canary-thin metrics enough signal to gate instead of merely report. Three flipped
(contradiction-recall, abstention-correctness, confidence-rank); the flips, their
triggers, and their rollbacks are in docs/adr/ADR-0010. This section records how
the gold was built and the honesty caveats that ride with it.

### Expansion protocol and blind labeling
The 20 new questions span three tiers: 10 contested, 5 structural-abstention, and
5 rank-probes (later 4, see below). Candidate source pools were drawn by the hybrid
retriever, stance-neutral, top-N per question, and Roy signed off the 20 questions
before any worksheet was generated. A rank-probe whose pool could not support at
least 6 plausibly relevant sources was replaced, not padded (onshore-wind-lcoe was
swapped for nuclear-smr-cost on that rule).

Labeling stayed blind, and this is the load-bearing constraint. The independence
principle (labeling/RUBRIC.md) forbids any model involvement in setting claims,
polarities, pairs, or confidence ranks, because contradiction-recall and
confidence-rank are exactly the metrics flipping to gated: if a model helped author
the gold, those metrics would measure the system against itself. So this deviates
from the T-prompt, which had the agent draft candidate claims and pairs: the agent
drafted only questions and pools, and Roy hand-authored every claim, pair, and rank
on empty worksheets. The deviation is deliberate and preserves the gate.

### Context-recall: scorer definition change
recall_at_k now returns NaN for a question with no gold sources (the 5 structural-
abstention questions), and the mean ignores NaN, the same convention the Spearman
mean already used. So context-recall@10 is the mean over the 20 questions that have
gold sources: 0.5194. Counting the empty-gold rows as 0.0 instead would read 0.4155
over 25, which is not a retrieval regression but an artifact of scoring abstention
rows as if they were retrieval probes. Both numbers are stated for transparency; the
gated metric is the 0.5194 over 20. The change is in src/quorum/retrieval/evaluate.py
(math.nan for empty gold_sources, a NaN-ignoring mean). Validation: an ephemeral
re-embed reproduces the original Phase-1 retrieval byte-for-byte (old mean 0.509),
so the move is a scoring-convention change, not a retrieval change.

### The pool-drawn softer recall bar
The new questions' gold_sources are drawn from the retrieval pool the labeler saw,
not from an independent exhaustive sweep of the corpus. That makes context-recall on
the new questions a softer bar than on the 5 originals, where the gold was curated
independently: a source outside the pool can never be a gold miss for a new question.
This is a known, accepted limitation of expanding gold from a retrieval pool; it is
recorded here rather than hidden, and it is why the recall floor stays conservative.

### Confidence-rank: the honest replacement
The old 0.455 was a 4-question directional number. Over 18 rankable questions
(non-abstention, at least two ranked claims) the mean is 0.1872, with a bootstrap
90% CI of [0.0699, 0.2991] (half-width 0.1146, seeded and deterministic). The
interval excludes zero, so the correlation is weak-but-positive, not noise. The
conditional flip criterion (n >= 15 and CI half-width <= 0.15) is met. The floor
(0.10) sits above the CI low by design; ADR-0010 explains why that is regression
protection, not a claim the true value exceeds 0.10. Tuning the confidence formula
to lift the number is named future work, not done here.

### Contradiction-recall: the metric discriminates again
Over 23 confident-contradict gold pairs (was 4, all already caught), recall is
0.4167. A value below 1.000 is the healthy outcome: the metric now separates a good
detector from a lucky one instead of resting on a handful of pre-caught pairs. The 4
Phase-4a canary contradictions stay individually asserted, so the broad recall and
the canary are independent guards.

### Abstention-correctness and the two standing false-abstentions
7 abstention positives (was 1); 23 of 25 correct, 0.92. The two misses are
hydropower-reservoir-methane and offshore-wind-capacity-factor. Both were checked
against the committed blind labels: for a false-abstention to stand as a real system
limitation rather than a gold error, the labeler's adversarial pairs must contain at
least one cross-source `agrees` pair (two claims from different sources), so the
corpus genuinely can corroborate a confident answer that the frozen formula declined
to give. Both have such a pair, so both stand as documented limitations, not gold
fixes. Relabeling a question because the system abstained would be score-driven, the
exact failure mode the Phase-4a re-curation guarded against.

Battery-cost-learning-rate was the counter-case. Its blind labels contain no
cross-source `agrees` pair, so the corpus cannot corroborate a confident answer and
the abstention is correct. It was relabeled to expected_abstention, flipping only the
flag: its claims, pairs, and rank stay intact, with the one-line rubric justification
in the worksheet. That moves it from rank-probe to abstention, which is why the
rank-probe tier is now 4 questions, flagged not padded.

### Two tier-floor deviations, flagged not padded
Two tiers landed below their nominal target counts and are accepted as-is rather than
padded with weak questions: the rank-probe tier at 4 (after the battery relabel) and
the near-miss hard-negative count. Padding to hit a round number would degrade the
gold; the deviations are recorded here and in the PR as flagged-not-padded.

### Deviation from the T-prompt's model-independence assumption
Beyond the blind-authoring deviation above, the T-prompt assumed the agent would
supply candidate claims and pairs for the labeler to accept or reject. That path was
not taken, for the independence reason: the agent's role was capped at questions and
pools. The gating metrics are therefore free of model authorship end to end.

### Bootstrap CI, and the regen
The Spearman CI is a seeded bootstrap (src/quorum/reasoning/metrics.py,
bootstrap_mean_ci, NaN-dropped, deterministic), so the recompute stays bit-stable and
CI never depends on a random seed. The v1.1 artifacts were regenerated under the same
frozen pins (claude-sonnet-4-6, reason-v1, generate-v2, bge-base at the pinned
revision, snapshot 2026-06-27-climate-v1) at a $10 one-shot spend cap; actual spend
was $6.92. The below-floor gate tests (a synthetic sub-floor value per newly gated
metric, and the confidence-rank conditional exercised in both branches) lock the
gate behavior.

### Incident: corpus wipe during triage
During v1.1 triage a full test run was pointed at the live deploy database, and a
DB-fixture teardown deleted the 1000-document corpus. It was restored from the frozen
snapshot. The root cause and the guard added in response (a DB test fixture that
refuses to run against a database already holding documents unless QUORUM_TEST_DB=1
is set) are written up in docs/incidents/2026-07-03-corpus-wipe.md and ship in this
PR.

## Faithfulness judge (v1.2)

v1 measured citation coverage (does a claim point at a real source) but not
faithfulness (does that source support the claim). v1.2 adds the first
LLM-as-judge. An independent model reads each answer assertion and the full
text of the source(s) it cites, and returns one of supported,
partially_supported, or not_supported. The judge is claude-haiku-4-5 with
prompt version judge-v1, a deliberately different tier from the pipeline pin
(claude-sonnet-4-6) so the judge is not grading its own model family. It grades
against the cited source document, the title and abstract from the frozen
snapshot, which is the same text the generator was shown. It does not grade
against a chunk: the snapshot stores documents, not sub-document chunks, so the
document is the resolvable unit.

The judge ships report-only, and it does not ship as faithfulness. A
pre-registered naming gate decided that. The number may be called faithfulness
on public surfaces only if raw judge-human agreement is at least 0.85 AND
Cohen's kappa is at least 0.7. Kappa came in at 0.562, below the 0.7 threshold,
so the gate failed on the kappa arm and the metric ships as judge-agreement, an
experiment, with the disagreement analysis below. See docs/adr/ADR-0011.

### Split discipline

judge-v1 was refined on the 10 train questions of the sealed
eval/judge_split.json only, at most 3 iterations, 2 used. Each prompt change is
logged against the specific train disagreements that motivated it in
docs/judge_v1_iteration_log.md. No holdout observation motivated any change. The
15 holdout questions were scored exactly once with the frozen prompt, and that
single run is the sole committed artifact (data/faithfulness_outputs.json). The
train runs are gitignored so they can never be mistaken for the scored number.
The holdout hand-labels were authored blind by construction: the label sheet
(labeling/faithfulness_holdout_labelsheet.jsonl) is emitted from the generation
artifact alone, with no judge verdicts, before the holdout judge run, so there
was no verdict for the labeler to anchor on.

### The two numbers, kept distinct

These are two different measurements and neither stands in for the other.

- Judge strict support score (unvalidated): 0.876. Over the 105 holdout
  assertions the judge marked 92 supported, 13 partially_supported, and 0
  not_supported (strict scoring counts partial against the score). This is the
  judge's own read of its own outputs, not a validated faithfulness figure, and
  it is never presented as faithfulness.
- Judge-human agreement: 0.924 raw, Cohen's kappa 0.562. Roy hand-labeled all
  105 holdout assertions blind against the same three-way schema. Judge and
  human agree on 97 of the 105 rows.

### Why kappa deflates while raw agreement is high

Both labelings are heavily skewed toward supported. Roy marked 98 of 105
supported and 7 partially_supported; the judge marked 92 supported and 13
partially_supported. Neither produced a single not_supported verdict on the
holdout. With marginals that lopsided, chance agreement alone is high: for the
three-way labels it works out to 0.826. Cohen's kappa measures agreement above
chance, so kappa = (0.9238 - 0.8260) / (1 - 0.8260) = 0.562 (the code carries
the unrounded values). The 92.4 percent raw
agreement is real, but on a near-degenerate label distribution kappa is the
honest, and much lower, number, and it is the one the naming gate reads.

### Disagreement analysis (8 rows)

The two labelings disagree on 8 of 105 assertions. 7 of the 8 are the judge
being stricter on the partially_supported versus supported boundary: the judge
withheld full support where Roy read the cited source as entailing the whole
assertion. For a support metric that is the safe direction to err, the judge
under-claims rather than over-claims. 1 is the reverse
(renewable_grid_reliability #0), where the judge called supported and Roy held
partial because the affirmative feasibility clause was not directly stated by
the cited source. No disagreement crossed the supported versus not_supported
extremes.

Roy's human_note text for the 8 disagreement rows follows. It is reproduced
from the label sheet with one punctuation change only: a single em-dash in the
renewable_grid_reliability #0 note is rendered here as a spaced hyphen to
satisfy the repository's no-em-dash house style. The verbatim notes, em-dash
included, live in labeling/faithfulness_holdout_labelsheet.jsonl.

- ev_lifecycle_emissions #5 (Roy supported, judge partial): Source states
  'significant environmental benefit from reusing the existing EV battery' vs
  manufacturing new; entails offsetting manufacturing-phase burden.
- grid_battery_storage_cost #2 (Roy supported, judge partial): Jacobson source
  explicitly: 'No natural gas, biofuels, nuclear power, or stationary batteries
  are needed' for low-cost reliable 100% WWS using thermal/pumped
  hydro/hydrogen + demand response. The 'directly contradicts' framing is a
  characterization but the factual content (batteries-free 100% renewable grid)
  is stated.
- grid_battery_storage_cost #11 (Roy supported, judge partial): Source:
  'Primary and secondary batteries are included in optimal clean fuel-based
  systems across all decarbonization levels.' Matches 'batteries consistently
  selected across all decarbonization levels.'
- grid_battery_storage_cost #18 (Roy supported, judge partial): Source:
  'relatively high shares of VRE are achievable with moderate amounts of
  electricity storage, the role of long-term storage increases as the VRE share
  approaches 100%.' Matches.
- renewable_grid_reliability #0 (Roy partial, judge supported): First cited
  source (COVID lockdown) supports 'without grid investments and other
  technologies ... increased share of intermittent renewables is likely to
  increase costs of maintaining a reliable grid' - supports the 'requires
  complementary tech/grid investment' clause. The second cited source
  (nuclear-renewable hybrid program plan) is only weakly on point. The
  assertion's core claim ('high-renewable grids CAN stay reliable') is not
  directly stated by the COVID source, which is about cost not feasibility.
  Partial: complementary-investment clause supported, the affirmative
  feasibility clause not clearly stated.
- rooftop_solar_cost_shift #10 (Roy supported, judge partial): Source: move to
  capacity-based tariffs to 'reduce cross-subsidisation between consumers.'
  Exact match.
- solar_pv_lcoe #4 (Roy supported, judge partial): Both cited: experience-curve
  source (2040 PV 104, CSP 68, offshore wind 82 EUR2012/MWh) and SunShot source
  (PV already cheaper, hindering CSP). Disagreement accurately grounded in the
  two texts.
- wind_backup_emissions #10 (Roy supported, judge partial): Source (Economics
  of Wind Power): 'the costs of wind power likely exceed the benefits' at high
  penetration, citing backup-generation and network instability needs. Matches.

### Cost discipline

The build ran under a $5.00 spend cap with a $1.00 per-run cap, probe first. A
train probe measured $0.001956 per assertion and projected the holdout run at
about $0.205, well under the per-run cap. Actual total build spend was $0.597:
probe $0.016, two train iterations $0.184 and $0.186, and the single holdout run
$0.212.

### Gate status and gating trigger

faithfulness is report-only in eval/thresholds.yaml: recomputed and printed by
make eval, never able to fail make eval-gate. The judge pins (claude-haiku-4-5,
judge-v1) are covered by the same per-artifact staleness guard as the gated
arms, so a missing or stale judge artifact still fails the gate even though the
metric itself does not floor. Promoting this metric to gated is deferred to the
ADR-0011 trigger (human validation passed and two stable runs); the naming gate
did not pass here, so that trigger is not met and no floor is set.
