# ADR-0011: faithfulness judge (v1.2), report-only, ships as judge-agreement

Status: Accepted (2026-07-04)

## Context
v1 measures citation coverage (a claim points at a real retrieved source) but
not faithfulness (that source actually supports the claim). v1.2 adds the first
LLM-as-judge to close part of that gap as a measurement, not yet as a gate. An
independent model (claude-haiku-4-5, prompt version judge-v1) reads each answer
assertion and the full text of the source(s) it cites and returns one of
supported, partially_supported, or not_supported. The judge tier is chosen to
differ from the pipeline pin (claude-sonnet-4-6) so the judge is not grading its
own model family.

The judge grades against the cited source document, the title and abstract from
the frozen snapshot, which is exactly the text the generator was shown. It does
not grade against a chunk. The snapshot stores documents, not sub-document
chunks, so the document is the resolvable unit and the only text a source id can
name.

A naming gate was registered in advance of any run: the number may be published
as faithfulness only if raw judge-human agreement is at least 0.85 AND Cohen's
kappa is at least 0.7. Otherwise it ships as judge-agreement, an experiment,
with the disagreement analysis. A larger judge model was explicitly not a
same-PR fallback.

## Split discipline
judge-v1 was refined on the 10 train questions of the sealed
eval/judge_split.json only, at most 3 iterations (2 used), each change logged
against the specific train disagreements that motivated it
(docs/judge_v1_iteration_log.md). The 15 holdout questions were scored exactly
once with the frozen prompt, and that run is the sole committed artifact
(data/faithfulness_outputs.json). Train runs are gitignored. The holdout
hand-labels were authored blind by construction: the label sheet is emitted from
the generation artifact alone, with no judge verdicts, before the holdout judge
run.

## Decision
Ship the judge report-only, and ship it as judge-agreement, not faithfulness.

- Raw judge-human agreement is 0.924 (97 of 105 holdout assertions), which
  clears the 0.85 arm.
- Cohen's kappa is 0.562, below the 0.7 arm. The gate fails on the kappa arm as
  pre-registered.
- Therefore the public name is judge-agreement. The judge's own strict support
  score, 0.876 (92 of 105 supported), is published as an unvalidated judge
  score and is never presented as faithfulness.

The kappa deflation is a prevalence effect, not a labeling breakdown. Both
labelings are heavily skewed toward supported (Roy 98 of 105, judge 92 of 105,
neither with a single not_supported), so chance agreement alone is 0.826 and
kappa = (0.9238 - 0.8260) / (1 - 0.8260) = 0.562 (unrounded in code). Of the 8
disagreements, 7 are the
judge being stricter on the partial versus supported boundary, the safe
direction for a support metric, and 1 is the reverse. The full analysis with
Roy's per-row notes is in docs/EVALUATION.md (v1.2).

No judge model swap ships in this PR. Trading to a larger judge to move the
number was ruled out in advance and is not done here.

## Gating trigger and posture
faithfulness is report-only in eval/thresholds.yaml: recomputed and printed by
make eval, never able to fail make eval-gate. The judge pins (claude-haiku-4-5,
judge-v1) are covered by the same per-artifact staleness guard as the gated
arms, so a missing or stale judge artifact still fails the gate. Promotion to
gated is deferred until the trigger is met: human validation passes the naming
gate AND two stable runs agree. The naming gate did not pass here, so the
trigger is not met and no floor is set.

## Future work (council questions, not actions)
These are recorded for a future council to decide. Neither is an action taken in
this PR.

- (a) judge-v2 boundary work on the train subset. The 7 judge-stricter
  disagreements cluster on the partial versus supported boundary. A future
  judge-v2 iteration, still confined to the train questions under the same split
  discipline, could sharpen that boundary. Whether to spend that iteration, and
  against which train cases, is a council question.
- (b) whether a prevalence-insensitive validation statistic belongs next to kappa.
  Cohen's kappa is the honest number on this near-degenerate label distribution,
  but it is prevalence-sensitive by design. Whether to report a
  prevalence-adjusted statistic (for example PABAK) alongside kappa, and whether
  such a statistic should have any bearing on the naming gate, is a council
  question. The naming gate as registered reads kappa, and that is unchanged.

## MCP restraint
Unchanged. The judge is a direct Claude API call through the existing LLMClient;
it adds no server and no tool-execution runtime. The standing decision to defer
MCP (ADR-0006, ADR-0007, ADR-0008) still holds, and nothing in v1.2 meets a
trigger to revisit it.

## Consequences
The README scorecard gains a judge-agreement row that keeps the two numbers
distinct (0.876 unvalidated judge score; 0.924 raw agreement and 0.562 kappa),
and the citation-coverage caveat now points at it. make eval-gate behavior for
the five gated metrics is byte-identical to the pre-branch capture; the only
additive gate line is the judge-artifact staleness check. Harness tests lock the
report-only posture (a doctored-to-zero judge artifact does not fail the gate)
and the staleness guard (a wrong judge model or prompt version, or a missing
artifact, fails the gate).
