# ADR-0010: v1.1 gate flips (contradiction-recall, abstention-correctness, confidence-rank)

Status: Accepted (2026-07-03)

## Context
The v1.1 gold expansion grew the eval set to 25 questions and 184 adversarial
pairs (from 5 and 49). Three metrics that were report-only in Phase 4, because the
thin gold could not discriminate a good result from a lucky one, now carry enough
signal to gate. Their triggers, defined in advance, are met. Baselines were
recomputed from the v1.1-regenerated artifacts under the frozen pins
(claude-sonnet-4-6, reason-v1, generate-v2, bge-base at the pinned revision,
snapshot 2026-06-27-climate-v1). The full old-versus-new table lives in
eval/thresholds.yaml and docs/EVALUATION.md.

## Decision
Flip three metrics from report to gated, each with a floor set by the standing
rule (baseline minus 0.05, rounded down to a multiple of 0.05).

### contradiction_recall: report -> gated
- Baseline 1.000 -> 0.4167. Floor 0.35.
- Trigger: at least 20 confident-contradict positives. Met at 23 (was 4). A
  baseline below 1.000 is the expected, healthy outcome; the metric discriminates
  again rather than resting on four already-caught pairs.
- Rollback: back to report if a future blind re-audit downgrades at least 25
  percent of the positive class, or the class shrinks below 10.

### abstention_correctness: report -> gated
- Baseline 1.000 -> 0.92 (23/25). Floor 0.85.
- Trigger: at least 5 abstention positives. Met at 7 (was 1). The two misses are
  documented false-abstentions (hydropower_reservoir_methane,
  offshore_wind_capacity_factor): the frozen confidence formula abstains where the
  blind labels carry a cross-source agreement. That is a real system limitation
  held honestly in the baseline, not a gold error.
- Rollback: a mislabeled abstention case means fix the gold and re-baseline, never
  loosen the floor. Back to report if positives drop below 5.

### confidence_rank_spearman: report -> gated (conditional, criterion met)
- Baseline 0.455 -> 0.1872. Floor 0.10.
- Trigger: the mean is over at least 15 rankable (non-abstention, at least two
  ranked claims) questions, and a bootstrap 90 percent confidence interval has a
  half-width of at most 0.15. Met: n = 18, half-width 0.1146, interval
  [0.0699, 0.2991]. The old 0.455 was a 4-question directional number; 0.1872 over
  18 questions is the honest, weak-but-positive replacement.
- Rollback: back to report if the CI half-width grows past 0.20 on a future gold
  revision. A confidence-formula change is the separate intentional-update path,
  not a rollback.

## Note on the confidence-rank floor and the CI
The Spearman floor (0.10) sits above the bootstrap CI low (0.0699). This is
intentional. The gate is regression protection, not a claim that the true value
exceeds 0.10: a recompute only moves the value on an intentional change (gold,
formula, or artifacts), so a sub-floor result is always a reviewed event, not a
silent drift. The CI-half-width-over-0.20 rollback trigger above is the guard for
the interval widening on a future gold revision.

## Consequences
`make eval-gate` now fails on a regression in any of the three metrics, not only
context-recall and citation-coverage. The gate stays green-by-construction on the
committed artifacts; below-floor gate tests (a synthetic sub-floor value per newly
gated metric, and the confidence-rank conditional tested in both branches) lock
the behavior. Confidence-formula tuning to lift the Spearman number is named
future work; it is not done here.
