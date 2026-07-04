"""Faithfulness judge (v1.2): an independent model checks that each answer
assertion is supported by the text of the source it cites.

Report-only this release. The judge is a deliberately cheaper tier
(claude-haiku-4-5) than the pipeline pin so it is not grading its own family, and
it grades entailment against the FULL text of the cited source document (title +
abstract from the frozen snapshot), never the whole corpus: an assertion that is
true elsewhere in the corpus but not supported by its own citation is
not_supported. That is the point of the metric.

The split discipline is binding: judge-v1 iterates on the train subset of
eval/judge_split.json only; the holdout subset is scored once and committed. See
docs/EVALUATION.md (v1.2) and docs/adr/ADR-0011.
"""
