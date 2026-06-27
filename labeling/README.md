# Contested-core labeling

Hand-labeling workspace for the Phase 1 gold set. The tooling is a scribe and
validator only: it never calls a model and never judges whether a claim,
contradiction, or ranking is correct. That is what keeps the gold set independent
of the product's Claude-based contradiction detector.

## Files

- `worksheets/<question_id>.yaml` - one worksheet per contested question,
  generated from the frozen snapshot and the contested-core candidates. Each
  carries every candidate's `source_id`, `title`, and full `abstract`, with empty
  slots for Roy to fill. Committed so the labeling is auditable and re-runnable.

## Flow

1. `make label-generate` writes the empty worksheets from the committed snapshot
   and candidates. Deterministic, no database.
2. Roy fills each worksheet offline at his own pace:
   - `claims`: 1-3 atomic claims per candidate, each `{claim_id, claim_text,
     polarity}`. `claim_id` is unique within the file; `polarity` is
     `affirms | denies | qualifies`.
   - `adversarial_pairs`: `{claim_a_id, claim_b_id, label}` across claims in the
     same file. `label` is `contradicts | agrees | unrelated`.
   - `expert_confidence_rank`: every claim_id in the file, most to least confident.
   - `expected_abstention`: true if the corpus does not support a confident answer.
     A worksheet with no claims must set this to true; a non-abstaining worksheet
     must define at least one claim, so a confident gold answer is never uncited.
3. `make label-import` validates every worksheet before writing anything. On any
   error it prints the precise file and field and writes nothing. On a clean run it
   writes the namespaced gold templates under
   `examples/quorum_v1/fixtures/` (`golden_core_template.jsonl` and
   `adversarial_core_template.jsonl`), which validate against the Pydantic models in
   `examples/quorum_v1/models.py`.

Fix any flagged field and re-run until the import is clean, then commit the filled
worksheets together with the populated templates.
