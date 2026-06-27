# Quorum v1 fixtures

Schema source of truth: `examples/quorum_v1/models.py` (Pydantic v2).

## Seed rows (illustrative, not data)
- `golden_seed.jsonl` - 2-3 climate/energy `GoldenRow` examples built from real
  documents in the frozen corpus snapshot (cited by `source_id`, all resolving in
  `data/corpus_snapshot.jsonl`). Illustrative, not the labeled set.
- `adversarial_seed.jsonl` - matching `AdversarialPair` examples.

## Contested-core labeling templates (empty; Roy fills these)
- `golden_core_template.jsonl` - one `GoldenRow` per line. Shape:
  `{question, gold_sources, gold_claims:[{claim_id, claim_text, source_id, polarity, span?}],
  answer_gold_citations, expert_confidence_rank, expected_abstention}`.
- `adversarial_core_template.jsonl` - one `AdversarialPair` per line. Shape:
  `{claim_a_id, claim_b_id, label}` where label is `contradicts|agrees|unrelated`.

Candidates to label are in `../core_candidates.jsonl` (`CoreCandidate` shape),
grouped by contested question. They are a heuristic selection aid: `stance_signal`
is a weak signal, never a label. Hand-labeling the ~50 core (and the ~50
adversarial pairs plus expert confidence ranks) is the Phase 1 completion item,
done with Roy before Phase 2.

## Archive
`_archive/` holds the Phase 0 health-domain seed rows, kept for reference after
the climate/energy migration.
