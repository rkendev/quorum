# Contested-core labeling rubric

This is the methodology for hand-labeling the Phase 1 gold set. It defines how to
label; it does not make any label call. Every judgment is the labeler's.

## Independence principle (read first)

Label from the abstracts in each worksheet and your own expert judgment. Do not ask
an LLM whether two claims conflict or how to rank confidence. The product's
contradiction detector is itself a model call, so if a model helped set these
labels, contradiction-recall and confidence-rank agreement would measure the model
against itself and the gold set would lose its independence. The tooling here is a
scribe and validator only, and the human judgment is the whole point.

## Claims

For each candidate, write 1 to 3 atomic claims the abstract makes about the
question.

- Atomic: one assertion per claim. Do not combine two ideas into a single claim.
- Faithful: paraphrase what the source says, do not add your own conclusion.
- Source-attributed: each claim belongs to the candidate it sits under, so its
  source_id is inherited automatically.
- polarity is relative to the question:
  - affirms: supports a yes answer.
  - denies: supports a no answer.
  - qualifies: conditional, partial, or mixed (yes-but, depends-on).
- A candidate whose abstract says nothing about the question gets zero claims.

## Adversarial pairs (contradiction labels)

These are the gold for contradiction-recall. For pairs of claims you assessed,
assign one label:

- contradicts: the two claims cannot both be true about the same proposition under
  the same conditions. This is a genuine head-to-head conflict.
- agrees: same direction or compatible.
- unrelated: no logical bearing on each other.

Guidance:

- Watch scope and conditions. "A carbon tax cut emissions in Sweden" versus "no
  measurable effect in British Columbia" is usually unrelated (different contexts),
  not a contradiction. Reserve contradicts for a true same-proposition conflict.
- Deliberately include some near-misses (claims that look related but are not) as
  agrees or unrelated. They guard against a detector that flags contradiction on
  everything.
- You need not enumerate every possible pair, but mark every genuine conflict in a
  question as contradicts, because recall is measured against exactly those.

## Confidence ranking

`expert_confidence_rank` is the gold for the primary metric (confidence-rank
agreement). Order all of a question's claims from the one you are most confident is
true to the one you are least confident is true, given the whole corpus. Weigh how
many independent sources corroborate a claim and how much unresolved contradiction
sits on it. Rank by your assessed truth, not by how assertive a single source
sounds.

## Abstention

Set `expected_abstention: true` when the corpus genuinely cannot support a confident
answer (evidence is sparse or evenly conflicting). A non-abstaining worksheet must
carry at least one claim; the importer enforces this so a confident gold answer is
never left uncited.

## Mechanics and consistency

- claim_id: short and unique within the file (ct1, ct2, ...). Do not use a colon;
  the importer namespaces by question_id on write.
- The confidence rank must list every claim_id in the file, no more and no fewer.
- Adversarial pairs may only reference claim_ids you defined in that file.
- Work one question at a time, then run `make label-import` to catch mechanical
  errors early. It validates all worksheets together and writes nothing until every
  field passes, printing the exact file and field on any error.

## What each field grounds

- claims and their source_ids -> citation-coverage and claim extraction reference.
- adversarial pairs labeled contradicts -> contradiction-recall.
- expert_confidence_rank -> confidence-rank agreement (the primary gate).
- expected_abstention -> abstention-correctness.

The corpus is frozen (data/corpus_snapshot.jsonl), so the source_ids you label stay
valid for the life of the snapshot.
