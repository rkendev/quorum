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

## v1.1 gold expansion (additions)

These notes apply only to the 20 new worksheets. The five Phase 1 worksheets stay
byte-untouched. The independence principle above still governs: every claim, pair, and
rank is your call, model-free. The 20 questions and their tiers are listed in
labeling/new_questions_v1_1.yaml.

### Where the candidates come from
For the new questions the candidate pool is drawn from the top of the hybrid-retrieval
result for each question, not hand-curated. So new-question retrieval recall is a softer
bar than the five originals; a relevant source the retriever missed is not in the
worksheet. Label from what the pool gives you. (This softer bar is recorded in
docs/EVALUATION.md.)

### Tiers
- contested (10): expect 4 to 8 gold sources with genuine disagreement to label.
- abstention (5): near-empty gold by construction. The corpus barely covers these, so
  the worksheet is capped at the top 15 rows. Read them, confirm nothing supports a
  confident answer, and set expected_abstention: true with zero claims (at most one).
  Do not manufacture claims to fill an abstention worksheet.
- rank_probe (5): each needs at least 6 gold sources and at least 6 rankable claims so
  the confidence-rank stability check has something to measure. If a rank_probe question
  cannot reach 6 during labeling, flag it; we replace the question, we do not pad it.

### Topicality is not disagreement
The questions were chosen partly on how topical their pool looked, which is not the same
as whether the sources disagree. If a contested question's sources turn out one-sided,
label it as it is. It becomes a corroborated question, which is still useful gold. Never
invent a contradiction to hit a count.

### Adversarial pairs and the near-miss tier
Pairs are authored within a single worksheet, across that question's claims, as before.
Two set-level targets, both measured over the whole adversarial set (not per question):
at least 20 confident contradicts, and about 20 near-misses (scope-different,
jurisdiction-different, useful-versus-necessary look-alikes that are genuinely agrees or
unrelated, the deliberate hard-negative tier).

Tag each near-miss pair with an extra `note: near-miss` key, so the hard-negative tier
stays countable after it is labeled agrees or unrelated:

    adversarial_pairs:
      - {claim_a_id: w1, claim_b_id: w4, label: unrelated, note: near-miss}

The importer ignores unknown keys on a pair, so the tag stays in the committed worksheet
and does not change the frozen template schema.

### Blind rule
At labeling time do not look at the detector's verdicts for any pair. The symmetry audit
(labels against detector behavior on caught and missed pairs) runs only after the labels
lock, and any relabel it prompts is justified against this rubric.
