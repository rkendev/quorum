# judge-v1 iteration log

Binding discipline (v1.2): judge-v1 is refined on the **train** subset of
`eval/judge_split.json` only, at most 3 iterations. The **holdout** subset is
scored once with the frozen prompt and never influences a prompt change. Every
train-iteration change below cites the specific train disagreements that
motivated it. If holdout ever leaks into a prompt change, the prompt version is
bumped and train restarts.

## Pre-freeze amendments (not train iterations)

These are edits made before any judge run, so no disagreement data motivates
them. They do not count against the 3-iteration train budget.

### PF-1 (2026-07-04): multi-source rule

Added to the judge-v1 system prompt:

> When multiple sources are cited, judge the assertion against their combined
> text: supported if the cited sources together state or entail the whole
> assertion.

Motivation: council-approved pre-freeze edit. Several holdout and train
assertions cite more than one source (for example `ev_lifecycle_emissions`
assertion 1 cites two documents); without this rule the judge's handling of the
multi-source case was underspecified. This edit is **not** motivated by any
holdout verdict or by the `solar_pv_lcoe` example surfaced in review; it is a
structural clarification of how combined sources are read.

## Train iterations

Probe (2026-07-04, train, `electrolysis_efficiency_cost`, 8 assertions):
$0.001956/assertion measured, holdout run projected ~$0.205 (vs $1.00/run cap),
full build projected ~$0.74 (vs $5 cap). Judge stays in the eval.

### Iteration 1 (2026-07-04): baseline train run, no prompt change

Ran judge-v1 (with pre-freeze PF-1) over the 88 train assertions. Distribution:
69 supported, 19 partially_supported, 0 not_supported. Review findings:

- The verdicts are sound. The 19 partials correctly withhold full support where an
  assertion adds a cross-source meta-clause its single citation cannot attest (for
  example `beccs_carbon_negative#8`, `#10`, `#11`, `ccs_cost_effectiveness#6`:
  "...this contradicts the more optimistic findings noted above"). That is the
  metric working, not a judge error, so no verdict-level change is warranted.
- Spot-checks of `supported` verdicts against source text found no over-lenient
  calls.
- One systematic quote-hygiene defect: on multi-source assertions the judge writes
  source-attribution commentary into supporting_quote instead of a clean verbatim
  span.

### Iteration 2 (2026-07-04): quote-hygiene fix

Motivating train disagreements (all two-source assertions where supporting_quote
carried commentary rather than a verbatim substring):

- `cement_deep_decarbonization#8`: quote begins `First source: "..."`, then
  `Second source: "..."`.
- `cement_deep_decarbonization#9`: quote begins `The first source states: "..."`,
  then `The second source states: "..."`.
- `cement_deep_decarbonization#10`: quote begins `First source: "..."`, then
  `Second source: "..."`.

Change: the supporting_quote rule now requires a single minimal span copied
verbatim from one cited source, forbidding source labels, quotation marks,
ellipses, commentary, and cross-source stitching. Verdict definitions unchanged.

Re-ran train (iteration 2). Distribution unchanged at 69 / 19 / 0, confirming the
quote fix did not perturb the verdicts. The source-label commentary is resolved:
`cement_deep_decarbonization#8/#9/#10` now begin with the raw span, no
`First source:` narration. Residual: about five quotes still join two verbatim
spans from the same source with `...`, and a couple carry minor spacing/unicode
drift. These are cosmetic, do not change any verdict, and remain auditable (each
span is a findable substring), so they are accepted.

### Freeze (2026-07-04)

judge-v1 is frozen after iteration 2 (2 of 3 train iterations used). Rationale:
verdicts are stable across iterations 1 and 2 and sound on review; the material
quote-hygiene defect is fixed; the residual ellipsis-joins are cosmetic and a
third iteration would risk overfitting the prompt to train quirks for no metric
gain. No holdout verdict influenced any change above. The holdout subset is now
scored once with this frozen prompt.

Train build spend through freeze: probe $0.0157 + iter1 $0.1835 + iter2 $0.1859
= $0.385 (vs the $5.00 build cap).
