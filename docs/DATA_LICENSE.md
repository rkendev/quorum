# Corpus data license

The retrieval corpus is the committed frozen snapshot at
`data/corpus_snapshot.jsonl`: 1000 documents, each stored as title, abstract,
external id, optional DOI, publication date, source, and a coarse `license` tag.
The snapshot stores descriptive metadata only. It does not store any article
full text (no PDFs, no LaTeX source, no body text); the `abstract` field holds
the abstract as published in each source's metadata record.

## Per-source provenance and license

### OpenAlex (549 rows, `source: "openalex"`)
OpenAlex distributes its catalog, including titles and abstracts, under the
Creative Commons CC0 1.0 Public Domain Dedication. The snapshot reconstructs each
abstract from the OpenAlex `abstract_inverted_index` at ingest time. Every
OpenAlex row carries `license: "CC0"`. These rows are public-domain dedicated and
redistributable without restriction.

Reference: OpenAlex documentation, "CC0 license" (https://docs.openalex.org/).

### arXiv (451 rows, `source: "arxiv"`)
The snapshot stores the arXiv title and abstract, fetched from the arXiv API
(`export.arxiv.org/api/query`) as the Atom `title` and `summary` fields. These are
arXiv descriptive metadata.

arXiv places its descriptive metadata under CC0 1.0. The arXiv Terms of Use state:
"You are free to use descriptive metadata about arXiv e-prints under the terms of
the Creative Commons Universal (CC0 1.0) Public Domain Declaration," and arXiv's
license page states a "Creative Commons CC0 1.0 Universal Public Domain Dedication
will apply to all metadata." Descriptive metadata is defined to include titles and
abstracts. The article full text, which the snapshot does not store, is a separate
matter and stays under whatever license the submitter chose (often the arXiv
perpetual non-exclusive license, which does not grant third-party redistribution).

The stored `license: "arxiv"` tag on these rows is a coarse provenance marker
recorded at fetch time, not the redistribution license of the stored field. The
fetcher tags the source, not the per-row metadata license; the redistribution
license that actually applies to the stored title and abstract is arXiv's CC0 1.0
metadata dedication.

References:
- arXiv API Terms of Use (https://info.arxiv.org/help/api/tou.html).
- arXiv License Information (https://info.arxiv.org/help/license/index.html).

## What the corpus may be reused as
Every stored field across all 1000 rows is descriptive metadata that its source
dedicates to the public domain under CC0 1.0: OpenAlex titles and abstracts under
OpenAlex's CC0, arXiv titles and abstracts under arXiv's CC0 metadata dedication.
The corpus carries no article full text. The snapshot is therefore redistributable
as public-domain-dedicated metadata, which is what publishing this repository does.

## Decision (Phase 6b license review)
Both sources store CC0 descriptive metadata, so the snapshot is kept as committed.
The conditional fallback (strip the arXiv rows to ID plus non-abstract metadata and
re-fetch abstracts at load time) was held in reserve for the case where the stored
arXiv abstracts were not clearly redistributable. That case did not arise: arXiv's
own terms place the stored title and abstract under CC0 1.0. Keeping the snapshot
preserves the offline, network-free `make load` rebuild and the snapshot's role as
the one durable record of the fetched set.

No corpus bytes change in this phase, so the eval artifacts (which key on
`source_id`, not abstract text) and `make eval-gate` are unaffected.
