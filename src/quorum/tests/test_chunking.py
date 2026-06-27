"""Deterministic chunking unit tests. No DB."""

from quorum.ingest.chunking import (
    OVERLAP_RATIO,
    TARGET_TOKENS,
    approx_tokens,
    chunk_document,
    chunk_id,
)

# A short abstract: a handful of sentences, well under the token target.
ABSTRACT = (
    "Carbon pricing reduces emissions in several studies. "
    "The effect size depends on the policy design. "
    "Critics argue the measured decline is small."
)


def _long_text(n_sentences: int) -> str:
    # Each sentence is ~30 words, so many sentences exceed the token target.
    sentence = " ".join(["word"] * 29) + " end."
    return " ".join(f"S{i} {sentence}" for i in range(n_sentences))


def test_abstract_is_single_chunk():
    chunks = chunk_document(42, ABSTRACT)
    assert len(chunks) == 1
    assert chunks[0].ordinal == 0
    assert chunks[0].token_count == approx_tokens(chunks[0].text)


def test_chunk_ids_are_deterministic():
    a = chunk_document(7, ABSTRACT)
    b = chunk_document(7, ABSTRACT)
    assert [c.id for c in a] == [c.id for c in b]
    assert [c.text for c in a] == [c.text for c in b]
    # Ids match the documented sha1(document_id:ordinal) scheme.
    assert a[0].id == chunk_id(7, 0)


def test_chunk_id_depends_on_document_id():
    assert chunk_id(1, 0) != chunk_id(2, 0)


def test_long_text_splits_into_multiple_chunks_with_overlap():
    text = _long_text(40)
    chunks = chunk_document(99, text)
    assert len(chunks) >= 2
    # No chunk wildly exceeds the target (a single sentence is far below it).
    for c in chunks:
        assert c.token_count <= TARGET_TOKENS * 1.2
    # Overlap: the start of chunk n+1 repeats trailing sentences of chunk n.
    first_sentences = set(chunks[0].text.split(". "))
    second_sentences = set(chunks[1].text.split(". "))
    assert first_sentences & second_sentences, "expected sentence overlap between chunks"


def test_overlap_ratio_is_a_fraction():
    assert 0 < OVERLAP_RATIO < 1


def test_empty_text_yields_no_chunks():
    assert chunk_document(1, "") == []
    assert chunk_document(1, "   ") == []
