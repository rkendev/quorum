"""OpenAlex abstract_inverted_index reconstruction unit tests. No DB."""

from quorum.ingest.openalex import reconstruct_abstract


def test_reconstructs_word_order():
    inv = {"Carbon": [0], "taxes": [1], "cut": [2], "emissions": [3]}
    assert reconstruct_abstract(inv) == "Carbon taxes cut emissions"


def test_handles_repeated_words():
    inv = {"the": [0, 2], "more": [1], "better": [3]}
    assert reconstruct_abstract(inv) == "the more the better"


def test_empty_index_returns_empty_string():
    assert reconstruct_abstract({}) == ""
    assert reconstruct_abstract(None) == ""
