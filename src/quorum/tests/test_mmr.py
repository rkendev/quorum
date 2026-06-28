"""No-DB unit tests for marginal MMR.

On a crafted set with a near-duplicate, high lambda keeps the duplicate (pure
relevance) while low lambda drops it for a diverse candidate. Deterministic.
"""

from quorum.retrieval.mmr import mmr_select

# A and B are near-duplicates (cosine ~0.98); C is orthogonal to both.
A = ("A", 0.9, [1.0, 0.0])
B = ("B", 0.8, [0.98, 0.2])
C = ("C", 0.5, [0.0, 1.0])
CANDIDATES = [A, B, C]


def test_high_lambda_keeps_the_near_duplicate():
    # lambda = 1 is pure relevance ranking: A then B (B outranks C on relevance).
    assert mmr_select(CANDIDATES, lambda_=1.0, k_out=2) == ["A", "B"]


def test_low_lambda_drops_the_near_duplicate():
    # lambda = 0.2 weights diversity: after A, the orthogonal C beats near-dup B.
    assert mmr_select(CANDIDATES, lambda_=0.2, k_out=2) == ["A", "C"]


def test_seed_is_most_relevant():
    assert mmr_select(CANDIDATES, lambda_=0.5, k_out=1) == ["A"]


def test_k_out_caps_output_and_is_deterministic():
    first = mmr_select(CANDIDATES, lambda_=0.5, k_out=10)
    assert len(first) == 3  # cannot exceed candidate count
    assert first == mmr_select(CANDIDATES, lambda_=0.5, k_out=10)


def test_empty_input_returns_empty():
    assert mmr_select([], lambda_=0.5, k_out=5) == []
