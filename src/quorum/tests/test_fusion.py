"""No-DB unit tests for Reciprocal Rank Fusion.

The RRF math on two synthetic ranked lists is exact and deterministic, and ties
break by id so the order is stable across machines.
"""

from quorum.retrieval.fusion import reciprocal_rank_fusion


def test_rrf_scores_and_order_are_exact():
    list1 = ["a", "b", "c"]
    list2 = ["c", "a", "d"]
    fused = reciprocal_rank_fusion([list1, list2], k=60)

    scores = dict(fused)
    assert scores["a"] == 1 / 61 + 1 / 62
    assert scores["c"] == 1 / 61 + 1 / 63
    assert scores["b"] == 1 / 62
    assert scores["d"] == 1 / 63

    # a (in both, high) > c (in both, lower) > b > d.
    assert [item_id for item_id, _ in fused] == ["a", "c", "b", "d"]


def test_rrf_ties_break_by_id():
    # x and y each appear once at rank 1, so identical scores; x sorts first.
    fused = reciprocal_rank_fusion([["x"], ["y"]], k=60)
    assert [item_id for item_id, _ in fused] == ["x", "y"]
    assert fused[0][1] == fused[1][1] == 1 / 61


def test_rrf_is_deterministic():
    lists = [["a", "b", "c", "d"], ["d", "c", "b", "a"]]
    assert reciprocal_rank_fusion(lists) == reciprocal_rank_fusion(lists)


def test_rrf_rejects_mismatched_weights():
    import pytest

    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0])
