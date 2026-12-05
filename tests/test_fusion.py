from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from hybrid_rag.retrieval.fusion import reciprocal_rank_fusion, weighted_score_fusion


def test_rrf_scores_match_formula() -> None:
    fused = dict(reciprocal_rank_fusion({"bm25": ["a", "b", "c"], "dense": ["b", "d"]}, k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 63)
    assert fused["d"] == pytest.approx(1 / 62)


def test_rrf_rewards_agreement() -> None:
    ranked = [i for i, _ in reciprocal_rank_fusion({"x": ["a", "b"], "y": ["b", "a"], "z": ["c", "b"]})]
    assert ranked[0] == "b"


def test_rrf_weights_and_zero_weight() -> None:
    lists = {"bm25": ["a"], "dense": ["b"]}
    assert reciprocal_rank_fusion(lists, weights={"bm25": 2.0})[0][0] == "a"
    only_dense = reciprocal_rank_fusion(lists, weights={"bm25": 0.0})
    assert [i for i, _ in only_dense] == ["b"]
    assert only_dense[0][1] == pytest.approx(1 / 61)


def test_rrf_duplicate_in_one_list_counts_once() -> None:
    fused = dict(reciprocal_rank_fusion({"x": ["a", "a", "b"]}, k=0))
    assert fused == {"a": 1.0, "b": pytest.approx(1 / 3)}


def test_rrf_tie_break_prefers_best_single_rank() -> None:
    # 'a' is #1 in one list and #3 in the other; 'b' is #2 in both - choose k so scores tie exactly
    fused = reciprocal_rank_fusion({"x": ["a", "b", "c"], "y": ["c", "b", "a"]}, k=0)
    scores = dict(fused)
    assert scores["a"] == pytest.approx(scores["c"])
    assert [i for i, _ in fused][:2] == ["a", "c"]


def test_rrf_negative_k() -> None:
    with pytest.raises(ValueError, match="k must be"):
        reciprocal_rank_fusion({"x": ["a"]}, k=-1)


def test_weighted_score_fusion_normalises() -> None:
    fused = dict(weighted_score_fusion({"bm25": [("a", 30.0), ("b", 10.0)], "dense": [("b", 0.9), ("c", 0.1)]}))
    assert fused["a"] == pytest.approx(1.0)
    assert fused["b"] == pytest.approx(1.0)
    assert fused["c"] == pytest.approx(0.0)


def test_weighted_score_fusion_constant_scores_and_empty() -> None:
    assert dict(weighted_score_fusion({"x": [("a", 3.0), ("b", 3.0)], "y": []})) == {"a": 1.0, "b": 1.0}


@given(
    st.dictionaries(
        st.sampled_from(["bm25", "dense", "sparse"]),
        st.lists(st.text(alphabet="abcdefgh", min_size=1, max_size=2), max_size=20),
    )
)
def test_rrf_properties(lists: dict[str, list[str]]) -> None:
    fused = reciprocal_rank_fusion(lists)
    ids = [i for i, _ in fused]
    assert len(ids) == len(set(ids)) == len({x for v in lists.values() for x in v})
    scores = [s for _, s in fused]
    assert scores == sorted(scores, reverse=True)
    assert all(0 < s <= len(lists) / 61 + 1e-12 for s in scores)
