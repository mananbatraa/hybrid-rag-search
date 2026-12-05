from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hybrid_rag.retrieval.bm25 import BM25Index


def _index() -> BM25Index:
    idx = BM25Index()
    idx.add(
        [
            ("a", "raft leader election with randomized timeouts"),
            ("b", "the leader replicates the log to followers"),
            ("c", "bloom filters have false positives"),
            ("d", "kafka consumer groups commit offsets"),
        ]
    )
    return idx


def test_ranks_matching_documents_first() -> None:
    results = _index().search("raft election", k=3)
    assert results[0][0] == "a"
    assert all(score > 0 for _, score in results)
    assert [r[0] for r in results] == ["a"]  # only 'a' shares a term


def test_rare_terms_weigh_more_than_common_ones() -> None:
    idx = _index()
    assert idx.idf("bloom") > idx.idf("leader")


def test_matches_reference_formula() -> None:
    idx = BM25Index(k1=1.5, b=0.75)
    docs = {"x": "cat cat dog", "y": "dog bird", "z": "fish"}
    idx.add(docs.items())
    n, avg = 3, (3 + 2 + 1) / 3

    def ref(doc_len: int, tf: int, df: int) -> float:
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        return idf * tf * 2.5 / (tf + 1.5 * (1 - 0.75 + 0.75 * doc_len / avg))

    scores = idx.scores("cat dog")
    assert scores["x"] == pytest.approx(ref(3, 2, 1) + ref(3, 1, 2))
    assert scores["y"] == pytest.approx(ref(2, 1, 2))
    assert "z" not in scores


def test_remove_and_readd_replaces() -> None:
    idx = _index()
    idx.remove(["a"])
    assert "a" not in idx and len(idx) == 3
    assert idx.search("raft", 5) == []
    idx.add([("b", "completely different bloom text")])
    assert len(idx) == 3
    assert idx.search("leader", 5) == []  # old text of 'b' is gone
    assert idx.search("bloom", 5)[0][0] in {"b", "c"}


def test_remove_unknown_is_noop() -> None:
    idx = _index()
    idx.remove(["nope"])
    assert len(idx) == 4


def test_empty_index_and_edge_cases() -> None:
    idx = BM25Index()
    assert idx.search("anything") == []
    assert _index().search("raft", 0) == []
    assert _index().search("the of and", 5) == []  # only stopwords


def test_deterministic_tie_break() -> None:
    idx = BM25Index()
    idx.add([("b", "alpha text"), ("a", "alpha text"), ("c", "alpha text")])
    assert [i for i, _ in idx.search("alpha", 3)] == ["a", "b", "c"]


def test_invalid_params() -> None:
    with pytest.raises(ValueError, match="k1"):
        BM25Index(k1=-1)
    with pytest.raises(ValueError, match="b <= 1"):
        BM25Index(b=2)


@settings(max_examples=60, deadline=None)
@given(
    docs=st.dictionaries(
        st.text(alphabet="abcdef", min_size=1, max_size=4),
        st.lists(st.sampled_from(["raft", "log", "bloom", "cache", "queue", "lock"]), max_size=12).map(" ".join),
        max_size=15,
    ),
    query=st.lists(st.sampled_from(["raft", "log", "bloom", "zzz"]), min_size=1, max_size=3).map(" ".join),
)
def test_incremental_equals_bulk_and_remove_restores(docs: dict[str, str], query: str) -> None:
    bulk = BM25Index()
    bulk.add(docs.items())
    incremental = BM25Index()
    for item in docs.items():
        incremental.add([item])
    incremental.add([("extra", "raft log bloom")])
    incremental.remove(["extra"])
    a, b = bulk.scores(query), incremental.scores(query)
    assert a.keys() == b.keys()
    for key in a:
        assert a[key] == pytest.approx(b[key])
    assert incremental.vocabulary_size == bulk.vocabulary_size
