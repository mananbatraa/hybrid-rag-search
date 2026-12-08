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


# -- top-k pruning (MaxScore) -------------------------------------------------------

_VOCAB = ["raft", "log", "bloom", "cache", "queue", "lock", "the", "node", "leader", "fsync"]


@settings(max_examples=150, deadline=None)
@given(
    docs=st.lists(st.lists(st.sampled_from(_VOCAB), min_size=1, max_size=30).map(" ".join), min_size=1, max_size=60),
    query=st.lists(st.sampled_from([*_VOCAB, "zzz"]), min_size=1, max_size=6).map(" ".join),
    k=st.integers(min_value=1, max_value=12),
    keep=st.integers(min_value=1, max_value=4),
)
def test_pruned_search_equals_exhaustive(docs: list[str], query: str, k: int, keep: int) -> None:
    idx = BM25Index()
    idx.add((f"d{i:02d}", text) for i, text in enumerate(docs))

    def allow(item_id: str) -> bool:
        return int(item_id[1:]) % keep == 0

    assert idx.search(query, k) == idx.search(query, k, prune=False)
    assert idx.search(query, k, allow) == idx.search(query, k, allow, prune=False)


def test_pruned_scores_are_bit_identical_to_exhaustive_scores() -> None:
    idx = _index()
    idx.add([("e", "leader leader election log raft raft raft"), ("f", "log log log followers")])
    exhaustive = idx.scores("raft leader log election")
    for item_id, score in idx.search("raft leader log election", 2):
        assert score == exhaustive[item_id]  # same summation order, not just approx


def _skewed_index(n: int = 400) -> BM25Index:
    """One rare, decisive term and one term in every document."""
    idx = BM25Index()
    idx.add((f"d{i:03d}", "common filler words here" + (" fsync fsync" if i < 5 else "")) for i in range(n))
    return idx


def test_pruning_skips_postings_of_common_terms() -> None:
    idx = _skewed_index()
    calls: list[str] = []

    def allow(item_id: str) -> bool:
        calls.append(item_id)
        return True

    assert idx.search("fsync common", 3, allow) == idx.search("fsync common", 3, prune=False)
    # Only the five 'fsync' documents were ever admitted; the 400-long 'common' posting list
    # just topped up their scores. Exhaustive scoring would consult the filter 400 times.
    assert len(calls) == 5


def test_bounds_are_invalidated_by_writes() -> None:
    idx = BM25Index()
    idx.add((f"f{i:02d}", "filler words only") for i in range(90))
    idx.add((f"a{i}", "alpha one two three") for i in range(3))
    idx.add((f"b{i}", "beta one two three") for i in range(4))
    # 'alpha' is rarer, so it is scored first; the 'beta' bound is then too small for a
    # 'beta' document to catch up and they are skipped.
    assert idx.search("alpha beta", 1)[0][0] == "a0"
    # A document that repeats 'beta' raises its bound above the alpha documents' scores.
    # A stale cached bound would prune it away and still answer 'a0'.
    idx.add([("b9", "beta beta beta beta beta beta")])
    assert idx.search("alpha beta", 1) == idx.search("alpha beta", 1, prune=False)
    assert idx.search("alpha beta", 1)[0][0] == "b9"
    idx.remove(["b9"])
    assert idx.search("alpha beta", 1)[0][0] == "a0"


def test_bounds_are_invalidated_by_removals() -> None:
    # Removing the two short documents raises the average length, which raises every
    # tf-saturation factor; a bound cached before the removal would prune 'b1' (found by
    # a random search against a variant that kept its bounds across removals).
    idx = BM25Index()
    idx.add(
        [
            ("f0", "x"),
            ("f1", "x"),
            ("a0", "alpha x x x x"),
            ("a1", "alpha x x x x x x"),
            ("a2", "alpha alpha x x x x x x"),
            ("b0", "beta x x x"),
            ("b1", "beta beta x x x x x"),
            ("b2", "beta beta x x x x x x"),
        ]
    )
    idx.search("alpha beta", 1)
    idx.remove(["f0", "f1"])
    assert idx.search("alpha beta", 1) == idx.search("alpha beta", 1, prune=False)


def test_filter_that_rejects_everything_returns_nothing() -> None:
    assert _skewed_index().search("fsync common", 3, lambda _: False) == []


@settings(max_examples=150, deadline=None)
@given(
    initial=st.lists(st.lists(st.sampled_from(_VOCAB), min_size=1, max_size=20).map(" ".join), max_size=30),
    writes=st.lists(
        st.tuples(
            st.booleans(),
            st.integers(min_value=0, max_value=40),
            st.lists(st.sampled_from(_VOCAB), min_size=1, max_size=20).map(" ".join),
        ),
        min_size=1,
        max_size=8,
    ),
    queries=st.lists(st.lists(st.sampled_from(_VOCAB), min_size=1, max_size=4).map(" ".join), min_size=1, max_size=3),
    k=st.integers(min_value=1, max_value=5),
)
def test_pruned_search_stays_exact_across_writes(
    initial: list[str], writes: list[tuple[bool, int, str]], queries: list[str], k: int
) -> None:
    """Cached term bounds must never survive a write that changes them."""
    idx = BM25Index()
    idx.add((f"d{i}", text) for i, text in enumerate(initial))
    for is_add, n, text in writes:
        for q in queries:  # warm the bounds before every write
            assert idx.search(q, k) == idx.search(q, k, prune=False)
        if is_add:
            idx.add([(f"d{n}", text)])
        else:
            idx.remove([f"d{n}"])
    for q in queries:
        assert idx.search(q, k) == idx.search(q, k, prune=False)
