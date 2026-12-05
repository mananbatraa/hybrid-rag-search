from __future__ import annotations

import pytest

from hybrid_rag.index import Index
from hybrid_rag.models import Document
from hybrid_rag.retrieval.filters import MetadataFilter
from hybrid_rag.retrieval.hybrid import HybridRetriever, RetrievalConfig, SearchCache, SearchMode
from tests.conftest import ReverseReranker


def _retriever(index: Index, size: int = 8) -> HybridRetriever:
    return HybridRetriever(index, cache=SearchCache(size))


def test_repeat_query_is_served_from_cache(index: Index) -> None:
    r = _retriever(index)
    assert r.cache is not None
    first = r.search("leader votes", 3)
    second = r.search("leader votes", 3)
    assert [h.chunk.id for h in first] == [h.chunk.id for h in second]
    assert (r.cache.hits, r.cache.misses) == (1, 1)


def test_key_includes_k_config_and_filter(index: Index) -> None:
    r = _retriever(index)
    assert r.cache is not None
    r.search("raft", 3)
    r.search("raft", 2)
    r.search("raft", 3, RetrievalConfig(mode=SearchMode.BM25))
    r.search("raft", 3, flt=MetadataFilter(doc_ids=frozenset({"raft"})))
    r.search("raft", 3, RetrievalConfig(weights={"bm25": 2.0, "dense": 1.0}))
    assert (r.cache.hits, r.cache.misses) == (0, 5)
    r.search("raft", 3, flt=MetadataFilter(doc_ids=frozenset({"raft"})))
    assert r.cache.hits == 1


def test_writes_invalidate(index: Index) -> None:
    r = _retriever(index)
    before = r.search("bloom filter", 5)
    assert "late" not in {h.chunk.doc_id for h in before}
    index.ingest([Document("late", "# Bloom\n\nA bloom filter bloom filter bloom filter.")])
    after = r.search("bloom filter", 5)
    assert after[0].chunk.doc_id == "late"
    index.delete(["late"])
    assert "late" not in {h.chunk.doc_id for h in r.search("bloom filter", 5)}


def test_cached_results_are_copies(index: Index) -> None:
    r = _retriever(index)
    first = r.search("raft", 2)
    first[0].ranks["bm25"] = 999
    first[0].score = -1.0
    again = r.search("raft", 2)
    assert again[0].ranks.get("bm25") != 999 and again[0].score != -1.0


def test_lru_eviction() -> None:
    cache = SearchCache(2)
    cache.put("a", [])
    cache.put("b", [])
    assert cache.get("a") == []  # touch a, so b is least recently used
    cache.put("c", [])
    assert cache.get("b") is None and cache.get("a") == [] and cache.get("c") == []
    assert len(cache) == 2
    cache.clear()
    assert len(cache) == 0


def test_zero_size_cache_stores_nothing() -> None:
    cache = SearchCache(0)
    cache.put("a", [])
    assert cache.get("a") is None and len(cache) == 0
    with pytest.raises(ValueError, match="maxsize"):
        SearchCache(-1)


def test_rerank_results_cached(index: Index) -> None:
    reranker = ReverseReranker()
    r = HybridRetriever(index, RetrievalConfig(rerank=True), reranker, SearchCache(4))
    a = r.search("raft leader", 3)
    b = r.search("raft leader", 3)
    assert len(reranker.calls) == 1  # the expensive stage ran once
    assert [h.rerank_score for h in a] == [h.rerank_score for h in b]
