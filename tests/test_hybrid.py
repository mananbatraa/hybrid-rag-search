from __future__ import annotations

import pytest

from hybrid_rag.config import Settings
from hybrid_rag.index import Index
from hybrid_rag.retrieval.hybrid import Fusion, HybridRetriever, RetrievalConfig, SearchMode
from tests.conftest import ReverseReranker


def test_hybrid_records_ranks_from_both_retrievers(index: Index) -> None:
    hits = HybridRetriever(index).search("leader AppendEntries RPCs", k=3)
    assert hits[0].chunk.doc_id == "raft"
    assert set(hits[0].ranks) == {"bm25", "dense"}
    assert hits == sorted(hits, key=lambda h: -h.score)


@pytest.mark.parametrize("mode", list(SearchMode))
def test_each_mode_finds_the_obvious_document(index: Index, mode: SearchMode) -> None:
    hits = HybridRetriever(index, RetrievalConfig(mode=mode)).search("bloom filter false positives", k=2)
    assert hits[0].chunk.doc_id == "bloom"
    expected = {"bm25", "dense"} if mode is SearchMode.HYBRID else {mode.value}
    assert set(hits[0].ranks) <= expected


def test_weighted_fusion_mode(index: Index) -> None:
    hits = HybridRetriever(index, RetrievalConfig(fusion=Fusion.WEIGHTED)).search("outbox relay broker", 2)
    assert hits[0].chunk.doc_id == "outbox"
    assert 0 < hits[0].score <= 2.0


def test_k_and_empty_query(index: Index) -> None:
    r = HybridRetriever(index)
    assert r.search("leader", 0) == []
    assert r.search("   ", 5) == []
    assert len(r.search("leader votes broker filter", 2)) == 2
    assert len(r.search("zzzz", 100)) <= index.chunk_count


def test_reranker_reorders_top_n_only(index: Index) -> None:
    reranker = ReverseReranker()
    base = HybridRetriever(index, RetrievalConfig(candidate_k=10)).search("leader votes outbox filter", 10)
    cfg = RetrievalConfig(candidate_k=10, rerank=True, rerank_top_n=3)
    hits = HybridRetriever(index, cfg, reranker).search("leader votes outbox filter", 10)
    assert [h.chunk.id for h in hits[:3]] == [h.chunk.id for h in reversed(base[:3])]
    assert [h.chunk.id for h in hits[3:]] == [h.chunk.id for h in base[3:]]
    assert hits[0].rerank_score == 2.0 and hits[3].rerank_score is None
    assert reranker.calls[0][0] == "leader votes outbox filter"
    assert len(reranker.calls[0][1]) == 3


def test_rerank_without_reranker_raises(index: Index) -> None:
    with pytest.raises(ValueError, match="no reranker"):
        HybridRetriever(index, RetrievalConfig(rerank=True)).search("leader", 3)


def test_with_overrides_ignores_none() -> None:
    cfg = RetrievalConfig().with_overrides(mode=SearchMode.BM25, fusion=None, rerank=None)
    assert cfg.mode is SearchMode.BM25 and cfg.fusion is Fusion.RRF and cfg.rerank is False


def test_hybrid_beats_single_retrievers_on_mixed_queries(index: Index) -> None:
    # 'AppendEntries' is an exact identifier (lexical) while 'probabilistic' only matches bloom.
    r = HybridRetriever(index)
    top = [h.chunk.doc_id for h in r.search("AppendEntries probabilistic", 5)]
    assert {"raft", "bloom"} <= set(top[:3])


def test_default_rerank_top_n_is_ten(monkeypatch: pytest.MonkeyPatch) -> None:
    # The chapters benchmark showed MiniLM on the top 10 matches the top 30 at ~3.5x lower latency.
    monkeypatch.delenv("RAG_RERANK_TOP_N", raising=False)
    assert RetrievalConfig().rerank_top_n == 10
    assert Settings(_env_file=None).rerank_top_n == 10
