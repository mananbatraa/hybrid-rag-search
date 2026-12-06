from __future__ import annotations

import math
from pathlib import Path

import pytest

from hybrid_rag.embeddings import HashingEmbedder
from hybrid_rag.eval.dataset import EvalDataset, load_beir
from hybrid_rag.eval.faithfulness import evaluate_faithfulness
from hybrid_rag.eval.metrics import (
    complete_at_k,
    dedupe,
    hit_rate_at_k,
    mrr_at_k,
    multi_passage,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from hybrid_rag.eval.retrieval import (
    EvalConfig,
    EvalResult,
    compare_per_query,
    comparison_markdown,
    evaluate_retrieval,
    multi_passage_queries,
    results_table,
    subset_results,
)
from hybrid_rag.generation.answer import NOT_FOUND, AnswerGenerator
from hybrid_rag.generation.llm import LLMError, LLMResponse
from hybrid_rag.index import Index
from hybrid_rag.ingest.chunking import MarkdownChunker
from hybrid_rag.models import Document
from hybrid_rag.retrieval.hybrid import HybridRetriever, SearchMode
from tests.conftest import HANDBOOK, FakeLLM, ReverseReranker

REL = {"a": 2, "b": 1}


def test_recall_precision_hit() -> None:
    assert recall_at_k(["x", "a", "y", "b"], REL, 2) == 0.5
    assert recall_at_k(["x", "a", "y", "b"], REL, 4) == 1.0
    assert recall_at_k(["a"], {}, 1) == 0.0
    assert precision_at_k(["a", "x"], REL, 2) == 0.5
    assert precision_at_k(["a"], REL, 0) == 0.0
    assert hit_rate_at_k(["x", "b"], REL, 1) == 0.0
    assert hit_rate_at_k(["x", "b"], REL, 2) == 1.0


def test_mrr() -> None:
    assert mrr_at_k(["x", "y", "b"], REL, 10) == pytest.approx(1 / 3)
    assert mrr_at_k(["x", "y", "b"], REL, 2) == 0.0


def test_ndcg_graded() -> None:
    assert ndcg_at_k(["a", "b"], REL, 2) == pytest.approx(1.0)
    ideal = 3 + 1 / math.log2(3)
    assert ndcg_at_k(["b", "a"], REL, 2) == pytest.approx((1 + 3 / math.log2(3)) / ideal)
    assert ndcg_at_k(["x"], REL, 1) == 0.0
    assert ndcg_at_k(["x"], {}, 1) == 0.0


def test_dedupe_keeps_first() -> None:
    assert dedupe(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]


def test_load_bundled_handbook() -> None:
    ds = load_beir(HANDBOOK)
    assert ds.name == "handbook"
    assert len(ds.corpus) >= 30 and len(ds.judged_queries) >= 50
    assert all(rel for rel in ds.qrels.values())
    assert load_beir(HANDBOOK, max_queries=5).judged_queries.keys() == set(sorted(ds.qrels)[:5])


def test_dataset_validates_references(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown documents"):
        EvalDataset("x", [Document("a", "t")], {"q": "?"}, {"q": {"zzz": 1}})
    with pytest.raises(ValueError, match="unknown queries"):
        EvalDataset("x", [Document("a", "t")], {}, {"q": {"a": 1}})


def test_load_beir_skips_header_and_zero_scores(tmp_path: Path) -> None:
    (tmp_path / "qrels").mkdir()
    (tmp_path / "corpus.jsonl").write_text('{"_id": "d1", "title": "T", "text": "hello"}\n{"_id": "d2", "text": "x"}\n')
    (tmp_path / "queries.jsonl").write_text('{"_id": "q1", "text": "hi"}\n{"_id": "q2", "text": "unjudged"}\n')
    (tmp_path / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\td2\t0\n")
    ds = load_beir(tmp_path)
    assert ds.qrels == {"q1": {"d1": 1}}
    assert ds.queries == {"q1": "hi"}


def _small_dataset() -> EvalDataset:
    docs = [
        Document("raft", "# Raft\n\nLeader election uses randomized timeouts and majority votes."),
        Document("bloom", "# Bloom\n\nBloom filters answer set membership with false positives."),
        Document("kafka", "# Kafka\n\nConsumer groups commit offsets per partition."),
    ]
    return EvalDataset(
        "small",
        docs,
        {"q1": "leader election timeouts", "q2": "false positives membership", "q3": "partition offsets"},
        {"q1": {"raft": 2}, "q2": {"bloom": 2}, "q3": {"kafka": 2}},
    )


def test_evaluate_retrieval_and_table() -> None:
    configs = [
        EvalConfig("bm25", mode=SearchMode.BM25),
        EvalConfig("hybrid"),
        EvalConfig("rerank", rerank=True),  # skipped: no reranker
    ]
    results = evaluate_retrieval(_small_dataset(), HashingEmbedder(128), configs, ks=(1, 3))
    assert [r.config.name for r in results] == ["bm25", "hybrid"]
    for r in results:
        assert r.metrics["recall@1"] == 1.0 and r.metrics["mrr@3"] == 1.0
        assert set(r.per_query) == {"q1", "q2", "q3"}
        assert r.latency_ms_p95 >= r.latency_ms_p50 >= 0
    table = results_table(results, ["recall@1", "ndcg@3"])
    assert table.splitlines()[0] == "| Configuration | recall@1 | ndcg@3 | p50 ms | p95 ms |"
    assert "| bm25 | **1.000** | **1.000** |" in table
    assert results_table([]) == "_no results_"


def test_evaluate_retrieval_with_reranker_runs_rerank_rows() -> None:
    results = evaluate_retrieval(
        _small_dataset(), HashingEmbedder(64), [EvalConfig("rr", rerank=True)], ReverseReranker(), ks=(1,)
    )
    assert len(results) == 1 and "recall@1" in results[0].metrics


def test_handbook_hybrid_quality_floor() -> None:
    """Regression guard: the offline pipeline must stay above known-good numbers."""
    ds = load_beir(HANDBOOK)
    results = {r.config.name: r for r in evaluate_retrieval(ds, HashingEmbedder(512), [EvalConfig("rrf")])}
    assert results["rrf"].metrics["recall@10"] >= 0.9
    assert results["rrf"].metrics["ndcg@10"] >= 0.85


class _JudgeLLM(FakeLLM):
    def complete(self, system: str, prompt: str, max_tokens: int = 4096) -> LLMResponse:
        if "unanswerable" in prompt:
            return LLMResponse(NOT_FOUND, "fake", "end_turn")
        if "explode" in prompt:
            raise LLMError("boom")
        return LLMResponse("Claim one [1]. Claim two [2].", "fake", "end_turn")


def test_faithfulness_report() -> None:
    ds = _small_dataset()
    index = Index(MarkdownChunker(), HashingEmbedder(64))
    index.ingest(ds.corpus)
    judge = FakeLLM(
        json_reply={
            "claims": [
                {"claim": "one", "supported": True, "supporting_sources": [1]},
                {"claim": "two", "supported": False, "supporting_sources": []},
            ]
        }
    )
    questions = {"q1": "leader election", "q2": "unanswerable thing", "q3": "explode please"}
    report = evaluate_faithfulness(questions, HybridRetriever(index), AnswerGenerator(_JudgeLLM()), judge, k=3)
    assert report.faithfulness == 0.5
    assert report.citation_precision == 0.5  # cited [1, 2], judge used only [1]
    assert report.answer_rate == 0.5  # q1 answered, q2 declined, q3 errored (excluded)
    assert report.errors == 1
    assert "leader election" in judge.calls[0][1]


def _result(name: str, scores: dict[str, float]) -> EvalResult:
    per_query = {q: {"ndcg@10": v, "hit@1": 1.0} for q, v in scores.items()}
    return EvalResult(EvalConfig(name), {"ndcg@10": sum(scores.values()) / len(scores)}, 1.0, 2.0, per_query)


def test_compare_per_query_wins_losses_ties() -> None:
    base = _result("BM25", {"q1": 0.5, "q2": 1.0, "q3": 0.2, "q4": 0.7})
    cand = _result("Hybrid", {"q1": 0.9, "q2": 0.4, "q3": 0.3, "q4": 0.7})
    cmp = compare_per_query(base, cand)
    assert [d.query_id for d in cmp.wins] == ["q1", "q3"]  # largest swing first
    assert [d.query_id for d in cmp.losses] == ["q2"] and cmp.ties == 1
    assert cmp.losses[0].delta == pytest.approx(-0.6)
    md = comparison_markdown(cmp, {"q1": "first | query", "q2": "x" * 120}, limit=1)
    assert "2 wins, 1 losses, 1 ties" in md
    assert "first \\| query" in md and "q3" not in md  # limit applies
    assert "x" * 87 + "..." in md
    with pytest.raises(ValueError, match="unknown metric"):
        compare_per_query(base, cand, "recall@99")


def test_latency_stats_nearest_rank() -> None:
    from hybrid_rag.eval.latency import LatencyStats

    stats = LatencyStats.of([float(v) for v in range(1, 101)])
    assert (stats.p50_ms, stats.p95_ms, stats.mean_ms) == (50.0, 95.0, 50.5)
    assert LatencyStats.of([7.0]).p95_ms == 7.0
    assert LatencyStats.of([]) == LatencyStats(0.0, 0.0, 0.0)


def test_cache_latency_second_pass_hits_cache() -> None:
    from hybrid_rag.eval.latency import cache_latency

    reranker = ReverseReranker()
    report = cache_latency(_small_dataset(), HashingEmbedder(64), reranker, k=2)
    assert report.queries == 3 and report.misses == 3 and report.hits == 3
    assert len(reranker.calls) == 3  # the warm pass never reaches the reranker
    assert report.warm.p50_ms < report.cold.p50_ms and report.speedup_p50 > 1
    md = report.markdown("Search")
    assert "| cold (cache miss) |" in md and "3 hits / 3 misses" in md


def test_complete_at_k_needs_every_top_grade_unit() -> None:
    rel = {"a": 2, "b": 2, "c": 1}
    assert complete_at_k(["a", "x", "b"], rel, 3) == 1.0  # the grade-1 unit is not required
    assert complete_at_k(["a", "x", "b"], rel, 2) == 0.0
    assert complete_at_k(["c", "a"], rel, 10) == 0.0
    # Single-answer queries: complete@k is hit@k on the best unit.
    assert complete_at_k(["x", "a"], {"a": 2, "c": 1}, 2) == 1.0
    assert complete_at_k(["c"], {"a": 2, "c": 1}, 5) == 0.0
    assert complete_at_k(["a"], {}, 5) == 0.0


def test_multi_passage_detection() -> None:
    assert multi_passage({"a": 2, "b": 2})
    assert multi_passage({"a": 1, "b": 1})
    assert not multi_passage({"a": 2, "b": 1, "c": 1})
    assert not multi_passage({})
    qrels = {"q1": {"a": 2}, "q2": {"a": 2, "b": 2}, "q3": {"a": 2, "b": 1}}
    assert multi_passage_queries(qrels) == ["q2"]


def test_subset_results_average_only_the_chosen_queries() -> None:
    cfg = EvalConfig("x")
    per_query = {"q1": {"recall@10": 1.0, "complete@10": 1.0}, "q2": {"recall@10": 0.5, "complete@10": 0.0}}
    full = EvalResult(cfg, {"recall@10": 0.75, "complete@10": 0.5}, 1.0, 2.0, per_query)
    [sub] = subset_results([full], ["q2", "missing"])
    assert sub.metrics == {"recall@10": 0.5, "complete@10": 0.0}
    assert list(sub.per_query) == ["q2"] and sub.latency_ms_p50 == 1.0
    assert subset_results([full], ["missing"]) == []
    table = results_table([sub], ["complete@10"], latency=False)
    assert table.splitlines()[0] == "| Configuration | complete@10 |"
    assert table.splitlines()[2] == "| x | **0.000** |"
