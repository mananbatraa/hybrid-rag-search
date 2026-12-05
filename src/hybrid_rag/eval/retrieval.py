"""Retrieval evaluation: run every configuration over a labeled dataset.

Retrieval works on chunks while relevance is judged per document, so chunk hits are
collapsed to a document ranking (first occurrence wins) before scoring.
"""

from __future__ import annotations

import logging
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from hybrid_rag.embeddings import Embedder
from hybrid_rag.eval.dataset import EvalDataset
from hybrid_rag.eval.metrics import dedupe, hit_rate_at_k, mrr_at_k, ndcg_at_k, recall_at_k
from hybrid_rag.index import Index
from hybrid_rag.ingest.chunking import make_chunker
from hybrid_rag.retrieval.hybrid import Fusion, HybridRetriever, RetrievalConfig, SearchMode
from hybrid_rag.retrieval.rerank import Reranker

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvalConfig:
    name: str
    mode: SearchMode = SearchMode.HYBRID
    fusion: Fusion = Fusion.RRF
    rerank: bool = False
    chunker: str = "markdown"
    chunk_size: int = 160
    chunk_overlap: int = 1


@dataclass
class EvalResult:
    config: EvalConfig
    metrics: dict[str, float]
    latency_ms_p50: float
    latency_ms_p95: float
    per_query: dict[str, dict[str, float]] = field(default_factory=dict)


DEFAULT_CONFIGS: tuple[EvalConfig, ...] = (
    EvalConfig("BM25", mode=SearchMode.BM25),
    EvalConfig("Dense", mode=SearchMode.DENSE),
    EvalConfig("Hybrid (weighted)", fusion=Fusion.WEIGHTED),
    EvalConfig("Hybrid (RRF)"),
    EvalConfig("Hybrid (RRF) + rerank", rerank=True),
)

CHUNKING_CONFIGS: tuple[EvalConfig, ...] = (
    EvalConfig("fixed 160w / 32w overlap", chunker="fixed", chunk_size=160, chunk_overlap=32),
    EvalConfig("sentence 160w", chunker="sentence", chunk_size=160),
    EvalConfig("markdown 160w", chunker="markdown", chunk_size=160),
    EvalConfig("markdown 80w", chunker="markdown", chunk_size=80),
    EvalConfig("markdown 320w", chunker="markdown", chunk_size=320),
)


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1]


def evaluate_retrieval(
    dataset: EvalDataset,
    embedder: Embedder,
    configs: Sequence[EvalConfig] = DEFAULT_CONFIGS,
    reranker: Reranker | None = None,
    *,
    ks: Sequence[int] = (1, 3, 5, 10),
    candidate_k: int = 50,
    rerank_top_n: int = 30,
) -> list[EvalResult]:
    indexes: dict[tuple[str, int, int], Index] = {}
    results: list[EvalResult] = []
    max_k = max(ks)
    queries = dataset.judged_queries
    for cfg in configs:
        if cfg.rerank and reranker is None:
            continue  # rerank rows are skipped when no reranker is available
        key = (cfg.chunker, cfg.chunk_size, cfg.chunk_overlap)
        if key not in indexes:
            index = Index(make_chunker(cfg.chunker, cfg.chunk_size, cfg.chunk_overlap), embedder)
            started = time.perf_counter()
            index.ingest(dataset.corpus)
            log.info(
                "indexed %d chunks (%s/%d) in %.1fs",
                index.chunk_count,
                cfg.chunker,
                cfg.chunk_size,
                time.perf_counter() - started,
            )
            indexes[key] = index
        retriever = HybridRetriever(
            indexes[key],
            RetrievalConfig(
                mode=cfg.mode, fusion=cfg.fusion, rerank=cfg.rerank, candidate_k=candidate_k, rerank_top_n=rerank_top_n
            ),
            reranker,
        )
        per_query: dict[str, dict[str, float]] = {}
        latencies: list[float] = []
        for qid, text in queries.items():
            start = time.perf_counter()
            # Over-fetch chunks so that max_k distinct documents survive deduplication.
            hits = retriever.search(text, max_k * 4)
            latencies.append((time.perf_counter() - start) * 1000)
            ranked = dedupe([h.chunk.doc_id for h in hits])
            rel = dataset.qrels[qid]
            m: dict[str, float] = {}
            for k in ks:
                m[f"recall@{k}"] = recall_at_k(ranked, rel, k)
                m[f"ndcg@{k}"] = ndcg_at_k(ranked, rel, k)
            m[f"mrr@{max_k}"] = mrr_at_k(ranked, rel, max_k)
            m["hit@1"] = hit_rate_at_k(ranked, rel, 1)
            per_query[qid] = m
        metric_names = next(iter(per_query.values())).keys() if per_query else []
        means = {name: statistics.fmean(q[name] for q in per_query.values()) for name in metric_names}
        log.info("%s: %d queries in %.1fs", cfg.name, len(queries), sum(latencies) / 1000)
        results.append(EvalResult(cfg, means, _percentile(latencies, 50), _percentile(latencies, 95), per_query))
    return results


def results_table(results: Sequence[EvalResult], columns: Sequence[str] | None = None) -> str:
    """Render results as a GitHub-flavoured Markdown table, best value per column in bold."""
    if not results:
        return "_no results_"
    cols = list(columns or ["recall@5", "recall@10", "mrr@10", "ndcg@10", "hit@1"])
    best = {c: max(r.metrics.get(c, 0.0) for r in results) for c in cols}
    header = "| Configuration | " + " | ".join(cols) + " | p50 ms | p95 ms |"
    sep = "|---|" + "---:|" * (len(cols) + 2)
    rows = []
    for r in results:
        cells = []
        for c in cols:
            v = r.metrics.get(c, 0.0)
            cells.append(f"**{v:.3f}**" if abs(v - best[c]) < 1e-12 else f"{v:.3f}")
        rows.append(
            f"| {r.config.name} | " + " | ".join(cells) + f" | {r.latency_ms_p50:.1f} | {r.latency_ms_p95:.1f} |"
        )
    return "\n".join([header, sep, *rows])
