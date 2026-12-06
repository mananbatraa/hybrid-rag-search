"""Cold versus warm search latency: what the result cache buys per query.

Every judged query is searched once against an empty cache (cold: lexical + dense
retrieval, fusion and, if enabled, cross-encoder reranking) and then again (warm: a
cache hit). The index is built once up front, so neither number includes ingestion.
"""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass

from hybrid_rag.embeddings import Embedder
from hybrid_rag.eval.dataset import EvalDataset
from hybrid_rag.index import Index
from hybrid_rag.ingest.chunking import make_chunker
from hybrid_rag.retrieval.hybrid import HybridRetriever, RetrievalConfig, SearchCache
from hybrid_rag.retrieval.rerank import Reranker


@dataclass(frozen=True)
class LatencyStats:
    p50_ms: float
    p95_ms: float
    mean_ms: float

    @classmethod
    def of(cls, samples_ms: Sequence[float]) -> LatencyStats:
        if not samples_ms:
            return cls(0.0, 0.0, 0.0)
        ordered = sorted(samples_ms)

        def pct(q: float) -> float:
            # Nearest-rank percentile: always an observed sample.
            return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]

        return cls(pct(50), pct(95), statistics.fmean(ordered))


@dataclass(frozen=True)
class CacheLatencyReport:
    queries: int
    cold: LatencyStats
    warm: LatencyStats
    hits: int
    misses: int

    @property
    def speedup_p50(self) -> float:
        return self.cold.p50_ms / self.warm.p50_ms if self.warm.p50_ms > 0 else float("inf")

    def markdown(self, label: str) -> str:
        return "\n".join(
            [
                f"| {label} | p50 ms | p95 ms | mean ms |",
                "|---|---:|---:|---:|",
                f"| cold (cache miss) | {self.cold.p50_ms:.2f} | {self.cold.p95_ms:.2f} | {self.cold.mean_ms:.2f} |",
                f"| warm (cache hit) | {self.warm.p50_ms:.3f} | {self.warm.p95_ms:.3f} | {self.warm.mean_ms:.3f} |",
                "",
                f"{self.queries} queries, {self.hits} hits / {self.misses} misses, "
                f"p50 speed-up {self.speedup_p50:,.0f}x",
            ]
        )


def cache_latency(
    dataset: EvalDataset,
    embedder: Embedder,
    reranker: Reranker | None = None,
    *,
    k: int = 10,
    config: RetrievalConfig | None = None,
) -> CacheLatencyReport:
    index = Index(make_chunker("markdown", 160, 1), embedder)
    index.ingest(dataset.corpus)
    cache = SearchCache(maxsize=max(1, len(dataset.judged_queries)))
    cfg = config or RetrievalConfig(rerank=reranker is not None)
    retriever = HybridRetriever(index, cfg, reranker, cache)
    cold: list[float] = []
    warm: list[float] = []
    for samples in (cold, warm):
        for text in dataset.judged_queries.values():
            start = time.perf_counter()
            retriever.search(text, k)
            samples.append((time.perf_counter() - start) * 1000)
    return CacheLatencyReport(len(cold), LatencyStats.of(cold), LatencyStats.of(warm), cache.hits, cache.misses)
