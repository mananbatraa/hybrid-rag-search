"""Retrieval evaluation: run every configuration over a labeled dataset.

Retrieval works on chunks while relevance is judged per document (or per section, for
passage-level datasets), so chunk hits are collapsed to a ranking of judged units
(first occurrence wins) before scoring.
"""

from __future__ import annotations

import logging
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from hybrid_rag.embeddings import Embedder
from hybrid_rag.eval.dataset import EvalDataset
from hybrid_rag.eval.metrics import (
    complete_at_k,
    dedupe,
    hit_rate_at_k,
    mrr_at_k,
    multi_passage,
    ndcg_at_k,
    recall_at_k,
)
from hybrid_rag.index import Index
from hybrid_rag.ingest.chunking import make_chunker
from hybrid_rag.retrieval.hybrid import Fusion, HybridRetriever, RetrievalConfig, SearchMode
from hybrid_rag.retrieval.rerank import Reranker
from hybrid_rag.retrieval.routing import Route, route_query

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvalConfig:
    name: str
    mode: SearchMode = SearchMode.HYBRID
    fusion: Fusion = Fusion.RRF
    rerank: bool = False
    adaptive: bool = False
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
    EvalConfig("Hybrid (weighted, adaptive)", fusion=Fusion.WEIGHTED, adaptive=True),
    EvalConfig("Hybrid (RRF, adaptive)", adaptive=True),
    EvalConfig("Hybrid (RRF) + rerank", rerank=True),
)

CHUNKING_CONFIGS: tuple[EvalConfig, ...] = (
    EvalConfig("fixed 160w / 32w overlap", chunker="fixed", chunk_size=160, chunk_overlap=32),
    EvalConfig("fixed 320w / 64w overlap", chunker="fixed", chunk_size=320, chunk_overlap=64),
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
    rerank_top_n: int = 10,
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
                mode=cfg.mode,
                fusion=cfg.fusion,
                rerank=cfg.rerank,
                adaptive=cfg.adaptive,
                candidate_k=candidate_k,
                rerank_top_n=rerank_top_n,
            ),
            reranker,
        )
        per_query: dict[str, dict[str, float]] = {}
        latencies: list[float] = []
        for qid, text in queries.items():
            start = time.perf_counter()
            # Over-fetch chunks so that max_k distinct units survive deduplication.
            hits = retriever.search(text, max_k * 4)
            latencies.append((time.perf_counter() - start) * 1000)
            ranked = dedupe([dataset.passages.unit(h.chunk) for h in hits])
            rel = dataset.qrels[qid]
            m: dict[str, float] = {}
            for k in ks:
                m[f"recall@{k}"] = recall_at_k(ranked, rel, k)
                m[f"ndcg@{k}"] = ndcg_at_k(ranked, rel, k)
                m[f"complete@{k}"] = complete_at_k(ranked, rel, k)
            m[f"mrr@{max_k}"] = mrr_at_k(ranked, rel, max_k)
            m["hit@1"] = hit_rate_at_k(ranked, rel, 1)
            per_query[qid] = m
        metric_names = next(iter(per_query.values())).keys() if per_query else []
        means = {name: statistics.fmean(q[name] for q in per_query.values()) for name in metric_names}
        log.info("%s: %d queries in %.1fs", cfg.name, len(queries), sum(latencies) / 1000)
        results.append(EvalResult(cfg, means, _percentile(latencies, 50), _percentile(latencies, 95), per_query))
    return results


def results_table(results: Sequence[EvalResult], columns: Sequence[str] | None = None, *, latency: bool = True) -> str:
    """Render results as a GitHub-flavoured Markdown table, best value per column in bold."""
    if not results:
        return "_no results_"
    cols = list(columns or ["recall@5", "recall@10", "mrr@10", "ndcg@10", "hit@1"])
    best = {c: max(r.metrics.get(c, 0.0) for r in results) for c in cols}
    extra = 2 if latency else 0
    header = "| Configuration | " + " | ".join(cols) + (" | p50 ms | p95 ms |" if latency else " |")
    sep = "|---|" + "---:|" * (len(cols) + extra)
    rows = []
    for r in results:
        cells = []
        for c in cols:
            v = r.metrics.get(c, 0.0)
            cells.append(f"**{v:.3f}**" if abs(v - best[c]) < 1e-12 else f"{v:.3f}")
        tail = f" | {r.latency_ms_p50:.1f} | {r.latency_ms_p95:.1f} |" if latency else " |"
        rows.append(f"| {r.config.name} | " + " | ".join(cells) + tail)
    return "\n".join([header, sep, *rows])


MULTI_PASSAGE_COLUMNS: tuple[str, ...] = ("recall@5", "recall@10", "complete@5", "complete@10")


def queries_by_route(queries: dict[str, str]) -> dict[str, list[str]]:
    """Query ids grouped by the adaptive router's route (lexical, semantic, balanced)."""
    groups: dict[str, list[str]] = {r.value: [] for r in Route}
    for qid, text in queries.items():
        groups[route_query(text, {}).route.value].append(qid)
    return groups


def route_table(results: Sequence[EvalResult], groups: dict[str, list[str]], metric: str = "ndcg@10") -> str:
    """``metric`` per configuration (rows) and query route (columns), plus the overall mean."""
    names = [g for g, ids in groups.items() if ids]
    if not results or not names:
        return "_no results_"
    table: dict[str, dict[str, float]] = {}
    for r in results:
        row = {}
        for g in names:
            vals = [r.per_query[q][metric] for q in groups[g] if q in r.per_query]
            row[g] = statistics.fmean(vals) if vals else 0.0
        row["all"] = r.metrics.get(metric, 0.0)
        table[r.config.name] = row
    cols = [*names, "all"]
    best = {c: max(row[c] for row in table.values()) for c in cols}
    header = (
        f"| Configuration ({metric}) | "
        + " | ".join(f"{g} ({len(groups[g])})" if g != "all" else "all" for g in cols)
        + " |"
    )
    lines = [header, "|---|" + "---:|" * len(cols)]
    for name, row in table.items():
        cells = [f"**{row[c]:.3f}**" if abs(row[c] - best[c]) < 1e-12 else f"{row[c]:.3f}" for c in cols]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def multi_passage_queries(qrels: dict[str, dict[str, int]]) -> list[str]:
    """Queries whose complete answer needs several units (see :func:`metrics.multi_passage`)."""
    return sorted(q for q, rel in qrels.items() if multi_passage(rel))


def subset_results(results: Sequence[EvalResult], query_ids: Sequence[str]) -> list[EvalResult]:
    """The same results with metrics averaged over ``query_ids`` only (latencies kept)."""
    out = []
    for r in results:
        rows = [r.per_query[q] for q in query_ids if q in r.per_query]
        if not rows:
            continue
        means = {name: statistics.fmean(row[name] for row in rows) for name in rows[0]}
        per_query = {q: r.per_query[q] for q in query_ids if q in r.per_query}
        out.append(EvalResult(r.config, means, r.latency_ms_p50, r.latency_ms_p95, per_query))
    return out


@dataclass(frozen=True)
class QueryDelta:
    query_id: str
    baseline: float
    candidate: float

    @property
    def delta(self) -> float:
        return self.candidate - self.baseline


@dataclass(frozen=True)
class Comparison:
    """Per-query comparison of a candidate configuration against a baseline on one metric."""

    baseline: str
    candidate: str
    metric: str
    wins: list[QueryDelta]
    losses: list[QueryDelta]
    ties: int


def compare_per_query(
    baseline: EvalResult, candidate: EvalResult, metric: str = "ndcg@10", eps: float = 1e-9
) -> Comparison:
    """Which queries ``candidate`` wins and loses against ``baseline`` (largest swings first)."""
    if metric not in next(iter(baseline.per_query.values()), {metric: 0.0}):
        raise ValueError(f"unknown metric {metric!r}")
    wins: list[QueryDelta] = []
    losses: list[QueryDelta] = []
    ties = 0
    for qid in sorted(set(baseline.per_query) & set(candidate.per_query)):
        d = QueryDelta(qid, baseline.per_query[qid][metric], candidate.per_query[qid][metric])
        if d.delta > eps:
            wins.append(d)
        elif d.delta < -eps:
            losses.append(d)
        else:
            ties += 1
    wins.sort(key=lambda d: (-d.delta, d.query_id))
    losses.sort(key=lambda d: (d.delta, d.query_id))
    return Comparison(baseline.config.name, candidate.config.name, metric, wins, losses, ties)


def comparison_markdown(cmp: Comparison, queries: dict[str, str], limit: int = 5) -> str:
    """Win/loss summary plus the largest swings each way, for error analysis."""

    def rows(items: list[QueryDelta]) -> list[str]:
        out = []
        for d in items[:limit]:
            text = queries.get(d.query_id, "").replace("|", "\\|")
            text = text if len(text) <= 90 else text[:87] + "..."
            out.append(f"| {d.query_id} | {text} | {d.baseline:.3f} | {d.candidate:.3f} | {d.delta:+.3f} |")
        return out

    head = f"| query | text | {cmp.baseline} | {cmp.candidate} | delta |"
    sep = "|---|---|---:|---:|---:|"
    lines = [
        f"**{cmp.candidate} vs {cmp.baseline}** ({cmp.metric}): "
        f"{len(cmp.wins)} wins, {len(cmp.losses)} losses, {cmp.ties} ties",
    ]
    if cmp.wins:
        lines += ["", "Largest wins:", "", head, sep, *rows(cmp.wins)]
    if cmp.losses:
        lines += ["", "Largest losses:", "", head, sep, *rows(cmp.losses)]
    return "\n".join(lines)
