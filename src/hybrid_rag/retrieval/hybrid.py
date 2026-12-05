"""Hybrid retrieval: BM25 + dense candidates, fused with RRF, optionally reranked."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum

from hybrid_rag.index import Index
from hybrid_rag.models import SearchHit
from hybrid_rag.retrieval.fusion import reciprocal_rank_fusion, weighted_score_fusion
from hybrid_rag.retrieval.rerank import Reranker


class SearchMode(StrEnum):
    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"


class Fusion(StrEnum):
    RRF = "rrf"
    WEIGHTED = "weighted"


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    mode: SearchMode = SearchMode.HYBRID
    fusion: Fusion = Fusion.RRF
    rrf_k: int = 60
    candidate_k: int = 50
    """How many candidates each first-stage retriever contributes."""
    weights: dict[str, float] = field(default_factory=lambda: {"bm25": 1.0, "dense": 1.0})
    rerank: bool = False
    rerank_top_n: int = 30
    """How many fused candidates the cross-encoder rescores (it is the expensive stage)."""

    def with_overrides(self, **kwargs: object) -> RetrievalConfig:
        return replace(self, **{k: v for k, v in kwargs.items() if v is not None})  # type: ignore[arg-type]


class HybridRetriever:
    def __init__(self, index: Index, config: RetrievalConfig | None = None, reranker: Reranker | None = None) -> None:
        self.index = index
        self.config = config or RetrievalConfig()
        self.reranker = reranker

    def search(self, query: str, k: int = 10, config: RetrievalConfig | None = None) -> list[SearchHit]:
        cfg = config or self.config
        if k <= 0 or not query.strip():
            return []
        if cfg.rerank and self.reranker is None:
            raise ValueError("reranking requested but no reranker is configured")
        depth = max(cfg.candidate_k, k)

        lists: dict[str, list[tuple[str, float]]] = {}
        if cfg.mode in (SearchMode.BM25, SearchMode.HYBRID):
            lists["bm25"] = self.index.bm25.search(query, depth)
        if cfg.mode in (SearchMode.DENSE, SearchMode.HYBRID):
            lists["dense"] = self.index.vectors.search(self.index.embedder.embed_query(query), depth)

        ranks = {name: {cid: r for r, (cid, _) in enumerate(res, 1)} for name, res in lists.items()}
        if cfg.mode is SearchMode.HYBRID:
            if cfg.fusion is Fusion.RRF:
                fused = reciprocal_rank_fusion(
                    {n: [cid for cid, _ in res] for n, res in lists.items()}, k=cfg.rrf_k, weights=cfg.weights
                )
            else:
                fused = weighted_score_fusion(lists, weights=cfg.weights)
        else:
            fused = next(iter(lists.values()))

        hits: list[SearchHit] = []
        for cid, score in fused:
            chunk = self.index.get(cid)
            if chunk is None:  # deleted between stages
                continue
            hits.append(SearchHit(chunk=chunk, score=score, ranks={n: r[cid] for n, r in ranks.items() if cid in r}))

        if cfg.rerank and self.reranker is not None and hits:
            head, tail = hits[: cfg.rerank_top_n], hits[cfg.rerank_top_n :]
            scores = self.reranker.score(query, [h.chunk.indexed_text for h in head])
            for hit, s in zip(head, scores, strict=True):
                hit.rerank_score = s
            head.sort(key=lambda h: (-(h.rerank_score or 0.0), -h.score, h.chunk.id))
            hits = head + tail
        return hits[:k]
