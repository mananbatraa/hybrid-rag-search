"""Hybrid retrieval: BM25 + dense candidates, fused with RRF, optionally reranked."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Hashable
from dataclasses import dataclass, field, replace
from enum import StrEnum

from hybrid_rag.index import Index
from hybrid_rag.models import SearchHit
from hybrid_rag.retrieval.filters import MetadataFilter
from hybrid_rag.retrieval.fusion import reciprocal_rank_fusion, weighted_score_fusion
from hybrid_rag.retrieval.rerank import Reranker
from hybrid_rag.retrieval.routing import QueryRoute, route_query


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
    rerank_top_n: int = 10
    """How many fused candidates the cross-encoder rescores (it is the expensive stage)."""
    adaptive: bool = False
    """Tilt the fusion weights per query (see :mod:`hybrid_rag.retrieval.routing`)."""
    adaptive_boost: float = 2.0
    """Multiplier the router applies to the favoured retriever's weight."""

    def __post_init__(self) -> None:
        if self.adaptive_boost < 1:
            raise ValueError("adaptive_boost must be >= 1")

    def with_overrides(self, **kwargs: object) -> RetrievalConfig:
        return replace(self, **{k: v for k, v in kwargs.items() if v is not None})  # type: ignore[arg-type]

    def cache_key(self) -> tuple[Hashable, ...]:
        return (
            self.mode,
            self.fusion,
            self.rrf_k,
            self.candidate_k,
            tuple(sorted(self.weights.items())),
            self.rerank,
            self.rerank_top_n,
            self.adaptive,
            self.adaptive_boost if self.adaptive else None,
        )


class SearchCache:
    """Thread-safe LRU of search results.

    Keys include the index generation, so any ingest or delete makes every earlier
    entry unreachable (they age out of the LRU) instead of serving stale hits.
    Results are copied on the way in and out because :class:`SearchHit` is mutable.
    """

    def __init__(self, maxsize: int = 256) -> None:
        if maxsize < 0:
            raise ValueError("maxsize must be >= 0")
        self.maxsize = maxsize
        self.hits = 0
        self.misses = 0
        self._data: OrderedDict[Hashable, list[SearchHit]] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._data)

    @staticmethod
    def _copy(hits: list[SearchHit]) -> list[SearchHit]:
        return [replace(h, ranks=dict(h.ranks)) for h in hits]

    def get(self, key: Hashable) -> list[SearchHit] | None:
        with self._lock:
            found = self._data.get(key)
            if found is None:
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return self._copy(found)

    def put(self, key: Hashable, hits: list[SearchHit]) -> None:
        if self.maxsize == 0:
            return
        with self._lock:
            self._data[key] = self._copy(hits)
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


class HybridRetriever:
    def __init__(
        self,
        index: Index,
        config: RetrievalConfig | None = None,
        reranker: Reranker | None = None,
        cache: SearchCache | None = None,
    ) -> None:
        self.index = index
        self.config = config or RetrievalConfig()
        self.reranker = reranker
        self.cache = cache

    def search(
        self,
        query: str,
        k: int = 10,
        config: RetrievalConfig | None = None,
        flt: MetadataFilter | None = None,
    ) -> list[SearchHit]:
        """Top-``k`` hits for ``query``; ``flt`` restricts every retriever to matching chunks."""
        cfg = config or self.config
        if k <= 0 or not query.strip():
            return []
        if cfg.rerank and self.reranker is None:
            raise ValueError("reranking requested but no reranker is configured")
        if flt is not None and flt.doc_ids is not None and not flt.doc_ids:
            return []
        key = (self.index.generation, query, k, cfg.cache_key(), flt)
        if self.cache is not None:
            cached = self.cache.get(key)
            if cached is not None:
                return cached
        hits = self._search(query, k, cfg, flt)
        if self.cache is not None:
            self.cache.put(key, hits)
        return hits

    def route(self, query: str, config: RetrievalConfig | None = None) -> QueryRoute | None:
        """How an adaptive hybrid search would weight ``query``; ``None`` when routing is off."""
        cfg = config or self.config
        if cfg.mode is not SearchMode.HYBRID or not cfg.adaptive:
            return None
        return route_query(query, cfg.weights, cfg.adaptive_boost)

    def _search(self, query: str, k: int, cfg: RetrievalConfig, flt: MetadataFilter | None) -> list[SearchHit]:
        depth = max(cfg.candidate_k, k)
        lists: dict[str, list[tuple[str, float]]] = {}
        if cfg.mode in (SearchMode.BM25, SearchMode.HYBRID):
            allow = self.index.chunk_filter(flt) if flt is not None else None
            lists["bm25"] = self.index.bm25.search(query, depth, allow)
        if cfg.mode in (SearchMode.DENSE, SearchMode.HYBRID):
            lists["dense"] = self.index.vectors.search(self.index.embedder.embed_query(query), depth, flt)

        ranks = {name: {cid: r for r, (cid, _) in enumerate(res, 1)} for name, res in lists.items()}
        if cfg.mode is SearchMode.HYBRID:
            routed = self.route(query, cfg)
            weights = routed.weights if routed is not None else cfg.weights
            if cfg.fusion is Fusion.RRF:
                fused = reciprocal_rank_fusion(
                    {n: [cid for cid, _ in res] for n, res in lists.items()}, k=cfg.rrf_k, weights=weights
                )
            else:
                fused = weighted_score_fusion(lists, weights=weights)
        else:
            fused = next(iter(lists.values()))

        hits: list[SearchHit] = []
        for cid, score in fused:
            chunk = self.index.get(cid)
            if chunk is None:  # deleted between stages
                continue
            # A store can still hold an older copy of a document's metadata (a concurrent write, or
            # a crash before its update), so check the filter against the text being returned.
            if flt is not None and not flt.matches(chunk.doc_id, chunk.metadata):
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
