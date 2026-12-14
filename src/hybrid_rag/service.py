"""Wires settings into an index, retriever and answer generator."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass

from hybrid_rag.config import Settings
from hybrid_rag.embeddings import make_embedder
from hybrid_rag.generation.answer import Answer, AnswerEvent, AnswerGenerator
from hybrid_rag.generation.llm import ClaudeLLM
from hybrid_rag.index import Index
from hybrid_rag.ingest.chunking import make_chunker
from hybrid_rag.models import SearchHit
from hybrid_rag.retrieval.filters import MetadataFilter
from hybrid_rag.retrieval.hybrid import Fusion, HybridRetriever, RetrievalConfig, SearchCache
from hybrid_rag.retrieval.rerank import CrossEncoderReranker, Reranker
from hybrid_rag.store.base import VectorStore
from hybrid_rag.store.memory import InMemoryVectorStore
from hybrid_rag.store.qdrant import QdrantVectorStore

log = logging.getLogger(__name__)


@dataclass
class RagService:
    settings: Settings
    index: Index
    retriever: HybridRetriever
    generator: AnswerGenerator | None

    def search(
        self, query: str, k: int, config: RetrievalConfig | None = None, flt: MetadataFilter | None = None
    ) -> list[SearchHit]:
        return self.retriever.search(query, k, config, flt)

    def _generator(self) -> AnswerGenerator:
        if self.generator is None:
            raise RuntimeError("answer generation is not configured (set ANTHROPIC_API_KEY)")
        return self.generator

    def answer(
        self,
        question: str,
        k: int | None = None,
        config: RetrievalConfig | None = None,
        flt: MetadataFilter | None = None,
    ) -> Answer:
        generator = self._generator()
        hits = self.retriever.search(question, k or self.settings.answer_context_chunks, config, flt)
        return generator.answer(question, hits)

    def stream_answer(
        self,
        question: str,
        k: int | None = None,
        config: RetrievalConfig | None = None,
        flt: MetadataFilter | None = None,
    ) -> Iterator[AnswerEvent]:
        generator = self._generator()
        hits = self.retriever.search(question, k or self.settings.answer_context_chunks, config, flt)
        return generator.stream(question, hits)

    def persist(self) -> None:
        if self.settings.persist:
            self.index.save(self.settings.index_dir)


def _has_anthropic_credentials() -> bool:
    return any(os.environ.get(v) for v in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"))


def build_service(settings: Settings | None = None, *, with_llm: bool | None = None) -> RagService:
    settings = settings or Settings()
    embedder = make_embedder(settings.embedder, settings.embedding_model, settings.hashing_dim)
    store: VectorStore
    if settings.vector_store == "qdrant":
        store = QdrantVectorStore.from_url(
            settings.qdrant_url, settings.qdrant_collection, embedder.dim, settings.qdrant_api_key
        )
    else:
        store = InMemoryVectorStore(embedder.dim)
    index = Index(make_chunker(settings.chunker, settings.chunk_size, settings.chunk_overlap), embedder, store)
    if settings.persist and index.load(settings.index_dir):
        log.info("loaded index: %d documents, %d chunks", index.document_count, index.chunk_count)

    reranker: Reranker | None = None
    if settings.reranker == "cross-encoder":
        reranker = CrossEncoderReranker(settings.reranker_model)
    config = RetrievalConfig(
        fusion=Fusion(settings.fusion),
        weights={"bm25": settings.bm25_weight, "dense": settings.dense_weight},
        rrf_k=settings.rrf_k,
        candidate_k=settings.candidate_k,
        rerank=reranker is not None,
        rerank_top_n=settings.rerank_top_n,
        adaptive=settings.adaptive_fusion,
        adaptive_boost=settings.adaptive_boost,
    )
    cache = SearchCache(settings.cache_size) if settings.cache_size > 0 else None
    retriever = HybridRetriever(index, config, reranker, cache)

    use_llm = _has_anthropic_credentials() if with_llm is None else with_llm
    generator = None
    if use_llm:
        llm = ClaudeLLM(model=settings.anthropic_model, effort=settings.answer_effort)
        generator = AnswerGenerator(llm, settings.answer_max_tokens)
    return RagService(settings, index, retriever, generator)
