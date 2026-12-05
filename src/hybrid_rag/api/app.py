"""FastAPI application: ingest, search and grounded answers with citations."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from hybrid_rag.api.schemas import (
    AnswerRequest,
    AnswerResponse,
    HitOut,
    IngestRequest,
    IngestResponse,
    RetrievalOptions,
    SearchRequest,
    SearchResponse,
    StatsResponse,
)
from hybrid_rag.generation.llm import LLMError, LLMRefusal
from hybrid_rag.models import Document
from hybrid_rag.retrieval.hybrid import RetrievalConfig
from hybrid_rag.service import RagService, build_service

log = logging.getLogger(__name__)


def get_service(request: Request) -> RagService:
    service: RagService = request.app.state.service
    return service


Service = Annotated[RagService, Depends(get_service)]


def _config(service: RagService, opts: RetrievalOptions) -> RetrievalConfig:
    if opts.rerank and service.retriever.reranker is None:
        raise HTTPException(400, "reranking is not enabled on this server (RAG_RERANKER=cross-encoder)")
    return service.retriever.config.with_overrides(mode=opts.mode, fusion=opts.fusion, rerank=opts.rerank)


def create_app(service: RagService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if getattr(app.state, "service", None) is None:
            app.state.service = await run_in_threadpool(build_service)
        yield

    app = FastAPI(
        title="Hybrid RAG Search",
        version="0.1.0",
        description="BM25 + dense retrieval fused with RRF, optional cross-encoder reranking, cited answers.",
        lifespan=lifespan,
    )
    app.state.service = service

    @app.middleware("http")
    async def timing(request: Request, call_next):  # type: ignore[no-untyped-def]
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["Server-Timing"] = f"app;dur={(time.perf_counter() - start) * 1000:.1f}"
        return response

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/stats", response_model=StatsResponse)
    def stats(svc: Service) -> StatsResponse:
        reranker = svc.retriever.reranker
        return StatsResponse(
            documents=svc.index.document_count,
            chunks=svc.index.chunk_count,
            vectors=svc.index.vectors.count(),
            vocabulary=svc.index.bm25.vocabulary_size,
            embedder=svc.index.embedder.name,
            chunker=svc.index.chunker.name,
            reranker=reranker.name if reranker else None,
            answering=svc.generator is not None,
        )

    @app.post("/documents", response_model=IngestResponse)
    def ingest(body: IngestRequest, svc: Service) -> IngestResponse:
        try:
            result = svc.index.ingest(
                Document(id=d.id, text=d.text, title=d.title, metadata=d.metadata) for d in body.documents
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        svc.persist()
        return IngestResponse(documents=result.documents, chunks=result.chunks, replaced=result.replaced)

    @app.delete("/documents/{doc_id:path}", status_code=204)
    def delete_document(doc_id: str, svc: Service) -> None:
        if not svc.index.delete([doc_id]):
            raise HTTPException(404, f"document {doc_id!r} not found")
        svc.persist()

    @app.post("/search", response_model=SearchResponse)
    def search(body: SearchRequest, svc: Service) -> SearchResponse:
        cfg = _config(svc, body)
        hits = svc.search(body.query, body.k or svc.settings.default_k, cfg)
        return SearchResponse(query=body.query, mode=cfg.mode, hits=[HitOut.from_hit(h) for h in hits])

    @app.post("/answer", response_model=AnswerResponse)
    def answer(body: AnswerRequest, svc: Service) -> AnswerResponse:
        if svc.generator is None:
            raise HTTPException(503, "answer generation is not configured (set ANTHROPIC_API_KEY)")
        cfg = _config(svc, body)
        try:
            result = svc.answer(body.question, body.k, cfg)
        except LLMRefusal as exc:
            raise HTTPException(422, str(exc)) from exc
        except LLMError as exc:
            log.warning("answer generation failed: %s", exc)
            raise HTTPException(502, str(exc)) from exc
        return AnswerResponse.from_answer(result)

    return app


app = create_app()
