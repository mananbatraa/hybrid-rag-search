"""FastAPI application: ingest, search and grounded answers with citations."""

from __future__ import annotations

import functools
import json
import logging
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from importlib import resources
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from hybrid_rag.api.auth import Caller, Keyring, Writer
from hybrid_rag.api.schemas import (
    AnswerRequest,
    AnswerResponse,
    CacheStats,
    DocumentList,
    DocumentOut,
    HitOut,
    IngestRequest,
    IngestResponse,
    RetrievalDefaults,
    RetrievalOptions,
    RouteOut,
    SearchRequest,
    SearchResponse,
    StatsResponse,
)
from hybrid_rag.generation.answer import AnswerEvent, DeltaEvent, DoneEvent, SourcesEvent
from hybrid_rag.generation.llm import LLMError, LLMRefusal
from hybrid_rag.index import DocumentSummary
from hybrid_rag.models import Document
from hybrid_rag.retrieval.filters import MetadataFilter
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
    return service.retriever.config.with_overrides(
        mode=opts.mode, fusion=opts.fusion, rerank=opts.rerank, adaptive=opts.adaptive
    )


def _visible_documents(service: RagService, scope: MetadataFilter | None) -> list[DocumentSummary]:
    docs = service.index.documents()
    return docs if scope is None else [d for d in docs if scope.matches(d.id, d.metadata)]


def _load_keyring(service: RagService) -> Keyring | None:
    path = service.settings.api_keys_file
    return Keyring.load(path) if path is not None else None


def sse(event: str, data: object) -> str:
    """One Server-Sent Events frame (JSON payload on a single ``data:`` line)."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def answer_event_stream(events: Iterator[AnswerEvent]) -> Iterator[str]:
    """Render answer events as SSE: ``sources``, ``delta``..., then ``done`` or ``error``.

    An ``error`` after deltas means the partial text must be discarded by the client.
    """
    try:
        for event in events:
            if isinstance(event, SourcesEvent):
                yield sse("sources", [HitOut.from_hit(h).model_dump() for h in event.hits])
            elif isinstance(event, DeltaEvent):
                yield sse("delta", {"text": event.text})
            elif isinstance(event, DoneEvent):
                yield sse("done", AnswerResponse.from_answer(event.answer).model_dump())
    except LLMRefusal as exc:
        yield sse("error", {"status": 422, "detail": str(exc)})
    except LLMError as exc:
        log.warning("streamed answer generation failed: %s", exc)
        yield sse("error", {"status": 502, "detail": str(exc)})
    except Exception:
        log.exception("streamed answer generation crashed")
        yield sse("error", {"status": 500, "detail": "internal error"})


@functools.cache
def demo_page() -> str:
    """The single-file search demo (HTML + CSS + JS, no build step), shipped as package data."""
    return resources.files("hybrid_rag.api").joinpath("static/index.html").read_text(encoding="utf-8")


def create_app(service: RagService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if getattr(app.state, "service", None) is None:
            svc = await run_in_threadpool(build_service)
            app.state.keyring = _load_keyring(svc)
            app.state.service = svc
        if app.state.keyring is None:
            log.warning("RAG_API_KEYS_FILE is not set: anyone who can reach this API can read and change the index")
        yield

    app = FastAPI(
        title="Hybrid RAG Search",
        version="0.1.0",
        description="BM25 + dense retrieval fused with RRF, optional cross-encoder reranking, cited answers.",
        lifespan=lifespan,
    )
    app.state.service = service
    app.state.keyring = _load_keyring(service) if service is not None else None

    @app.middleware("http")
    async def timing(request: Request, call_next):  # type: ignore[no-untyped-def]
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["Server-Timing"] = f"app;dur={(time.perf_counter() - start) * 1000:.1f}"
        return response

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def demo() -> HTMLResponse:
        return HTMLResponse(demo_page())

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/stats", response_model=StatsResponse)
    def stats(svc: Service, caller: Caller) -> StatsResponse:
        reranker = svc.retriever.reranker
        cfg = svc.retriever.config
        # A scoped key learns nothing about the size or use of the rest of the index.
        whole = caller.scope is None
        visible = [] if whole else _visible_documents(svc, caller.scope)
        cache = svc.retriever.cache if whole else None
        return StatsResponse(
            documents=svc.index.document_count if whole else len(visible),
            chunks=svc.index.chunk_count if whole else sum(d.chunks for d in visible),
            vectors=svc.index.vectors.count() if whole else None,
            damaged_documents=len(svc.index.damaged_documents) if whole else None,
            vocabulary=svc.index.bm25.vocabulary_size if whole else None,
            embedder=svc.index.embedder.name,
            chunker=svc.index.chunker.name,
            reranker=reranker.name if reranker else None,
            answering=svc.generator is not None,
            cache=CacheStats(size=len(cache), maxsize=cache.maxsize, hits=cache.hits, misses=cache.misses)
            if cache is not None
            else None,
            retrieval=RetrievalDefaults(
                mode=cfg.mode,
                fusion=cfg.fusion,
                weights=dict(cfg.weights),
                rrf_k=cfg.rrf_k,
                candidate_k=cfg.candidate_k,
                rerank=cfg.rerank,
                rerank_top_n=cfg.rerank_top_n,
                adaptive=cfg.adaptive,
                adaptive_boost=cfg.adaptive_boost,
            ),
        )

    @app.post("/documents", response_model=IngestResponse)
    def ingest(body: IngestRequest, svc: Service, caller: Writer) -> IngestResponse:
        try:
            result = svc.index.ingest(
                (Document(id=d.id, text=d.text, title=d.title, metadata=d.metadata) for d in body.documents),
                force=body.force,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if result.unchanged < result.documents:
            svc.persist()
        log.info("%s ingested %d documents (%d unchanged)", caller.name, result.documents, result.unchanged)
        return IngestResponse(
            documents=result.documents,
            chunks=result.chunks,
            replaced=result.replaced,
            unchanged=result.unchanged,
            embedded=result.embedded,
            reused=result.reused,
        )

    @app.get("/documents", response_model=DocumentList)
    def list_documents(
        svc: Service,
        caller: Caller,
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> DocumentList:
        """Indexed documents sorted by id, with their section refs (usable as citation targets)."""
        docs = _visible_documents(svc, caller.scope)
        return DocumentList(
            total=len(docs),
            documents=[
                DocumentOut(id=d.id, title=d.title, chunks=d.chunks, sections=list(d.sections), metadata=d.metadata)
                for d in docs[offset : offset + limit]
            ],
        )

    @app.delete("/documents/{doc_id:path}", status_code=204)
    def delete_document(doc_id: str, svc: Service, caller: Writer) -> None:
        if not svc.index.delete([doc_id]):
            raise HTTPException(404, f"document {doc_id!r} not found")
        svc.persist()
        log.info("%s deleted document %r", caller.name, doc_id)

    @app.post("/search", response_model=SearchResponse)
    def search(body: SearchRequest, svc: Service, caller: Caller) -> SearchResponse:
        cfg = _config(svc, body)
        hits = svc.search(body.query, body.k or svc.settings.default_k, cfg, caller.restrict(body.metadata_filter()))
        routed = svc.retriever.route(body.query, cfg)
        return SearchResponse(
            query=body.query,
            mode=cfg.mode,
            route=RouteOut.from_route(routed) if routed is not None else None,
            hits=[HitOut.from_hit(h) for h in hits],
        )

    @app.post("/answer", response_model=AnswerResponse)
    def answer(body: AnswerRequest, svc: Service, caller: Caller) -> AnswerResponse:
        if svc.generator is None:
            raise HTTPException(503, "answer generation is not configured (set ANTHROPIC_API_KEY)")
        cfg = _config(svc, body)
        try:
            result = svc.answer(body.question, body.k, cfg, caller.restrict(body.metadata_filter()))
        except LLMRefusal as exc:
            raise HTTPException(422, str(exc)) from exc
        except LLMError as exc:
            log.warning("answer generation failed: %s", exc)
            raise HTTPException(502, str(exc)) from exc
        return AnswerResponse.from_answer(result)

    @app.post(
        "/answer/stream",
        response_class=StreamingResponse,
        responses={200: {"content": {"text/event-stream": {}}, "description": "Server-Sent Events"}},
    )
    def answer_stream(body: AnswerRequest, svc: Service, caller: Caller) -> StreamingResponse:
        """Stream a cited answer as Server-Sent Events.

        Events: ``sources`` (the numbered hits), ``delta`` (``{"text"}``, repeated),
        then ``done`` (the same body as ``POST /answer``) or ``error`` (``{"status", "detail"}``).
        """
        if svc.generator is None:
            raise HTTPException(503, "answer generation is not configured (set ANTHROPIC_API_KEY)")
        cfg = _config(svc, body)
        events = svc.stream_answer(body.question, body.k, cfg, caller.restrict(body.metadata_filter()))
        return StreamingResponse(
            answer_event_stream(events),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app()
