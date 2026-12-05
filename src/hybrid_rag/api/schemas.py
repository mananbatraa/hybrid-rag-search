"""Request and response models for the HTTP API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from hybrid_rag.generation.answer import Answer
from hybrid_rag.models import SearchHit
from hybrid_rag.retrieval.hybrid import Fusion, SearchMode


class DocumentIn(BaseModel):
    id: str = Field(min_length=1, max_length=512)
    text: str = Field(min_length=1)
    title: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1, max_length=1000)


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    replaced: int


class RetrievalOptions(BaseModel):
    k: int | None = Field(None, ge=1, le=100)
    mode: SearchMode | None = None
    fusion: Fusion | None = None
    rerank: bool | None = None


class SearchRequest(RetrievalOptions):
    query: str = Field(min_length=1, max_length=2000)


class AnswerRequest(RetrievalOptions):
    question: str = Field(min_length=1, max_length=2000)


class HitOut(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    context: str
    text: str
    start: int
    end: int
    score: float
    rerank_score: float | None
    ranks: dict[str, int]

    @classmethod
    def from_hit(cls, hit: SearchHit) -> HitOut:
        c = hit.chunk
        return cls(
            chunk_id=c.id,
            doc_id=c.doc_id,
            title=c.title,
            context=c.context,
            text=c.text,
            start=c.start,
            end=c.end,
            score=hit.score,
            rerank_score=hit.rerank_score,
            ranks=hit.ranks,
        )


class SearchResponse(BaseModel):
    query: str
    mode: SearchMode
    hits: list[HitOut]


class CitationOut(BaseModel):
    number: int
    chunk_id: str
    doc_id: str
    title: str
    start: int
    end: int
    snippet: str


class AnswerResponse(BaseModel):
    question: str
    answer: str
    grounded: bool
    model: str
    citations: list[CitationOut]
    sources: list[HitOut]
    invalid_citations: list[int]

    @classmethod
    def from_answer(cls, a: Answer) -> AnswerResponse:
        return cls(
            question=a.question,
            answer=a.text,
            grounded=a.grounded,
            model=a.model,
            citations=[CitationOut(**{f: getattr(c, f) for f in CitationOut.model_fields}) for c in a.citations],
            sources=[HitOut.from_hit(h) for h in a.sources],
            invalid_citations=a.invalid_citations,
        )


class StatsResponse(BaseModel):
    documents: int
    chunks: int
    vectors: int
    vocabulary: int
    embedder: str
    chunker: str
    reranker: str | None
    answering: bool
