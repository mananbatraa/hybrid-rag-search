"""Request and response models for the HTTP API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator

from hybrid_rag.generation.answer import Answer, Citation
from hybrid_rag.models import SearchHit
from hybrid_rag.retrieval.filters import MetadataFilter
from hybrid_rag.retrieval.hybrid import Fusion, SearchMode
from hybrid_rag.retrieval.routing import QueryRoute, Route


class DocumentIn(BaseModel):
    id: str = Field(min_length=1, max_length=512)
    text: str = Field(min_length=1)
    title: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1, max_length=1000)
    force: bool = Field(
        default=False,
        description="re-chunk and re-embed every document, even ones whose content hash is unchanged",
    )


class IngestResponse(BaseModel):
    documents: int = Field(description="documents in the request")
    chunks: int = Field(description="chunks written for changed documents")
    replaced: int = Field(description="changed documents that were already indexed")
    unchanged: int = Field(description="documents skipped: same content hash as the indexed copy")
    embedded: int = Field(description="chunks sent to the embedding model")
    reused: int = Field(description="chunks whose stored vector was reused (indexed text unchanged)")


class DocumentOut(BaseModel):
    id: str
    title: str
    chunks: int
    sections: list[str] = Field(description="distinct section refs (`doc_id#anchor`) in document order")
    metadata: dict[str, Any]


class DocumentList(BaseModel):
    total: int
    documents: list[DocumentOut]


class RangeIn(BaseModel):
    model_config = {"extra": "forbid"}

    gt: float | None = None
    gte: float | None = None
    lt: float | None = None
    lte: float | None = None


MetadataCondition = str | int | bool | list[str | int | bool] | RangeIn


class FilterIn(BaseModel):
    """Restrict retrieval to matching documents. All conditions must hold.

    ``metadata`` maps a document metadata key to a value (equals), a list of values
    (any of; a list-valued field matches if any element does), or a numeric range
    such as ``{"gte": 2024}``.
    """

    model_config = {
        "extra": "forbid",
        "json_schema_extra": {"examples": [{"metadata": {"team": ["platform", "data"], "year": {"gte": 2024}}}]},
    }

    doc_ids: list[str] | None = Field(None, max_length=1000)
    metadata: dict[str, MetadataCondition] = Field(default_factory=dict)

    def to_filter(self) -> MetadataFilter | None:
        meta: dict[str, Any] = {
            k: v.model_dump(exclude_none=True) if isinstance(v, RangeIn) else v for k, v in self.metadata.items()
        }
        return MetadataFilter.build(self.doc_ids, meta)

    @model_validator(mode="after")
    def _valid(self) -> FilterIn:
        self.to_filter()  # raises ValueError -> 422 with the message
        return self


class RetrievalOptions(BaseModel):
    k: int | None = Field(None, ge=1, le=100)
    mode: SearchMode | None = None
    fusion: Fusion | None = None
    rerank: bool | None = None
    adaptive: bool | None = Field(
        None, description="tilt fusion weights per query (identifiers -> BM25, natural language -> dense)"
    )
    filter: FilterIn | None = None

    def metadata_filter(self) -> MetadataFilter | None:
        return self.filter.to_filter() if self.filter is not None else None


class SearchRequest(RetrievalOptions):
    query: str = Field(min_length=1, max_length=2000)


class AnswerRequest(RetrievalOptions):
    question: str = Field(min_length=1, max_length=2000)


class HitOut(BaseModel):
    chunk_id: str
    doc_id: str
    ref: str = Field(description="`doc_id#heading-anchor`, or the doc id for text before any section heading")
    title: str
    section: str = Field(description="heading path below the document title")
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
            ref=c.ref,
            title=c.title,
            section=c.section,
            context=c.context,
            text=c.text,
            start=c.start,
            end=c.end,
            score=hit.score,
            rerank_score=hit.rerank_score,
            ranks=hit.ranks,
        )


class RouteOut(BaseModel):
    """How an adaptive hybrid search weighted this query."""

    route: Route
    identifiers: list[str]
    weights: dict[str, float]

    @classmethod
    def from_route(cls, r: QueryRoute) -> RouteOut:
        return cls(route=r.route, identifiers=list(r.identifiers), weights=r.weights)


class SearchResponse(BaseModel):
    query: str
    mode: SearchMode
    route: RouteOut | None = Field(None, description="set when adaptive fusion weighted the query")
    hits: list[HitOut]


class CitationOut(BaseModel):
    number: int
    chunk_id: str
    doc_id: str
    ref: str = Field(description="`doc_id#heading-anchor` (GitHub-style anchor), or the doc id")
    anchor: str
    title: str
    section: str = Field(description="heading path below the document title")
    start: int
    end: int
    snippet: str

    @classmethod
    def from_citation(cls, c: Citation) -> CitationOut:
        return cls(
            number=c.number,
            chunk_id=c.chunk_id,
            doc_id=c.doc_id,
            ref=c.ref,
            anchor=c.anchor,
            title=c.title,
            section=c.section,
            start=c.start,
            end=c.end,
            snippet=c.snippet,
        )


class CitedSectionOut(BaseModel):
    """A cited section with every citation number that points into it."""

    ref: str
    doc_id: str
    anchor: str
    title: str
    section: str
    citations: list[int]


class AnswerResponse(BaseModel):
    question: str
    answer: str
    grounded: bool
    model: str
    citations: list[CitationOut]
    cited_sections: list[CitedSectionOut]
    sources: list[HitOut]
    invalid_citations: list[int]

    @classmethod
    def from_answer(cls, a: Answer) -> AnswerResponse:
        return cls(
            question=a.question,
            answer=a.text,
            grounded=a.grounded,
            model=a.model,
            citations=[CitationOut.from_citation(c) for c in a.citations],
            cited_sections=[
                CitedSectionOut(
                    ref=s.ref, doc_id=s.doc_id, anchor=s.anchor, title=s.title, section=s.section, citations=s.numbers
                )
                for s in a.cited_sections()
            ],
            sources=[HitOut.from_hit(h) for h in a.sources],
            invalid_citations=a.invalid_citations,
        )


class CacheStats(BaseModel):
    size: int
    maxsize: int
    hits: int
    misses: int


class RetrievalDefaults(BaseModel):
    """Server-side retrieval defaults that a request does not override."""

    mode: SearchMode
    fusion: Fusion
    weights: dict[str, float]
    rrf_k: int
    candidate_k: int
    rerank: bool
    rerank_top_n: int
    adaptive: bool
    adaptive_boost: float


class StatsResponse(BaseModel):
    documents: int
    chunks: int
    vectors: int | None = Field(description="null for a key that sees only some documents")
    damaged_documents: int | None = 0
    """Documents whose vectors failed the check on load (``hybrid-rag repair`` rewrites them).
    Like the other whole-index numbers, null for a key that sees only some documents."""
    vocabulary: int | None
    embedder: str
    chunker: str
    reranker: str | None
    answering: bool
    cache: CacheStats | None
    retrieval: RetrievalDefaults
