"""Core value types shared across ingestion, retrieval, generation and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class Document:
    """A source document before chunking."""

    id: str
    text: str
    title: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable span of a document.

    ``start``/``end`` are character offsets into the original document text, so a
    citation can always be traced back to the exact source span.
    ``context`` is a short prefix (title, section path) prepended for indexing and
    for the LLM, but not part of the span itself.
    """

    id: str
    doc_id: str
    text: str
    position: int
    start: int
    end: int
    title: str = ""
    context: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def indexed_text(self) -> str:
        """Text used for both lexical and dense indexing."""
        return f"{self.context}\n{self.text}" if self.context else self.text

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "doc_id": self.doc_id,
            "text": self.text,
            "position": self.position,
            "start": self.start,
            "end": self.end,
            "title": self.title,
            "context": self.context,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        return cls(
            id=str(data["id"]),
            doc_id=str(data["doc_id"]),
            text=str(data["text"]),
            position=int(data["position"]),
            start=int(data["start"]),
            end=int(data["end"]),
            title=str(data.get("title", "")),
            context=str(data.get("context", "")),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(slots=True)
class SearchHit:
    """One ranked result, with per-retriever ranks kept for explainability."""

    chunk: Chunk
    score: float
    ranks: dict[str, int] = field(default_factory=dict)
    """1-based rank of this chunk in each retriever that returned it (e.g. ``bm25``, ``dense``)."""
    rerank_score: float | None = None
