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
    for the LLM, but not part of the span itself. ``anchor`` is the GitHub-style
    anchor of the innermost Markdown heading above the chunk ("" when there is none).
    """

    id: str
    doc_id: str
    text: str
    position: int
    start: int
    end: int
    title: str = ""
    context: str = ""
    anchor: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def indexed_text(self) -> str:
        """Text used for both lexical and dense indexing."""
        return f"{self.context}\n{self.text}" if self.context else self.text

    @property
    def ref(self) -> str:
        """``doc_id#anchor`` when the chunk sits under a heading, else the document id."""
        return f"{self.doc_id}#{self.anchor}" if self.anchor else self.doc_id

    @property
    def section(self) -> str:
        """Heading path below the document title (``Section > Subsection``), "" for the intro."""
        parts = self.context.split(" > ") if self.context else []
        if parts and self.title and parts[0] == self.title:
            parts = parts[1:]
        return " > ".join(parts)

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
            "anchor": self.anchor,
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
            anchor=str(data.get("anchor", "")),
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
