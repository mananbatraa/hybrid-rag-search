"""Vector store protocol."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from hybrid_rag.embeddings import Matrix, Vector
from hybrid_rag.retrieval.filters import MetadataFilter


@runtime_checkable
class VectorStore(Protocol):
    """Stores one L2-normalised vector per chunk id; similarity is cosine (dot product)."""

    def upsert(
        self,
        ids: Sequence[str],
        doc_ids: Sequence[str],
        vectors: Matrix,
        metadata: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        """Insert or replace vectors; ``metadata`` (one mapping per row) is what filters see."""
        ...

    def delete_documents(self, doc_ids: Sequence[str]) -> None: ...

    def get_vectors(self, ids: Sequence[str]) -> dict[str, Vector]:
        """Stored vectors for the ``ids`` that exist (missing ids are left out)."""
        ...

    def search(self, query: Vector, k: int, flt: MetadataFilter | None = None) -> list[tuple[str, float]]:
        """Top-``k`` ``(chunk_id, cosine)`` pairs among rows matching ``flt``, best first."""
        ...

    def count(self) -> int: ...
