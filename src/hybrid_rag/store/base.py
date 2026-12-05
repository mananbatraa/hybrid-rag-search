"""Vector store protocol."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from hybrid_rag.embeddings import Matrix, Vector


@runtime_checkable
class VectorStore(Protocol):
    """Stores one L2-normalised vector per chunk id; similarity is cosine (dot product)."""

    def upsert(self, ids: Sequence[str], doc_ids: Sequence[str], vectors: Matrix) -> None: ...

    def delete_documents(self, doc_ids: Sequence[str]) -> None: ...

    def search(self, query: Vector, k: int) -> list[tuple[str, float]]:
        """Top-``k`` ``(chunk_id, cosine)`` pairs, best first."""
        ...

    def count(self) -> int: ...
