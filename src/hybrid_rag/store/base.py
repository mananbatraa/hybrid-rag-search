"""Vector store protocol."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any, NamedTuple, Protocol, runtime_checkable

from hybrid_rag.embeddings import Matrix, Vector
from hybrid_rag.retrieval.filters import MetadataFilter


class StoredRow(NamedTuple):
    """What a store holds for one chunk id, vector aside."""

    doc_id: str
    text_hash: str
    """Hash of the embedded text; "" for rows written before hashes were stored."""


@runtime_checkable
class VectorStore(Protocol):
    """Stores one L2-normalised vector per chunk id; similarity is cosine (dot product)."""

    def upsert(
        self,
        ids: Sequence[str],
        doc_ids: Sequence[str],
        vectors: Matrix,
        metadata: Sequence[Mapping[str, Any]] | None = None,
        text_hashes: Sequence[str] | None = None,
    ) -> None:
        """Insert or replace vectors; ``metadata`` (one mapping per row) is what filters see.

        ``text_hashes`` identify the text (and model) each vector was computed from.
        """
        ...

    def delete_documents(self, doc_ids: Sequence[str]) -> None: ...

    def get_vectors(self, ids: Sequence[str]) -> dict[str, Vector]:
        """Stored vectors for the ``ids`` that exist (missing ids are left out)."""
        ...

    def find_vectors(self, text_hashes: Collection[str]) -> dict[str, Vector]:
        """Stored vectors by the hash of the text they embed, whichever chunk holds them.

        A chunk id can be rewritten with other text at any time, so reuse goes through the
        hash stored *with* the vector: a hit is always the vector of exactly that text.
        """
        ...

    def rows(self) -> dict[str, StoredRow]:
        """Every stored chunk id with its document and text hash (for consistency checks)."""
        ...

    def search(self, query: Vector, k: int, flt: MetadataFilter | None = None) -> list[tuple[str, float]]:
        """Top-``k`` ``(chunk_id, cosine)`` pairs among rows matching ``flt``, best first."""
        ...

    def count(self) -> int: ...
