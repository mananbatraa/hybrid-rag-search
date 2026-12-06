"""The index: chunk store + BM25 + vector store, kept consistent under one lock."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hybrid_rag.embeddings import Embedder
from hybrid_rag.ingest.chunking import Chunker
from hybrid_rag.models import Chunk, Document
from hybrid_rag.retrieval.bm25 import BM25Index
from hybrid_rag.retrieval.filters import MetadataFilter
from hybrid_rag.store.base import VectorStore
from hybrid_rag.store.memory import InMemoryVectorStore

log = logging.getLogger(__name__)

MANIFEST_VERSION = 1


@dataclass(frozen=True, slots=True)
class IngestResult:
    documents: int
    chunks: int
    replaced: int


@dataclass(frozen=True, slots=True)
class DocumentSummary:
    """What the index knows about one document (no raw text: chunks hold the spans)."""

    id: str
    title: str
    chunks: int
    sections: tuple[str, ...]
    metadata: dict[str, Any]


class Index:
    def __init__(
        self,
        chunker: Chunker,
        embedder: Embedder,
        vector_store: VectorStore | None = None,
        bm25: BM25Index | None = None,
        embed_batch_size: int = 64,
    ) -> None:
        self.chunker = chunker
        self.embedder = embedder
        self.vectors: VectorStore = vector_store or InMemoryVectorStore(embedder.dim)
        self.bm25 = bm25 or BM25Index()
        self.embed_batch_size = embed_batch_size
        self._chunks: dict[str, Chunk] = {}
        self._doc_chunks: dict[str, list[str]] = {}
        self._lock = threading.RLock()
        self._generation = 0

    # -- reads ---------------------------------------------------------------
    @property
    def document_count(self) -> int:
        return len(self._doc_chunks)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def generation(self) -> int:
        """Incremented on every write; caches key on it so they never serve stale results."""
        return self._generation

    def chunk_filter(self, flt: MetadataFilter) -> Callable[[str], bool]:
        """A chunk-id predicate for ``flt`` (used to pre-filter lexical candidates)."""

        def allow(chunk_id: str) -> bool:
            chunk = self._chunks.get(chunk_id)
            return chunk is not None and flt.matches(chunk.doc_id, chunk.metadata)

        return allow

    def get(self, chunk_id: str) -> Chunk | None:
        return self._chunks.get(chunk_id)

    def chunks(self) -> list[Chunk]:
        with self._lock:
            return list(self._chunks.values())

    def document_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._doc_chunks)

    def documents(self) -> list[DocumentSummary]:
        """One summary per document, sorted by id: title, chunk count, section refs, metadata."""
        with self._lock:
            out = []
            for doc_id in sorted(self._doc_chunks):
                chunks = sorted((self._chunks[c] for c in self._doc_chunks[doc_id]), key=lambda c: c.position)
                first = chunks[0] if chunks else None
                out.append(
                    DocumentSummary(
                        id=doc_id,
                        title=first.title if first else "",
                        chunks=len(chunks),
                        sections=tuple(dict.fromkeys(c.ref for c in chunks)),
                        metadata=dict(first.metadata) if first else {},
                    )
                )
            return out

    # -- writes --------------------------------------------------------------
    def ingest(self, documents: Iterable[Document]) -> IngestResult:
        """Chunk, embed and index documents. Re-ingesting a document id replaces it."""
        docs = list(documents)
        seen: set[str] = set()
        for doc in docs:
            if doc.id in seen:
                raise ValueError(f"duplicate document id in batch: {doc.id!r}")
            seen.add(doc.id)
        new_chunks = [c for doc in docs for c in self.chunker.chunk(doc)]
        # Embed outside the lock: it is the slow part and touches no shared state.
        vectors = [
            self.embedder.embed_documents([c.indexed_text for c in new_chunks[i : i + self.embed_batch_size]])
            for i in range(0, len(new_chunks), self.embed_batch_size)
        ]
        with self._lock:
            replaced = [d.id for d in docs if d.id in self._doc_chunks]
            self._delete_locked(replaced)
            offset = 0
            for batch in vectors:
                batch_chunks = new_chunks[offset : offset + len(batch)]
                self.vectors.upsert(
                    [c.id for c in batch_chunks],
                    [c.doc_id for c in batch_chunks],
                    batch,
                    [c.metadata for c in batch_chunks],
                )
                offset += len(batch)
            self.bm25.add((c.id, c.indexed_text) for c in new_chunks)
            for c in new_chunks:
                self._chunks[c.id] = c
                self._doc_chunks.setdefault(c.doc_id, []).append(c.id)
            for doc in docs:  # a document that produced no chunks is still known
                self._doc_chunks.setdefault(doc.id, [])
            self._generation += 1
        log.info("ingested %d documents (%d chunks, %d replaced)", len(docs), len(new_chunks), len(replaced))
        return IngestResult(documents=len(docs), chunks=len(new_chunks), replaced=len(replaced))

    def delete(self, doc_ids: Sequence[str]) -> int:
        with self._lock:
            return self._delete_locked([d for d in doc_ids if d in self._doc_chunks])

    def _delete_locked(self, doc_ids: Sequence[str]) -> int:
        if not doc_ids:
            return 0
        chunk_ids = [cid for d in doc_ids for cid in self._doc_chunks.get(d, [])]
        self.bm25.remove(chunk_ids)
        self.vectors.delete_documents(list(doc_ids))
        for cid in chunk_ids:
            self._chunks.pop(cid, None)
        for d in doc_ids:
            self._doc_chunks.pop(d, None)
        self._generation += 1
        return len(doc_ids)

    # -- persistence ---------------------------------------------------------
    def save(self, directory: Path) -> None:
        """Persist chunks (and in-memory vectors). BM25 is rebuilt from chunks on load."""
        directory.mkdir(parents=True, exist_ok=True)
        with self._lock:
            manifest = {
                "version": MANIFEST_VERSION,
                "embedder": self.embedder.name,
                "dim": self.embedder.dim,
                "chunker": self.chunker.name,
                "documents": dict(self._doc_chunks),
            }
            tmp = directory / "chunks.jsonl.tmp"
            with tmp.open("w", encoding="utf-8") as fh:
                for chunk in self._chunks.values():
                    fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
            tmp.replace(directory / "chunks.jsonl")
            (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
            if isinstance(self.vectors, InMemoryVectorStore):
                self.vectors.save(directory)

    def load(self, directory: Path) -> bool:
        """Load a saved index into this (empty) instance. Returns False if nothing is saved."""
        manifest_path = directory / "manifest.json"
        if not manifest_path.exists():
            return False
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("embedder") != self.embedder.name or manifest.get("dim") != self.embedder.dim:
            raise ValueError(
                f"index at {directory} was built with {manifest.get('embedder')} "
                f"(dim {manifest.get('dim')}), current embedder is {self.embedder.name}; re-ingest"
            )
        with self._lock:
            with (directory / "chunks.jsonl").open(encoding="utf-8") as fh:
                chunks = [Chunk.from_dict(json.loads(line)) for line in fh if line.strip()]
            self._chunks = {c.id: c for c in chunks}
            self._doc_chunks = {d: list(ids) for d, ids in manifest["documents"].items()}
            self.bm25.add((c.id, c.indexed_text) for c in chunks)
            if isinstance(self.vectors, InMemoryVectorStore) and self.vectors.count() == 0:
                self.vectors = InMemoryVectorStore.load(
                    directory, self.embedder.dim, {c.id: c.metadata for c in chunks}
                )
            self._generation += 1
        if self.vectors.count() != len(self._chunks):
            log.warning(
                "vector store holds %d vectors for %d chunks; re-ingest to repair",
                self.vectors.count(),
                len(self._chunks),
            )
        return True
