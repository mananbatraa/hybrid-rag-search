"""The index: chunk store + BM25 + vector store, kept consistent under one lock."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hybrid_rag.embeddings import Embedder, Vector
from hybrid_rag.ingest.chunking import Chunker
from hybrid_rag.models import Chunk, Document
from hybrid_rag.retrieval.bm25 import BM25Index
from hybrid_rag.retrieval.filters import MetadataFilter
from hybrid_rag.store.base import VectorStore
from hybrid_rag.store.memory import InMemoryVectorStore

log = logging.getLogger(__name__)

MANIFEST_VERSION = 2  # 2: per-document fingerprints (version 1 loads; first re-ingest re-chunks)


@dataclass(frozen=True, slots=True)
class IngestResult:
    documents: int
    """Documents in the batch (changed or not)."""
    chunks: int
    """Chunks written for the changed documents."""
    replaced: int
    """Changed documents that were already indexed."""
    unchanged: int = 0
    """Documents skipped because their fingerprint matched the indexed copy."""
    embedded: int = 0
    """Chunks sent to the embedder."""
    reused: int = 0
    """Chunks whose vector was reused because their indexed text did not change."""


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
        self._fingerprints: dict[str, str] = {}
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
    def fingerprint(self, doc: Document) -> str:
        """Content hash of everything that decides a document's chunks: text, title,
        metadata and the chunker's settings. Equal fingerprints mean identical chunks."""
        payload = json.dumps(
            [self.chunker.signature, doc.title, doc.text, doc.metadata],
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def ingest(self, documents: Iterable[Document], force: bool = False) -> IngestResult:
        """Chunk, embed and index documents. Re-ingesting a document id replaces it.

        Incremental by default: a document whose :meth:`fingerprint` matches the indexed
        copy is skipped (no write, the index generation does not move, so caches stay
        warm), and a changed document re-embeds only the chunks whose indexed text is
        new; the others reuse their stored vectors. ``force`` re-chunks and re-embeds
        everything.
        """
        docs = list(documents)
        seen: set[str] = set()
        for doc in docs:
            if doc.id in seen:
                raise ValueError(f"duplicate document id in batch: {doc.id!r}")
            seen.add(doc.id)
        prints = {doc.id: self.fingerprint(doc) for doc in docs}
        with self._lock:
            changed = docs if force else [d for d in docs if self._fingerprints.get(d.id) != prints[d.id]]
            changed_ids = {d.id for d in changed}
            # Old chunks of changed documents, by indexed text: candidates for vector reuse.
            old_by_text: dict[str, str] = {}
            if not force:
                for doc_id in changed_ids:
                    for cid in self._doc_chunks.get(doc_id, []):
                        old_by_text.setdefault(self._chunks[cid].indexed_text, cid)
        unchanged = len(docs) - len(changed)
        if not changed:
            log.info("ingest: %d documents unchanged, nothing to do", unchanged)
            return IngestResult(documents=len(docs), chunks=0, replaced=0, unchanged=unchanged)

        # Chunking, vector lookups and embedding run outside the lock: they are the slow
        # part. A vector depends only on the text it embeds, so reusing one is safe even if
        # another writer touched the document meanwhile.
        new_chunks = [c for doc in changed for c in self.chunker.chunk(doc)]
        wanted = {c.id: old_by_text[c.indexed_text] for c in new_chunks if c.indexed_text in old_by_text}
        stored = self.vectors.get_vectors(sorted(set(wanted.values()))) if wanted else {}
        reuse: dict[str, Vector] = {cid: stored[old] for cid, old in wanted.items() if old in stored}
        to_embed = [c for c in new_chunks if c.id not in reuse]
        fresh: dict[str, Vector] = {}
        for i in range(0, len(to_embed), self.embed_batch_size):
            batch = to_embed[i : i + self.embed_batch_size]
            matrix = self.embedder.embed_documents([c.indexed_text for c in batch])
            fresh.update(zip((c.id for c in batch), matrix, strict=True))
        vectors = {**reuse, **fresh}

        with self._lock:
            replaced = [d.id for d in changed if d.id in self._doc_chunks]
            self._delete_locked(replaced)
            for i in range(0, len(new_chunks), self.embed_batch_size):
                batch_chunks = new_chunks[i : i + self.embed_batch_size]
                self.vectors.upsert(
                    [c.id for c in batch_chunks],
                    [c.doc_id for c in batch_chunks],
                    np.stack([vectors[c.id] for c in batch_chunks]),
                    [c.metadata for c in batch_chunks],
                )
            self.bm25.add((c.id, c.indexed_text) for c in new_chunks)
            for c in new_chunks:
                self._chunks[c.id] = c
                self._doc_chunks.setdefault(c.doc_id, []).append(c.id)
            for doc in changed:  # a document that produced no chunks is still known
                self._doc_chunks.setdefault(doc.id, [])
                self._fingerprints[doc.id] = prints[doc.id]
            self._generation += 1
        log.info(
            "ingested %d documents (%d unchanged, %d replaced): %d chunks, %d embedded, %d vectors reused",
            len(docs),
            unchanged,
            len(replaced),
            len(new_chunks),
            len(to_embed),
            len(reuse),
        )
        return IngestResult(
            documents=len(docs),
            chunks=len(new_chunks),
            replaced=len(replaced),
            unchanged=unchanged,
            embedded=len(to_embed),
            reused=len(reuse),
        )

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
            self._fingerprints.pop(d, None)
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
                "fingerprints": dict(self._fingerprints),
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
            self._fingerprints = {
                d: str(fp) for d, fp in (manifest.get("fingerprints") or {}).items() if d in self._doc_chunks
            }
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
