"""The index: chunk store + BM25 + vector store, kept consistent under one lock."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import uuid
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
from hybrid_rag.store.files import durable_open, replace_durably
from hybrid_rag.store.memory import InMemoryVectorStore

log = logging.getLogger(__name__)

# 2: per-document fingerprints (version 1 loads; first re-ingest re-chunks).
# 3: ``snapshot`` is the suffix of the data files (versions 1 and 2 load from fixed names).
MANIFEST_VERSION = 3
# Data files of any snapshot, including the fixed names used before version 3.
_DATA_FILE = re.compile(
    r"(chunks(-[0-9a-f]{12})?\.jsonl|vectors(-[0-9a-f]{12})?\.npy|vector_ids(-[0-9a-f]{12})?\.json)"
)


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
    """Chunks whose vector was reused because the index already held one for the same text."""


@dataclass(frozen=True, slots=True)
class AuditReport:
    """How the vector store compares with the chunks the index holds."""

    damaged: tuple[str, ...]
    """Documents with a missing vector, a vector of other text, or leftover vectors."""
    unknown_vectors: int
    """Vectors of documents this index does not know (never returned by a search)."""


@dataclass(frozen=True, slots=True)
class RepairResult:
    documents: int
    """Documents whose vectors were rewritten."""
    embedded: int
    reused: int
    unknown_vectors: int
    """Vectors of documents this index does not know; reported, never deleted."""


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
        self._damaged: set[str] = set()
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

    @property
    def damaged_documents(self) -> list[str]:
        """Documents whose vectors failed the check on load and are not repaired yet."""
        with self._lock:
            return sorted(self._damaged)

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

    def text_hash(self, chunk: Chunk) -> str:
        """Identifies a chunk's vector: the embedding model and the exact text embedded."""
        payload = f"{self.embedder.name}\0{chunk.indexed_text}".encode()
        return hashlib.blake2b(payload, digest_size=16).hexdigest()

    def _vectors_for(self, chunks: Sequence[Chunk], reuse: bool) -> tuple[dict[str, Vector], int]:
        """A vector per chunk id, and how many had to be embedded.

        Stored vectors are found by text hash, so they can come from any document (a renamed
        file keeps its vectors) and can never belong to different text, even when another
        writer rewrites the chunk ids meanwhile.
        """
        hashes = {c.id: self.text_hash(c) for c in chunks}
        stored = self.vectors.find_vectors(set(hashes.values())) if reuse else {}
        vectors = {cid: stored[h] for cid, h in hashes.items() if h in stored}
        to_embed = [c for c in chunks if c.id not in vectors]
        for i in range(0, len(to_embed), self.embed_batch_size):
            batch = to_embed[i : i + self.embed_batch_size]
            matrix = self.embedder.embed_documents([c.indexed_text for c in batch])
            vectors.update(zip((c.id for c in batch), matrix, strict=True))
        return vectors, len(to_embed)

    def _upsert(self, chunks: Sequence[Chunk], vectors: dict[str, Vector]) -> None:
        for i in range(0, len(chunks), self.embed_batch_size):
            batch = chunks[i : i + self.embed_batch_size]
            self.vectors.upsert(
                [c.id for c in batch],
                [c.doc_id for c in batch],
                np.stack([vectors[c.id] for c in batch]),
                [c.metadata for c in batch],
                [self.text_hash(c) for c in batch],
            )

    def ingest(self, documents: Iterable[Document], force: bool = False) -> IngestResult:
        """Chunk, embed and index documents. Re-ingesting a document id replaces it.

        Incremental by default: a document whose :meth:`fingerprint` matches the indexed
        copy is skipped (no write, the index generation does not move, so caches stay
        warm), and a changed document re-embeds only the chunks whose indexed text the
        index has no vector for. Documents that failed the check on load count as changed.
        ``force`` re-chunks and re-embeds everything.
        """
        docs = list(documents)
        seen: set[str] = set()
        for doc in docs:
            if doc.id in seen:
                raise ValueError(f"duplicate document id in batch: {doc.id!r}")
            seen.add(doc.id)
        prints = {doc.id: self.fingerprint(doc) for doc in docs}
        with self._lock:
            changed = [
                d for d in docs if force or d.id in self._damaged or self._fingerprints.get(d.id) != prints[d.id]
            ]
        unchanged = len(docs) - len(changed)
        if not changed:
            log.info("ingest: %d documents unchanged, nothing to do", unchanged)
            return IngestResult(documents=len(docs), chunks=0, replaced=0, unchanged=unchanged)

        # Chunking, vector lookups and embedding run outside the lock: they are the slow
        # part.
        new_chunks = [c for doc in changed for c in self.chunker.chunk(doc)]
        vectors, embedded = self._vectors_for(new_chunks, reuse=not force)

        with self._lock:
            replaced = [d.id for d in changed if d.id in self._doc_chunks]
            self._delete_locked(replaced)
            # A crash between a Qdrant write and the next save leaves vectors of documents this
            # index never recorded; clear them so none outlives the new version.
            known = set(replaced)
            self.vectors.delete_documents([d.id for d in changed if d.id not in known])
            self._upsert(new_chunks, vectors)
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
            embedded,
            len(new_chunks) - embedded,
        )
        return IngestResult(
            documents=len(docs),
            chunks=len(new_chunks),
            replaced=len(replaced),
            unchanged=unchanged,
            embedded=embedded,
            reused=len(new_chunks) - embedded,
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
            self._damaged.discard(d)
        self._generation += 1
        return len(doc_ids)

    # -- consistency ---------------------------------------------------------
    def audit(self) -> AuditReport:
        """Compare the vector store with the chunks: every chunk must have a vector of its
        own text, and a known document no others. Rows without a text hash (written by an
        older version) are trusted if the chunk id exists."""
        with self._lock:
            rows = self.vectors.rows()
            damaged: set[str] = set()
            for cid, chunk in self._chunks.items():
                row = rows.pop(cid, None)
                if row is None or (row.text_hash and row.text_hash != self.text_hash(chunk)):
                    damaged.add(chunk.doc_id)
            leftovers = [row.doc_id for row in rows.values()]
            damaged.update(d for d in leftovers if d in self._doc_chunks)
            unknown = sum(d not in self._doc_chunks for d in leftovers)
            return AuditReport(tuple(sorted(damaged)), unknown)

    def repair(self) -> RepairResult:
        """Rewrite the vectors of damaged documents from the stored chunks (the source
        documents are not needed), embedding only text that no stored vector covers."""
        with self._lock:
            report = self.audit()
            chunks = {d: [self._chunks[c] for c in self._doc_chunks[d]] for d in report.damaged}
        vectors, embedded = self._vectors_for([c for cs in chunks.values() for c in cs], reuse=True)
        with self._lock:
            # A document rewritten or deleted while we were embedding is already consistent.
            current = {
                d: cs
                for d, cs in chunks.items()
                if d in self._doc_chunks and [self._chunks[c] for c in self._doc_chunks[d]] == cs
            }
            if current:
                self.vectors.delete_documents(list(current))
                self._upsert([c for cs in current.values() for c in cs], vectors)
                self._generation += 1
            self._damaged.clear()
        return RepairResult(len(current), embedded, len(vectors) - embedded, report.unknown_vectors)

    # -- persistence ---------------------------------------------------------
    def save(self, directory: Path) -> None:
        """Persist chunks (and in-memory vectors) as one atomic snapshot.

        Data files get names unique to this save and ``manifest.json``, which names them, is
        replaced last. A crash at any point leaves the previous manifest and the files it
        names, so a load never mixes two saves. BM25 is rebuilt from chunks on load.
        """
        directory.mkdir(parents=True, exist_ok=True)
        suffix = f"-{uuid.uuid4().hex[:12]}"
        with self._lock:
            files = [f"chunks{suffix}.jsonl"]
            with durable_open(directory / files[0]) as fh:
                for chunk in self._chunks.values():
                    fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
            if isinstance(self.vectors, InMemoryVectorStore):
                files += self.vectors.save(directory, suffix)
            manifest = {
                "version": MANIFEST_VERSION,
                "embedder": self.embedder.name,
                "dim": self.embedder.dim,
                "chunker": self.chunker.name,
                "snapshot": suffix,
                "documents": dict(self._doc_chunks),
                "fingerprints": dict(self._fingerprints),
            }
            replace_durably(directory / "manifest.json", json.dumps(manifest, indent=2))
            for path in directory.iterdir():  # older snapshots, and leftovers of crashed saves
                if path.name not in files and _DATA_FILE.fullmatch(path.name):
                    path.unlink(missing_ok=True)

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
        suffix = str(manifest.get("snapshot", ""))  # "" before version 3: fixed file names
        with self._lock:
            with (directory / f"chunks{suffix}.jsonl").open(encoding="utf-8") as fh:
                chunks = [Chunk.from_dict(json.loads(line)) for line in fh if line.strip()]
            self._chunks = {c.id: c for c in chunks}
            # The chunk file decides which chunks exist. Before version 3 the two files were not
            # replaced together, so where they disagree the document's fingerprint is dropped.
            saved: dict[str, list[str]] = manifest["documents"]
            self._doc_chunks = {d: [] for d in saved}
            for c in chunks:
                self._doc_chunks.setdefault(c.doc_id, []).append(c.id)
            self._fingerprints = {
                d: str(fp)
                for d, fp in (manifest.get("fingerprints") or {}).items()
                if d in saved and saved[d] == self._doc_chunks[d]
            }
            self.bm25.add((c.id, c.indexed_text) for c in chunks)
            if isinstance(self.vectors, InMemoryVectorStore) and self.vectors.count() == 0:
                self.vectors = InMemoryVectorStore.load(
                    directory, self.embedder.dim, {c.id: c.metadata for c in chunks}, suffix
                )
            self._generation += 1
            report = self.audit()
            self._damaged = set(report.damaged)
        if report.damaged:
            log.warning(
                "vectors of %d of %d documents are missing or out of date; run `hybrid-rag repair` or re-ingest them",
                len(report.damaged),
                self.document_count,
            )
        if report.unknown_vectors:
            log.warning("vector store holds %d vectors of documents not in this index", report.unknown_vectors)
        return True
