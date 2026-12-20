"""Exact (brute-force) in-memory vector store backed by a numpy matrix.

Exact search is the right default below ~1M vectors on one machine: a 100k x 384
float32 matrix is ~150 MB and a matrix-vector product takes a few milliseconds.
Metadata filters are evaluated on a per-row payload and applied as a mask before
top-k selection (exact pre-filtering). Persists to ``vectors.npy`` + ``vector_ids.json``.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from hybrid_rag.embeddings import Matrix, Vector
from hybrid_rag.retrieval.filters import MetadataFilter


class InMemoryVectorStore:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._ids: list[str] = []
        self._doc_ids: list[str] = []
        self._meta: list[dict[str, Any]] = []
        self._pos: dict[str, int] = {}
        self._matrix: Matrix = np.zeros((0, dim), dtype=np.float32)
        self._lock = threading.RLock()

    def count(self) -> int:
        return len(self._ids)

    def upsert(
        self,
        ids: Sequence[str],
        doc_ids: Sequence[str],
        vectors: Matrix,
        metadata: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"expected (n, {self.dim}) vectors, got {vectors.shape}")
        metas: Sequence[Mapping[str, Any]] = metadata if metadata is not None else [{}] * len(ids)
        if not len(ids) == len(doc_ids) == len(vectors) == len(metas):
            raise ValueError("ids, doc_ids, vectors and metadata must have the same length")
        with self._lock:
            new_rows: list[tuple[str, str, Vector, dict[str, Any]]] = []
            for item_id, doc_id, vec, meta in zip(ids, doc_ids, vectors, metas, strict=True):
                if item_id in self._pos:
                    i = self._pos[item_id]
                    self._matrix[i] = vec
                    self._doc_ids[i] = doc_id
                    self._meta[i] = dict(meta)
                else:
                    self._pos[item_id] = len(self._ids) + len(new_rows)
                    new_rows.append((item_id, doc_id, vec, dict(meta)))
            if new_rows:
                self._ids.extend(r[0] for r in new_rows)
                self._doc_ids.extend(r[1] for r in new_rows)
                self._meta.extend(r[3] for r in new_rows)
                self._matrix = np.vstack([self._matrix, np.stack([r[2] for r in new_rows])])

    def delete_documents(self, doc_ids: Sequence[str]) -> None:
        drop = set(doc_ids)
        with self._lock:
            keep = [i for i, d in enumerate(self._doc_ids) if d not in drop]
            if len(keep) == len(self._ids):
                return
            self._ids = [self._ids[i] for i in keep]
            self._doc_ids = [self._doc_ids[i] for i in keep]
            self._meta = [self._meta[i] for i in keep]
            self._matrix = self._matrix[keep]
            self._pos = {item_id: i for i, item_id in enumerate(self._ids)}

    def get_vectors(self, ids: Sequence[str]) -> dict[str, Vector]:
        with self._lock:
            return {i: self._matrix[self._pos[i]].copy() for i in ids if i in self._pos}

    def search(self, query: Vector, k: int, flt: MetadataFilter | None = None) -> list[tuple[str, float]]:
        with self._lock:
            if k <= 0 or not self._ids:
                return []
            sims = self._matrix @ np.asarray(query, dtype=np.float32)
            if flt is not None:
                allowed = np.fromiter(
                    (flt.matches(d, m) for d, m in zip(self._doc_ids, self._meta, strict=True)),
                    dtype=bool,
                    count=len(self._ids),
                )
                candidates = np.flatnonzero(allowed)
                if candidates.size == 0:
                    return []
                sims_c = sims[candidates]
                k = min(k, candidates.size)
                top = candidates[np.argpartition(-sims_c, k - 1)[:k]]
            else:
                k = min(k, len(self._ids))
                top = np.argpartition(-sims, k - 1)[:k]
            order = sorted(top.tolist(), key=lambda i: (-float(sims[i]), self._ids[i]))
            return [(self._ids[i], float(sims[i])) for i in order]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with self._lock:
            np.save(directory / "vectors.npy", self._matrix)
            payload = {"ids": self._ids, "doc_ids": self._doc_ids, "metadata": self._meta}
            (directory / "vector_ids.json").write_text(json.dumps(payload))

    @classmethod
    def load(
        cls, directory: Path, dim: int, fallback_metadata: Mapping[str, Mapping[str, Any]] | None = None
    ) -> InMemoryVectorStore:
        """Load a saved store. ``fallback_metadata`` (chunk id -> metadata) fills in
        payloads for stores saved before metadata was persisted."""
        store = cls(dim)
        ids_path = directory / "vector_ids.json"
        if not ids_path.exists():
            return store
        meta = json.loads(ids_path.read_text())
        matrix = np.load(directory / "vectors.npy").astype(np.float32)
        if matrix.shape[1:] != (dim,):
            raise ValueError(f"stored vectors have dim {matrix.shape[1:]}, embedder has {dim}; re-ingest")
        metadata = meta.get("metadata")
        if metadata is None:  # saved before filters existed
            fb = fallback_metadata or {}
            metadata = [dict(fb.get(i, {})) for i in meta["ids"]]
        store.upsert(meta["ids"], meta["doc_ids"], matrix, metadata)
        return store
