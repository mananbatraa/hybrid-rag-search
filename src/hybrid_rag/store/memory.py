"""Exact (brute-force) in-memory vector store backed by a numpy matrix.

Exact search is the right default below ~1M vectors on one machine: a 100k x 384
float32 matrix is ~150 MB and a matrix-vector product takes a few milliseconds.
Persists to ``vectors.npy`` + ``vector_ids.json``.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from hybrid_rag.embeddings import Matrix, Vector


class InMemoryVectorStore:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._ids: list[str] = []
        self._doc_ids: list[str] = []
        self._pos: dict[str, int] = {}
        self._matrix: Matrix = np.zeros((0, dim), dtype=np.float32)
        self._lock = threading.RLock()

    def count(self) -> int:
        return len(self._ids)

    def upsert(self, ids: Sequence[str], doc_ids: Sequence[str], vectors: Matrix) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"expected (n, {self.dim}) vectors, got {vectors.shape}")
        if not len(ids) == len(doc_ids) == len(vectors):
            raise ValueError("ids, doc_ids and vectors must have the same length")
        with self._lock:
            new_rows: list[tuple[str, str, Vector]] = []
            for item_id, doc_id, vec in zip(ids, doc_ids, vectors, strict=True):
                if item_id in self._pos:
                    i = self._pos[item_id]
                    self._matrix[i] = vec
                    self._doc_ids[i] = doc_id
                else:
                    self._pos[item_id] = len(self._ids) + len(new_rows)
                    new_rows.append((item_id, doc_id, vec))
            if new_rows:
                self._ids.extend(r[0] for r in new_rows)
                self._doc_ids.extend(r[1] for r in new_rows)
                self._matrix = np.vstack([self._matrix, np.stack([r[2] for r in new_rows])])

    def delete_documents(self, doc_ids: Sequence[str]) -> None:
        drop = set(doc_ids)
        with self._lock:
            keep = [i for i, d in enumerate(self._doc_ids) if d not in drop]
            if len(keep) == len(self._ids):
                return
            self._ids = [self._ids[i] for i in keep]
            self._doc_ids = [self._doc_ids[i] for i in keep]
            self._matrix = self._matrix[keep]
            self._pos = {item_id: i for i, item_id in enumerate(self._ids)}

    def search(self, query: Vector, k: int) -> list[tuple[str, float]]:
        with self._lock:
            if k <= 0 or not self._ids:
                return []
            sims = self._matrix @ np.asarray(query, dtype=np.float32)
            k = min(k, len(self._ids))
            top = np.argpartition(-sims, k - 1)[:k]
            order = sorted(top.tolist(), key=lambda i: (-float(sims[i]), self._ids[i]))
            return [(self._ids[i], float(sims[i])) for i in order]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with self._lock:
            np.save(directory / "vectors.npy", self._matrix)
            (directory / "vector_ids.json").write_text(json.dumps({"ids": self._ids, "doc_ids": self._doc_ids}))

    @classmethod
    def load(cls, directory: Path, dim: int) -> InMemoryVectorStore:
        store = cls(dim)
        ids_path = directory / "vector_ids.json"
        if not ids_path.exists():
            return store
        meta = json.loads(ids_path.read_text())
        matrix = np.load(directory / "vectors.npy").astype(np.float32)
        if matrix.shape[1:] != (dim,):
            raise ValueError(f"stored vectors have dim {matrix.shape[1:]}, embedder has {dim}; re-ingest")
        store.upsert(meta["ids"], meta["doc_ids"], matrix)
        return store
