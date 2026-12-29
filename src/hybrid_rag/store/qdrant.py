"""Qdrant-backed vector store (HNSW, cosine). Works against a server or ``:memory:``.

Each point's payload holds ``chunk_id``, ``doc_id``, ``text_hash`` (which text the vector
embeds) and the document metadata under ``metadata``; :class:`MetadataFilter` is translated to a native Qdrant filter so
filtering happens inside the HNSW search (filterable HNSW), not after it.
"""

from __future__ import annotations

import uuid
import warnings
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from hybrid_rag.embeddings import Matrix, Vector
from hybrid_rag.retrieval.filters import MetadataFilter
from hybrid_rag.store.base import StoredRow

_NAMESPACE = uuid.UUID("6f1c3a52-4d0b-4b8e-9a77-1c2f0e9d8b31")


def point_id(chunk_id: str) -> str:
    """Qdrant ids must be UUIDs or integers; derive a stable UUID from the chunk id."""
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


def to_qdrant_filter(flt: MetadataFilter) -> qm.Filter:
    must: list[qm.Condition] = []
    if flt.doc_ids is not None:
        # An empty allow-list must match nothing; MatchAny([]) would be rejected.
        must.append(qm.FieldCondition(key="doc_id", match=qm.MatchAny(any=sorted(flt.doc_ids) or [""])))
    for key, values in flt.equals:
        field = f"metadata.{key}"
        if len(values) == 1:
            must.append(qm.FieldCondition(key=field, match=qm.MatchValue(value=values[0])))
        elif all(isinstance(v, str) for v in values) or all(
            isinstance(v, int) and not isinstance(v, bool) for v in values
        ):
            must.append(qm.FieldCondition(key=field, match=qm.MatchAny(any=list(values))))
        else:  # mixed types: OR of single-value matches
            should: list[qm.Condition] = [qm.FieldCondition(key=field, match=qm.MatchValue(value=v)) for v in values]
            must.append(qm.Filter(should=should))
    for key, rng in flt.ranges:
        must.append(
            qm.FieldCondition(key=f"metadata.{key}", range=qm.Range(gt=rng.gt, gte=rng.gte, lt=rng.lt, lte=rng.lte))
        )
    return qm.Filter(must=must)


class QdrantVectorStore:
    def __init__(self, client: QdrantClient, collection: str, dim: int, batch_size: int = 256) -> None:
        self.client = client
        self.collection = collection
        self.dim = dim
        self.batch_size = batch_size
        self._ensure_collection()

    @classmethod
    def from_url(cls, url: str, collection: str, dim: int, api_key: str | None = None) -> QdrantVectorStore:
        client = QdrantClient(location=":memory:") if url == ":memory:" else QdrantClient(url=url, api_key=api_key)
        return cls(client, collection, dim)

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            info = self.client.get_collection(self.collection)
            params = info.config.params.vectors
            size = params.size if isinstance(params, qm.VectorParams) else None
            if size is not None and size != self.dim:
                raise ValueError(
                    f"collection {self.collection!r} has dim {size}, embedder has {self.dim}; "
                    "use another collection or re-create it"
                )
        else:
            self.client.create_collection(
                self.collection,
                vectors_config=qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE),
            )
        # Speeds up delete-by-document and lookup-by-text on a server. Idempotent, and run for
        # existing collections too, which may predate an index. Local mode warns it is a no-op.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for key in ("doc_id", "text_hash"):
                self.client.create_payload_index(self.collection, key, qm.PayloadSchemaType.KEYWORD)

    def count(self) -> int:
        return int(self.client.count(self.collection, exact=True).count)

    def upsert(
        self,
        ids: Sequence[str],
        doc_ids: Sequence[str],
        vectors: Matrix,
        metadata: Sequence[Mapping[str, Any]] | None = None,
        text_hashes: Sequence[str] | None = None,
    ) -> None:
        metas: Sequence[Mapping[str, Any]] = metadata if metadata is not None else [{}] * len(ids)
        hashes = text_hashes if text_hashes is not None else [""] * len(ids)
        if not len(ids) == len(doc_ids) == len(vectors) == len(metas) == len(hashes):
            raise ValueError("ids, doc_ids, vectors, metadata and text_hashes must have the same length")
        for start in range(0, len(ids), self.batch_size):
            end = start + self.batch_size
            points = [
                qm.PointStruct(
                    id=point_id(cid),
                    vector=vec.tolist(),
                    payload={"chunk_id": cid, "doc_id": did, "text_hash": text_hash, "metadata": dict(meta)},
                )
                for cid, did, vec, meta, text_hash in zip(
                    ids[start:end],
                    doc_ids[start:end],
                    vectors[start:end],
                    metas[start:end],
                    hashes[start:end],
                    strict=True,
                )
            ]
            self.client.upsert(self.collection, points=points, wait=True)

    def delete_documents(self, doc_ids: Sequence[str]) -> None:
        if not doc_ids:
            return
        flt = qm.Filter(must=[qm.FieldCondition(key="doc_id", match=qm.MatchAny(any=list(doc_ids)))])
        self.client.delete(self.collection, points_selector=qm.FilterSelector(filter=flt), wait=True)

    def get_vectors(self, ids: Sequence[str]) -> dict[str, Vector]:
        out: dict[str, Vector] = {}
        unique = list(dict.fromkeys(ids))
        for start in range(0, len(unique), self.batch_size):
            batch = unique[start : start + self.batch_size]
            points = self.client.retrieve(
                self.collection, ids=[point_id(c) for c in batch], with_payload=["chunk_id"], with_vectors=True
            )
            for p in points:
                vec = p.vector
                if isinstance(vec, list) and (p.payload or {}).get("chunk_id") is not None:
                    out[str((p.payload or {})["chunk_id"])] = np.asarray(vec, dtype=np.float32)
        return out

    def find_vectors(self, text_hashes: Collection[str]) -> dict[str, Vector]:
        out: dict[str, Vector] = {}
        unique = sorted(set(text_hashes) - {""})
        for start in range(0, len(unique), self.batch_size):
            batch = set(unique[start : start + self.batch_size])
            flt = qm.Filter(must=[qm.FieldCondition(key="text_hash", match=qm.MatchAny(any=sorted(batch)))])
            offset: Any = None
            while True:  # several chunks can share one text, so a batch may span pages
                points, offset = self.client.scroll(
                    self.collection,
                    scroll_filter=flt,
                    limit=self.batch_size,
                    offset=offset,
                    with_payload=["text_hash"],
                    with_vectors=True,
                )
                for p in points:
                    if isinstance(p.vector, list):
                        out[str((p.payload or {})["text_hash"])] = np.asarray(p.vector, dtype=np.float32)
                if offset is None or batch <= out.keys():
                    break
        return out

    def rows(self) -> dict[str, StoredRow]:
        out: dict[str, StoredRow] = {}
        offset: Any = None
        while True:
            points, offset = self.client.scroll(
                self.collection,
                limit=5000,
                offset=offset,
                with_payload=["chunk_id", "doc_id", "text_hash"],
                with_vectors=False,
            )
            for p in points:
                payload = p.payload or {}
                if "chunk_id" in payload:
                    out[str(payload["chunk_id"])] = StoredRow(
                        str(payload.get("doc_id", "")), str(payload.get("text_hash") or "")
                    )
            if offset is None:
                return out

    def search(self, query: Vector, k: int, flt: MetadataFilter | None = None) -> list[tuple[str, float]]:
        if k <= 0:
            return []
        res = self.client.query_points(
            self.collection,
            query=query.tolist(),
            query_filter=to_qdrant_filter(flt) if flt is not None else None,
            limit=k,
            with_payload=["chunk_id"],
        )
        return [(str((p.payload or {})["chunk_id"]), float(p.score)) for p in res.points]
