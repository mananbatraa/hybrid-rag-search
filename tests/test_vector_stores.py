from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import QdrantClient

from hybrid_rag.embeddings import l2_normalize
from hybrid_rag.retrieval.filters import MetadataFilter
from hybrid_rag.store.base import VectorStore
from hybrid_rag.store.memory import InMemoryVectorStore
from hybrid_rag.store.qdrant import QdrantVectorStore, point_id

DIM = 8


def _vecs(*rows: list[float]) -> np.ndarray:
    return l2_normalize(np.array(rows, dtype=np.float32))


def _basis(i: int, noise: float = 0.0) -> list[float]:
    v = [noise] * DIM
    v[i] = 1.0
    return v


@pytest.fixture(params=["memory", "qdrant-local"])
def store(request: pytest.FixtureRequest) -> Iterator[VectorStore]:
    if request.param == "memory":
        yield InMemoryVectorStore(DIM)
    else:
        client = QdrantClient(location=":memory:")
        yield QdrantVectorStore(client, "test", DIM)
        client.close()


def test_upsert_search_order(store: VectorStore) -> None:
    store.upsert(["a", "b", "c"], ["d1", "d1", "d2"], _vecs(_basis(0), _basis(1), _basis(0, 0.3)))
    assert store.count() == 3
    results = store.search(_vecs(_basis(0))[0], 2)
    assert [r[0] for r in results] == ["a", "c"]
    assert results[0][1] == pytest.approx(1.0, abs=1e-5)


def test_upsert_replaces_existing_id(store: VectorStore) -> None:
    store.upsert(["a"], ["d1"], _vecs(_basis(0)))
    store.upsert(["a"], ["d1"], _vecs(_basis(1)))
    assert store.count() == 1
    assert store.search(_vecs(_basis(1))[0], 1)[0][1] == pytest.approx(1.0, abs=1e-5)


def test_get_vectors(store: VectorStore) -> None:
    vecs = _vecs(_basis(0), _basis(1, 0.2))
    store.upsert(["a", "b"], ["d1", "d2"], vecs)
    got = store.get_vectors(["b", "missing", "a", "b"])
    assert set(got) == {"a", "b"}
    np.testing.assert_allclose(got["a"], vecs[0], atol=1e-6)
    np.testing.assert_allclose(got["b"], vecs[1], atol=1e-6)
    assert got["a"].dtype == np.float32 and store.get_vectors([]) == {}
    store.delete_documents(["d1"])
    assert set(store.get_vectors(["a", "b"])) == {"b"}


def test_delete_documents(store: VectorStore) -> None:
    store.upsert(["a", "b", "c"], ["d1", "d2", "d1"], _vecs(_basis(0), _basis(1), _basis(2)))
    store.delete_documents(["d1"])
    assert store.count() == 1
    assert [r[0] for r in store.search(_vecs(_basis(0))[0], 5)] == ["b"]
    store.delete_documents([])
    store.delete_documents(["missing"])
    assert store.count() == 1


def test_search_edge_cases(store: VectorStore) -> None:
    assert store.search(_vecs(_basis(0))[0], 3) == []
    store.upsert(["a"], ["d"], _vecs(_basis(0)))
    assert store.search(_vecs(_basis(0))[0], 0) == []
    assert len(store.search(_vecs(_basis(0))[0], 10)) == 1


def test_length_mismatch_rejected(store: VectorStore) -> None:
    with pytest.raises(ValueError, match="same length"):
        store.upsert(["a", "b"], ["d"], _vecs(_basis(0), _basis(1)))


def test_memory_store_rejects_wrong_dim() -> None:
    with pytest.raises(ValueError, match="expected"):
        InMemoryVectorStore(4).upsert(["a"], ["d"], _vecs(_basis(0)))


def test_memory_store_save_load(tmp_path: Path) -> None:
    s = InMemoryVectorStore(DIM)
    s.upsert(["a", "b"], ["d1", "d2"], _vecs(_basis(0), _basis(1)))
    s.save(tmp_path)
    loaded = InMemoryVectorStore.load(tmp_path, DIM)
    assert loaded.count() == 2
    assert loaded.search(_vecs(_basis(1))[0], 1)[0][0] == "b"
    with pytest.raises(ValueError, match="re-ingest"):
        InMemoryVectorStore.load(tmp_path, DIM + 1)
    assert InMemoryVectorStore.load(tmp_path / "empty", DIM).count() == 0


def test_qdrant_collection_dim_mismatch() -> None:
    client = QdrantClient(location=":memory:")
    QdrantVectorStore(client, "c", DIM)
    QdrantVectorStore(client, "c", DIM)  # reopening with the same dim is fine
    with pytest.raises(ValueError, match="has dim 8"):
        QdrantVectorStore(client, "c", DIM * 2)


def test_point_id_is_stable_uuid() -> None:
    assert point_id("doc#1") == point_id("doc#1") != point_id("doc#2")
    uuid.UUID(point_id("doc#1"))


@pytest.mark.qdrant_server
@pytest.mark.skipif(not os.environ.get("RAG_TEST_QDRANT_URL"), reason="RAG_TEST_QDRANT_URL not set")
def test_qdrant_server_roundtrip() -> None:
    collection = f"test-{uuid.uuid4().hex[:8]}"
    store = QdrantVectorStore.from_url(os.environ["RAG_TEST_QDRANT_URL"], collection, DIM)
    try:
        store.upsert(
            [f"c{i}" for i in range(300)], ["d"] * 300, _vecs(*[_basis(i % DIM, 0.01 * i) for i in range(300)])
        )
        assert store.count() == 300
        assert store.search(_vecs(_basis(3))[0], 1)[0][0] == "c3"
        got = store.get_vectors([f"c{i}" for i in range(300)])  # more ids than one retrieve batch
        assert len(got) == 300 and float(np.dot(got["c3"], _vecs(_basis(3, 0.03))[0])) == pytest.approx(1.0, abs=1e-5)
        store.upsert(
            ["m0", "m1"],
            ["dm", "dm"],
            _vecs(_basis(3), _basis(3, 0.2)),
            [{"team": "eng", "year": 2020}, {"team": "ops", "year": 2024}],
        )
        hits = store.search(_vecs(_basis(3))[0], 5, MetadataFilter.build(None, {"year": {"gte": 2022}}))
        assert [c for c, _ in hits] == ["m1"]
        store.delete_documents(["d", "dm"])
        assert store.count() == 0
    finally:
        store.client.delete_collection(collection)
