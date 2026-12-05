from __future__ import annotations

import numpy as np
import pytest

from hybrid_rag.embeddings import Embedder, HashingEmbedder, l2_normalize, make_embedder


def test_hashing_embedder_is_deterministic_and_normalised() -> None:
    e = HashingEmbedder(128)
    a = e.embed_documents(["raft leader election", "bloom filter"])
    b = e.embed_documents(["raft leader election", "bloom filter"])
    assert a.shape == (2, 128) and a.dtype == np.float32
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1.0, rtol=1e-5)
    np.testing.assert_allclose(e.embed_query("raft leader election"), a[0])


def test_similar_texts_are_closer() -> None:
    e = HashingEmbedder(512)
    q = e.embed_query("leader elections in raft")
    near, far = e.embed_documents(["raft elects a leader", "kafka consumer offsets"])
    assert float(q @ near) > float(q @ far)


def test_empty_inputs() -> None:
    e = HashingEmbedder(64)
    assert e.embed_documents([]).shape == (0, 64)
    np.testing.assert_array_equal(e.embed_query(""), np.zeros(64, dtype=np.float32))


def test_protocol_and_factory() -> None:
    e = make_embedder("hashing", dim=32)
    assert isinstance(e, Embedder)
    assert e.name == "hashing-32" and e.dim == 32
    with pytest.raises(ValueError, match="unknown embedder"):
        make_embedder("word2vec")
    with pytest.raises(ValueError, match="dim"):
        HashingEmbedder(0)


def test_l2_normalize_handles_zero_rows() -> None:
    m = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    np.testing.assert_allclose(m, [[0.6, 0.8], [0.0, 0.0]])
