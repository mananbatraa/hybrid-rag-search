"""Real embedding and reranker models (downloads from Hugging Face). Run in CI with RAG_TEST_MODELS=1."""

from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(os.environ.get("RAG_TEST_MODELS") != "1", reason="set RAG_TEST_MODELS=1 to download models"),
]


def test_fastembed_embedder_semantics() -> None:
    from hybrid_rag.embeddings import FastEmbedEmbedder

    e = FastEmbedEmbedder("BAAI/bge-small-en-v1.5")
    assert e.dim == 384
    docs = e.embed_documents(["The automobile would not start this morning.", "Bloom filters have false positives."])
    np.testing.assert_allclose(np.linalg.norm(docs, axis=1), 1.0, rtol=1e-4)
    q = e.embed_query("my car is broken")
    assert float(q @ docs[0]) > float(q @ docs[1])  # vocabulary mismatch BM25 cannot bridge


def test_cross_encoder_reranker() -> None:
    from hybrid_rag.retrieval.rerank import CrossEncoderReranker

    r = CrossEncoderReranker("Xenova/ms-marco-MiniLM-L-6-v2")
    scores = r.score(
        "how does raft elect a leader",
        ["Kafka consumer groups commit offsets.", "Raft followers become candidates and request votes."],
    )
    assert scores[1] > scores[0]
    assert r.score("q", []) == []
