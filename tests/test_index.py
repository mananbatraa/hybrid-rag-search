from __future__ import annotations

import json
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from hybrid_rag.embeddings import HashingEmbedder
from hybrid_rag.index import Index
from hybrid_rag.ingest.chunking import MarkdownChunker
from hybrid_rag.models import Document
from hybrid_rag.store.qdrant import QdrantVectorStore


def test_ingest_counts_and_consistency(index: Index) -> None:
    assert index.document_count == 3
    assert index.chunk_count == len(index.chunks()) == len(index.bm25) == index.vectors.count()
    assert index.document_ids() == ["bloom", "outbox", "raft"]
    chunk = index.chunks()[0]
    assert index.get(chunk.id) == chunk
    assert index.get("missing") is None


def test_reingest_replaces_document(index: Index) -> None:
    before = index.chunk_count
    result = index.ingest([Document("bloom", "Cuckoo filters support deletion.", title="Filters")])
    assert result.replaced == 1 and result.documents == 1
    assert index.document_count == 3
    texts = " ".join(c.text for c in index.chunks())
    assert "Cuckoo" in texts and "probabilistic set" not in texts
    assert index.chunk_count == before  # bloom had one chunk and still has one
    assert index.vectors.count() == index.chunk_count


def test_delete(index: Index) -> None:
    assert index.delete(["raft", "nope"]) == 1
    assert "raft" not in index.document_ids()
    assert all(c.doc_id != "raft" for c in index.chunks())
    assert index.bm25.search("candidate election", 5) == []
    assert index.vectors.count() == index.chunk_count
    assert index.delete(["raft"]) == 0


def test_duplicate_ids_in_batch_rejected(index: Index) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        index.ingest([Document("x", "a"), Document("x", "b")])


def test_empty_document_is_tracked() -> None:
    idx = Index(MarkdownChunker(), HashingEmbedder(32))
    res = idx.ingest([Document("blank", "   ")])
    assert res.chunks == 0 and idx.document_count == 1
    assert idx.delete(["blank"]) == 1


def test_document_summaries(index: Index) -> None:
    index.ingest([Document("blank", "  "), Document("tagged", "# T\n\nbody", title="T", metadata={"team": "x"})])
    summaries = {d.id: d for d in index.documents()}
    assert list(summaries) == ["blank", "bloom", "outbox", "raft", "tagged"]
    raft = summaries["raft"]
    assert raft.title == "Raft"
    assert raft.chunks == len([c for c in index.chunks() if c.doc_id == "raft"])
    assert raft.sections[0] in ("raft", "raft#elections")
    assert raft.sections[-1] == "raft#replication" and len(set(raft.sections)) == len(raft.sections)
    assert summaries["blank"].chunks == 0 and summaries["blank"].sections == ()
    assert summaries["tagged"].metadata == {"team": "x"}


def test_save_and_load_roundtrip(index: Index, tmp_path: Path) -> None:
    index.save(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["embedder"] == "hashing-256" and manifest["chunker"] == "markdown"
    fresh = Index(MarkdownChunker(size=40), HashingEmbedder(256))
    assert fresh.load(tmp_path)
    assert fresh.chunks() == index.chunks()
    assert fresh.vectors.count() == index.vectors.count()
    q = "relay publishes outbox rows"
    assert fresh.bm25.search(q, 3) == index.bm25.search(q, 3)
    qv = fresh.embedder.embed_query(q)
    assert fresh.vectors.search(qv, 3) == index.vectors.search(qv, 3)


def test_load_missing_returns_false(tmp_path: Path) -> None:
    assert not Index(MarkdownChunker(), HashingEmbedder(32)).load(tmp_path)


def test_load_with_other_embedder_fails(index: Index, tmp_path: Path) -> None:
    index.save(tmp_path)
    with pytest.raises(ValueError, match="re-ingest"):
        Index(MarkdownChunker(), HashingEmbedder(64)).load(tmp_path)


def test_index_with_qdrant_store(docs: list[Document]) -> None:
    emb = HashingEmbedder(64)
    idx = Index(MarkdownChunker(size=40), emb, QdrantVectorStore(QdrantClient(location=":memory:"), "c", emb.dim))
    idx.ingest(docs)
    assert idx.vectors.count() == idx.chunk_count
    top = idx.vectors.search(emb.embed_query("bloom filter false positives"), 1)[0][0]
    assert idx.get(top) is not None and idx.get(top).doc_id == "bloom"  # type: ignore[union-attr]
    idx.delete(["bloom"])
    assert idx.vectors.count() == idx.chunk_count
