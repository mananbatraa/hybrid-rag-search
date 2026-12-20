from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from qdrant_client import QdrantClient

from hybrid_rag.embeddings import HashingEmbedder, Matrix
from hybrid_rag.index import Index
from hybrid_rag.ingest.chunking import MarkdownChunker
from hybrid_rag.models import Document
from hybrid_rag.retrieval.filters import MetadataFilter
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


class CountingEmbedder(HashingEmbedder):
    """Hashing embedder that records every text it embeds."""

    def __init__(self, dim: int) -> None:
        super().__init__(dim)
        self.seen: list[str] = []

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        self.seen.extend(texts)
        return super().embed_documents(texts)


LONG = "# Guide\n\n## Install\n\nRun the installer.\n\n## Configure\n\nSet the port.\n\n## Run\n\nStart the server."


def _counting_index(store: str = "memory") -> tuple[Index, CountingEmbedder]:
    emb = CountingEmbedder(64)
    vectors = QdrantVectorStore(QdrantClient(location=":memory:"), "c", emb.dim) if store == "qdrant" else None
    return Index(MarkdownChunker(size=40), emb, vectors), emb


def test_unchanged_document_is_skipped(index: Index, docs: list[Document]) -> None:
    generation, chunks = index.generation, index.chunks()
    result = index.ingest(docs)
    assert (result.documents, result.unchanged, result.chunks, result.replaced, result.embedded) == (3, 3, 0, 0, 0)
    assert index.generation == generation and index.chunks() == chunks


def test_fingerprint_covers_title_metadata_and_chunker() -> None:
    idx = Index(MarkdownChunker(size=40), HashingEmbedder(32))
    base = Document("d", "Some text.", title="T", metadata={"team": "a", "year": 2026})
    fp = idx.fingerprint(base)
    assert fp == idx.fingerprint(Document("d", "Some text.", title="T", metadata={"year": 2026, "team": "a"}))
    assert fp != idx.fingerprint(Document("d", "Some text!", title="T", metadata=base.metadata))
    assert fp != idx.fingerprint(Document("d", "Some text.", title="U", metadata=base.metadata))
    assert fp != idx.fingerprint(Document("d", "Some text.", title="T", metadata={"team": "b", "year": 2026}))
    assert fp != Index(MarkdownChunker(size=41), HashingEmbedder(32)).fingerprint(base)


@pytest.mark.parametrize("store", ["memory", "qdrant"])
def test_edit_reembeds_only_changed_chunks(store: str) -> None:
    idx, emb = _counting_index(store)
    idx.ingest([Document("guide", LONG, title="Guide")])
    assert len(emb.seen) == idx.chunk_count == 3
    before = {c.indexed_text: idx.vectors.get_vectors([c.id])[c.id] for c in idx.chunks()}
    emb.seen.clear()
    edited = LONG.replace("Set the port.", "Set the port and the host.")
    result = idx.ingest([Document("guide", edited, title="Guide")])
    assert (result.replaced, result.chunks, result.embedded, result.reused) == (1, 3, 1, 2)
    assert emb.seen == ["Guide > Configure\nSet the port and the host."]
    # Reused vectors are the stored ones; the index matches a from-scratch build exactly.
    fresh, _ = _counting_index()
    fresh.ingest([Document("guide", edited, title="Guide")])
    assert idx.chunks() == fresh.chunks()
    for c in idx.chunks():
        got = idx.vectors.get_vectors([c.id])[c.id]
        np.testing.assert_allclose(got, fresh.vectors.get_vectors([c.id])[c.id], atol=1e-6)
        if c.indexed_text in before:
            np.testing.assert_allclose(got, before[c.indexed_text], atol=1e-6)
    assert idx.vectors.count() == idx.chunk_count == len(idx.bm25)


def test_metadata_change_rewrites_payloads_without_embedding() -> None:
    idx, emb = _counting_index()
    idx.ingest([Document("guide", LONG, title="Guide", metadata={"team": "a"})])
    emb.seen.clear()
    result = idx.ingest([Document("guide", LONG, title="Guide", metadata={"team": "b"})])
    assert (result.unchanged, result.embedded, result.reused) == (0, 0, 3)
    hits = idx.vectors.search(idx.embedder.embed_query("port"), 5, MetadataFilter.build(metadata={"team": "b"}))
    assert len(hits) == 3 and all(c.metadata == {"team": "b"} for c in idx.chunks())


def test_force_reembeds_everything() -> None:
    idx, emb = _counting_index()
    idx.ingest([Document("guide", LONG, title="Guide")])
    emb.seen.clear()
    result = idx.ingest([Document("guide", LONG, title="Guide")], force=True)
    assert (result.unchanged, result.replaced, result.embedded, result.reused) == (0, 1, 3, 0)
    assert idx.vectors.count() == idx.chunk_count == 3


def test_mixed_batch_and_new_documents() -> None:
    idx, emb = _counting_index()
    idx.ingest([Document("a", "Alpha text."), Document("b", "Beta text.")])
    emb.seen.clear()
    result = idx.ingest([Document("a", "Alpha text."), Document("b", "Beta, changed."), Document("c", "Gamma.")])
    assert (result.documents, result.unchanged, result.replaced, result.chunks) == (3, 1, 1, 2)
    assert sorted(emb.seen) == ["Beta, changed.", "Gamma."]
    assert idx.document_ids() == ["a", "b", "c"]


def test_delete_forgets_fingerprint() -> None:
    idx, emb = _counting_index()
    doc = Document("guide", LONG, title="Guide")
    idx.ingest([doc])
    idx.delete(["guide"])
    emb.seen.clear()
    result = idx.ingest([doc])
    assert result.unchanged == 0 and result.embedded == 3  # deleted vectors are gone, so nothing to reuse


def test_fingerprints_persist_and_v1_manifest_loads(index: Index, docs: list[Document], tmp_path: Path) -> None:
    index.save(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["version"] == 2 and set(manifest["fingerprints"]) == {"bloom", "outbox", "raft"}
    fresh = Index(MarkdownChunker(size=40), HashingEmbedder(256))
    fresh.load(tmp_path)
    assert fresh.ingest(docs).unchanged == 3
    # An index saved before fingerprints existed: documents count as changed once, but
    # every chunk's text is the same, so all vectors are reused and nothing is embedded.
    del manifest["fingerprints"]
    manifest["version"] = 1
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    old = Index(MarkdownChunker(size=40), HashingEmbedder(256))
    old.load(tmp_path)
    result = old.ingest(docs)
    assert (result.unchanged, result.embedded, result.reused) == (0, 0, result.chunks)
    assert old.ingest(docs).unchanged == 3


@settings(max_examples=40, deadline=None)
@given(
    sections=st.lists(
        st.sampled_from(["alpha beta", "gamma delta", "epsilon", "zeta eta theta"]), min_size=1, max_size=5
    ),
    edits=st.lists(
        st.sampled_from(["alpha beta", "gamma delta", "epsilon", "iota kappa", "lambda"]), min_size=1, max_size=5
    ),
)
def test_incremental_equals_rebuild(sections: list[str], edits: list[str]) -> None:
    """Whatever the edit, an incrementally updated index equals one built from scratch."""

    def doc(parts: list[str]) -> Document:
        return Document("d", "\n\n".join(f"## S{i}\n\n{p} words here." for i, p in enumerate(parts)), title="D")

    idx, emb = _counting_index()
    idx.ingest([doc(sections)])
    old_texts = {c.indexed_text for c in idx.chunks()}
    emb.seen.clear()
    idx.ingest([doc(edits)])
    fresh, _ = _counting_index()
    fresh.ingest([doc(edits)])
    assert idx.chunks() == fresh.chunks()
    assert not set(emb.seen) & old_texts  # never re-embeds text it already had
    ids = [c.id for c in fresh.chunks()]
    got, want = idx.vectors.get_vectors(ids), fresh.vectors.get_vectors(ids)
    assert got.keys() == want.keys() and all(np.array_equal(got[i], want[i]) for i in ids)
    q = "gamma delta words"
    assert idx.bm25.search(q, 5) == fresh.bm25.search(q, 5)
