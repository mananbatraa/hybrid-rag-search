"""Vectors always belong to the text they are stored for: across races, crashes and restarts."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Collection
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import QdrantClient

from hybrid_rag.cli import main
from hybrid_rag.embeddings import Vector
from hybrid_rag.index import Index
from hybrid_rag.ingest.chunking import MarkdownChunker
from hybrid_rag.models import Document
from hybrid_rag.store.memory import InMemoryVectorStore
from hybrid_rag.store.qdrant import QdrantVectorStore
from tests.test_index import LONG, CountingEmbedder

DIM = 64
# A new first section shifts every later chunk id: guide#1 now holds what guide#0 held.
SHIFTED = LONG.replace("## Install", "## Before\n\nRead this first.\n\n## Install")


def _index(client: QdrantClient | None = None, embedder: CountingEmbedder | None = None) -> Index:
    emb = embedder or CountingEmbedder(DIM)
    return Index(MarkdownChunker(size=40), emb, QdrantVectorStore(client, "c", DIM) if client else None)


def _guide(text: str) -> Document:
    return Document("guide", text, title="Guide")


def assert_vectors_match_text(idx: Index) -> None:
    chunks = idx.chunks()
    want = CountingEmbedder(DIM).embed_documents([c.indexed_text for c in chunks])
    got = idx.vectors.get_vectors([c.id for c in chunks])
    assert got.keys() == {c.id for c in chunks} and idx.vectors.count() == len(chunks)
    for c, vec in zip(chunks, want, strict=True):
        np.testing.assert_allclose(got[c.id], vec, atol=1e-6, err_msg=c.id)


def _embedded(idx: Index) -> list[str]:
    assert isinstance(idx.embedder, CountingEmbedder)
    return idx.embedder.seen


def test_renamed_document_reuses_its_vectors() -> None:
    idx = _index()
    idx.ingest([Document("old/guide", LONG, title="Guide")])
    result = idx.ingest([Document("new/guide", LONG, title="Guide")])
    assert (result.replaced, result.embedded, result.reused) == (0, 0, 3)
    idx.delete(["old/guide"])
    assert_vectors_match_text(idx)


def test_text_hash_covers_the_model() -> None:
    a, b = _index(), Index(MarkdownChunker(size=40), CountingEmbedder(32))
    a.ingest([_guide(LONG)])
    chunk = a.chunks()[0]
    assert a.text_hash(chunk) != b.text_hash(chunk)


@pytest.mark.parametrize("backend", ["memory", "qdrant"])
def test_concurrent_rewrite_never_reuses_a_wrong_vector(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Another writer replaces the document after this ingest planned its reuse."""
    idx = _index(QdrantClient(location=":memory:") if backend == "qdrant" else None)
    idx.ingest([_guide(LONG)])
    store = idx.vectors
    real, raced = store.find_vectors, False

    def racing(hashes: Collection[str]) -> dict[str, Vector]:
        nonlocal raced
        if not raced:
            raced = True
            idx.ingest([_guide(SHIFTED)])
        return real(hashes)

    monkeypatch.setattr(store, "find_vectors", racing)
    idx.ingest([_guide(LONG + "\n\nOne more line.")])
    assert raced
    assert_vectors_match_text(idx)


def test_crash_between_vector_write_and_save(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Qdrant already holds the new version, the saved chunks are still the old one."""
    client = QdrantClient(location=":memory:")
    idx = _index(client)
    idx.ingest([_guide(LONG), Document("other", "Unrelated text.")])
    idx.save(tmp_path)
    idx.ingest([_guide(SHIFTED), Document("ghost", "Never saved.")])  # then the process dies

    restarted = _index(client)
    with caplog.at_level(logging.WARNING):
        assert restarted.load(tmp_path)
    assert restarted.damaged_documents == ["guide"]
    assert "hybrid-rag repair" in caplog.text and "1 vectors of documents not in this index" in caplog.text

    # Re-ingesting the *saved* version must not be skipped, and must not trust chunk ids.
    result = restarted.ingest([_guide(LONG), Document("other", "Unrelated text."), Document("ghost", "Short.")])
    assert result.unchanged == 1 and restarted.damaged_documents == []
    assert_vectors_match_text(restarted)


def test_shorter_version_of_unsaved_document_leaves_no_vectors_behind() -> None:
    client = QdrantClient(location=":memory:")
    _index(client).ingest([_guide(LONG)])  # three chunks, never saved
    idx = _index(client)
    idx.ingest([_guide("# Guide\n\nJust one chunk.")])
    assert idx.chunk_count == 1
    assert_vectors_match_text(idx)


def test_repair_embeds_only_what_is_missing(tmp_path: Path) -> None:
    client = QdrantClient(location=":memory:")
    idx = _index(client)
    idx.ingest([_guide(LONG), Document("other", "Unrelated text.")])
    idx.save(tmp_path)
    idx.ingest([_guide(LONG.replace("Set the port.", "Set the host.")), Document("ghost", "Never saved.")])

    restarted = _index(client)
    restarted.load(tmp_path)
    generation = restarted.generation
    result = restarted.repair()
    assert (result.documents, result.embedded, result.reused, result.unknown_vectors) == (1, 1, 2, 1)
    assert _embedded(restarted) == ["Guide > Configure\nSet the port."]
    assert restarted.damaged_documents == [] and restarted.generation > generation
    assert restarted.vectors.get_vectors(["ghost#0"])  # not ours to delete
    restarted.vectors.delete_documents(["ghost"])
    assert_vectors_match_text(restarted)
    assert restarted.ingest([_guide(LONG)]).unchanged == 1  # repaired documents are skipped again
    assert restarted.repair().documents == 0


def test_wiped_vector_store_is_repaired_from_chunks(tmp_path: Path) -> None:
    idx = _index(QdrantClient(location=":memory:"))
    idx.ingest([_guide(LONG), Document("blank", "  ")])
    idx.save(tmp_path)
    fresh = _index(QdrantClient(location=":memory:"))
    fresh.load(tmp_path)
    assert fresh.damaged_documents == ["guide"]
    assert fresh.repair().embedded == 3
    assert_vectors_match_text(fresh)


def test_repair_skips_documents_changed_meanwhile(monkeypatch: pytest.MonkeyPatch) -> None:
    idx = _index()
    idx.ingest([_guide(LONG), Document("other", "Unrelated text.")])
    idx.vectors.delete_documents(["guide", "other"])
    real = idx.vectors.find_vectors

    def racing(hashes: Collection[str]) -> dict[str, Vector]:
        monkeypatch.setattr(idx.vectors, "find_vectors", real)
        idx.ingest([_guide(SHIFTED)])
        return real(hashes)

    monkeypatch.setattr(idx.vectors, "find_vectors", racing)
    assert idx.repair().documents == 1  # "other"; the new guide is left as its writer made it
    assert_vectors_match_text(idx)


def _data_files(directory: Path) -> set[str]:
    return {p.name for p in directory.iterdir()}


def test_save_keeps_one_snapshot_and_other_files(tmp_path: Path) -> None:
    (tmp_path / "chunks-notes.jsonl").write_text("mine")
    idx = _index()
    for text in (LONG, SHIFTED):
        idx.ingest([_guide(text)])
        idx.save(tmp_path)
    suffix = json.loads((tmp_path / "manifest.json").read_text())["snapshot"]
    assert _data_files(tmp_path) == {
        "manifest.json",
        "chunks-notes.jsonl",
        f"chunks{suffix}.jsonl",
        f"vectors{suffix}.npy",
        f"vector_ids{suffix}.json",
    }


@pytest.mark.parametrize("crash_at", range(1, 6))
def test_crash_during_save_leaves_a_loadable_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, crash_at: int
) -> None:
    """Die at each fsync of a save in turn: loading gives one version, never a mix."""
    idx = _index()
    idx.ingest([_guide(LONG)])
    idx.save(tmp_path)
    old = idx.chunks()
    idx.ingest([_guide(SHIFTED)])
    new = idx.chunks()

    class Crash(BaseException):
        pass

    calls, real = 0, os.fsync

    def fsync(fd: int) -> None:
        nonlocal calls
        calls += 1
        if calls == crash_at:
            raise Crash
        real(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    with pytest.raises(Crash):
        idx.save(tmp_path)
    monkeypatch.undo()

    loaded = _index()
    assert loaded.load(tmp_path)
    assert loaded.chunks() == old and loaded.damaged_documents == []
    assert_vectors_match_text(loaded)
    idx.save(tmp_path)  # the next save commits and clears the leftovers
    assert len(_data_files(tmp_path)) == 4
    again = _index()
    again.load(tmp_path)
    assert again.chunks() == new
    assert_vectors_match_text(again)


def _write_version_2(idx: Index, directory: Path) -> None:
    """The layout written before snapshots: fixed file names and no text hashes."""
    idx.save(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    suffix = manifest.pop("snapshot")
    manifest["version"] = 2
    (directory / "manifest.json").write_text(json.dumps(manifest))
    for stem, ext in (("chunks", "jsonl"), ("vectors", "npy"), ("vector_ids", "json")):
        (directory / f"{stem}{suffix}.{ext}").rename(directory / f"{stem}.{ext}")
    ids = json.loads((directory / "vector_ids.json").read_text())
    del ids["text_hashes"]
    (directory / "vector_ids.json").write_text(json.dumps(ids))


def test_version_2_index_loads_and_is_upgraded(tmp_path: Path) -> None:
    idx = _index()
    idx.ingest([_guide(LONG)])
    _write_version_2(idx, tmp_path)
    old = _index()
    assert old.load(tmp_path)
    assert old.chunks() == idx.chunks() and old.damaged_documents == []
    assert old.ingest([_guide(LONG)]).unchanged == 1
    old.save(tmp_path)
    assert "chunks.jsonl" not in _data_files(tmp_path) and len(_data_files(tmp_path)) == 4
    # Vectors without a hash cannot be proven to match a text, so an edit embeds the document once.
    assert old.ingest([_guide(SHIFTED)]).embedded == 4
    assert_vectors_match_text(old)


def test_torn_version_2_save_is_detected(tmp_path: Path) -> None:
    """Old saves could mix files: new chunks, but the previous manifest and vectors."""
    idx = _index()
    idx.ingest([_guide(LONG)])
    _write_version_2(idx, tmp_path)
    idx.ingest([_guide(SHIFTED)])
    lines = [json.dumps(c.to_dict()) for c in idx.chunks()]
    (tmp_path / "chunks.jsonl").write_text("\n".join(lines) + "\n")
    torn = _index()
    torn.load(tmp_path)
    assert torn.damaged_documents == ["guide"]
    assert torn.documents()[0].chunks == 4
    assert torn.ingest([_guide(LONG)]).unchanged == 0
    assert_vectors_match_text(torn)


def test_memory_store_ignores_files_of_different_saves(tmp_path: Path) -> None:
    store = InMemoryVectorStore(DIM)
    store.upsert(["a"], ["d"], np.ones((1, DIM), dtype=np.float32), None, ["h"])
    store.save(tmp_path)
    assert InMemoryVectorStore.load(tmp_path, DIM).rows() == {"a": ("d", "h")}
    np.save(tmp_path / "vectors.npy", np.ones((2, DIM), dtype=np.float32))
    assert InMemoryVectorStore.load(tmp_path, DIM).count() == 0


def test_repair_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    src, index_dir = tmp_path / "docs", tmp_path / "index"
    src.mkdir()
    (src / "a.md").write_text("# A\n\nAlpha is the first letter.\n")
    monkeypatch.setenv("RAG_INDEX_DIR", str(index_dir))
    assert main(["ingest", str(src)]) == 0
    assert main(["repair", "--check"]) == 0
    assert "0 of 1 documents damaged" in capsys.readouterr().out
    next(index_dir.glob("vectors-*.npy")).unlink()
    assert main(["repair", "--check"]) == 1
    assert "1 of 1 documents damaged\n  a.md" in capsys.readouterr().out
    assert main(["repair"]) == 0
    assert "repaired 1 of 1 documents: 1 chunks embedded, 0 vectors reused" in capsys.readouterr().out
    assert main(["repair", "--check"]) == 0  # the repair was saved
