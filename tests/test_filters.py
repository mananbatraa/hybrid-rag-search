from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from qdrant_client import QdrantClient

from hybrid_rag.embeddings import HashingEmbedder, l2_normalize
from hybrid_rag.index import Index
from hybrid_rag.ingest.chunking import MarkdownChunker
from hybrid_rag.models import Document
from hybrid_rag.retrieval.filters import MetadataFilter, Range, parse_cli_filter
from hybrid_rag.retrieval.hybrid import HybridRetriever, RetrievalConfig, SearchMode
from hybrid_rag.store.base import VectorStore
from hybrid_rag.store.memory import InMemoryVectorStore
from hybrid_rag.store.qdrant import QdrantVectorStore


def _f(doc_ids: list[str] | None = None, **meta: Any) -> MetadataFilter:
    flt = MetadataFilter.build(doc_ids, meta)
    assert flt is not None
    return flt


# -- semantics ------------------------------------------------------------------


def test_empty_filter_is_none() -> None:
    assert MetadataFilter.build(None, {}) is None
    assert MetadataFilter.build() is None


def test_equality_any_of_and_list_fields() -> None:
    assert _f(team="eng").matches("d", {"team": "eng"})
    assert not _f(team="eng").matches("d", {"team": "ops"})
    assert _f(team=["eng", "ops"]).matches("d", {"team": "ops"})
    # list-valued field: any element may match
    assert _f(tags="raft").matches("d", {"tags": ["consensus", "raft"]})
    assert not _f(tags="paxos").matches("d", {"tags": ["consensus", "raft"]})
    # missing key never matches
    assert not _f(team="eng").matches("d", {})


def test_bool_and_int_are_distinct() -> None:
    assert _f(flag=True).matches("d", {"flag": True})
    assert not _f(flag=True).matches("d", {"flag": 1})
    assert not _f(n=1).matches("d", {"n": True})
    assert _f(n=1).matches("d", {"n": 1})


def test_ranges() -> None:
    flt = _f(year={"gte": 2020, "lt": 2025})
    assert flt.matches("d", {"year": 2020}) and flt.matches("d", {"year": 2024.5})
    assert not flt.matches("d", {"year": 2025}) and not flt.matches("d", {"year": 2019})
    assert not flt.matches("d", {"year": "2021"})  # strings are not numbers
    assert not flt.matches("d", {"year": True})  # nor are booleans
    assert _f(score={"gt": 0.5}).matches("d", {"score": [0.1, 0.9]})


def test_conditions_are_anded_with_doc_ids() -> None:
    flt = _f(["a", "b"], team="eng")
    assert flt.matches("a", {"team": "eng"})
    assert not flt.matches("c", {"team": "eng"})
    assert not flt.matches("a", {"team": "ops"})
    assert _f(["a"]).matches("a", {})


@pytest.mark.parametrize(
    ("meta", "match"),
    [
        ({"x": {"between": 1}}, "unknown range operator"),
        ({"x": {}}, "at least one"),
        ({"x": {"gt": "1"}}, "must be a number"),
        ({"x": []}, "empty value list"),
        ({"x": 1.5}, "string, integer or boolean"),
        ({"x": [None]}, "string, integer or boolean"),
        ({"": "a"}, "invalid metadata key"),
    ],
)
def test_build_validation(meta: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        MetadataFilter.build(None, meta)


def test_range_requires_a_bound() -> None:
    with pytest.raises(ValueError, match="at least one"):
        Range()


def test_round_trip_and_hashable() -> None:
    flt = _f(["b", "a"], team=["eng", "ops"], year={"gte": 2020})
    assert flt.to_dict() == {"doc_ids": ["a", "b"], "metadata": {"team": ["eng", "ops"], "year": {"gte": 2020.0}}}
    assert MetadataFilter.build(flt.to_dict()["doc_ids"], flt.to_dict()["metadata"]) == flt
    assert hash(flt) == hash(_f(["a", "b"], year={"gte": 2020}, team=["eng", "ops"]))


def test_parse_cli_filter() -> None:
    flt = parse_cli_filter(["team=eng", "team=ops", "year>=2020", "year<2025", "doc_id=raft", "draft=false"])
    assert flt == _f(["raft"], team=["eng", "ops"], year={"gte": 2020, "lt": 2025}, draft=False)
    assert parse_cli_filter([]) is None
    assert parse_cli_filter(["n=3"]) == _f(n=3)
    with pytest.raises(ValueError, match="key=value"):
        parse_cli_filter(["nonsense"])
    with pytest.raises(ValueError, match="cannot mix"):
        parse_cli_filter(["year=2020", "year>2019"])


# -- vector stores: in-memory and Qdrant agree with the reference semantics ------

DIM = 6
TEAMS = ["eng", "ops", "data"]


@pytest.fixture(params=["memory", "qdrant-local"])
def store(request: pytest.FixtureRequest) -> Iterator[VectorStore]:
    if request.param == "memory":
        yield InMemoryVectorStore(DIM)
    else:
        client = QdrantClient(location=":memory:")
        yield QdrantVectorStore(client, "filters", DIM)
        client.close()


def _rows(n: int, seed: int = 0) -> tuple[list[str], list[str], np.ndarray, list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    ids = [f"c{i}" for i in range(n)]
    doc_ids = [f"d{i // 2}" for i in range(n)]
    vecs = l2_normalize(rng.normal(size=(n, DIM)).astype(np.float32))
    metas: list[dict[str, Any]] = [
        {"team": TEAMS[i % 3], "year": 2018 + i % 8, "tags": ["even" if i % 2 == 0 else "odd", f"t{i % 4}"]}
        for i in range(n)
    ]
    return ids, doc_ids, vecs, metas


def test_store_prefilters_before_top_k(store: VectorStore) -> None:
    ids, doc_ids, vecs, metas = _rows(30)
    store.upsert(ids, doc_ids, vecs, metas)
    flt = _f(team="data", year={"gte": 2022})
    expected = {i for i, d, m in zip(ids, doc_ids, metas, strict=True) if flt.matches(d, m)}
    got = store.search(vecs[0], 100, flt)
    assert {cid for cid, _ in got} == expected  # every match is reachable, not just those in the global top-k
    assert len(store.search(vecs[0], 2, flt)) == 2
    assert store.search(vecs[0], 5, _f(team="nobody")) == []


def test_store_filter_by_doc_ids_and_tags(store: VectorStore) -> None:
    ids, doc_ids, vecs, metas = _rows(12)
    store.upsert(ids, doc_ids, vecs, metas)
    assert {c for c, _ in store.search(vecs[0], 50, _f(["d1", "d4"]))} == {"c2", "c3", "c8", "c9"}
    odd = {c for c, _ in store.search(vecs[0], 50, _f(tags="odd"))}
    assert odd == {f"c{i}" for i in range(1, 12, 2)}


def test_store_metadata_updates_on_upsert(store: VectorStore) -> None:
    ids, doc_ids, vecs, metas = _rows(4)
    store.upsert(ids, doc_ids, vecs, metas)
    store.upsert(["c0"], ["d0"], vecs[:1], [{"team": "new"}])
    assert [c for c, _ in store.search(vecs[0], 5, _f(team="new"))] == ["c0"]


def test_store_metadata_length_mismatch(store: VectorStore) -> None:
    ids, doc_ids, vecs, metas = _rows(3)
    with pytest.raises(ValueError, match="same length"):
        store.upsert(ids, doc_ids, vecs, metas[:2])


_cond = st.one_of(
    st.sampled_from([*TEAMS, "none"]).map(lambda t: ("team", t)),
    st.lists(st.sampled_from(TEAMS), min_size=1, max_size=3, unique=True).map(lambda t: ("team", t)),
    st.sampled_from(["even", "odd", "t0", "t3"]).map(lambda t: ("tags", t)),
    st.tuples(st.sampled_from(["gt", "gte", "lt", "lte"]), st.integers(2016, 2027)).map(
        lambda r: ("year", {r[0]: r[1]})
    ),
)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    conds=st.dictionaries(st.sampled_from(["a", "b", "c"]), _cond, max_size=3),
    docs=st.none() | st.lists(st.sampled_from([f"d{i}" for i in range(8)]), max_size=4),
)
def test_qdrant_translation_matches_reference(conds: dict[str, tuple[str, Any]], docs: list[str] | None) -> None:
    """Property: the native Qdrant filter selects exactly what ``MetadataFilter.matches`` does."""
    meta = dict(conds.values())
    flt = MetadataFilter.build(docs, meta)
    if flt is None or (flt.doc_ids is not None and not flt.doc_ids):
        return
    ids, doc_ids, vecs, metas = _rows(16, seed=3)
    expected = {i for i, d, m in zip(ids, doc_ids, metas, strict=True) if flt.matches(d, m)}
    memory = InMemoryVectorStore(DIM)
    memory.upsert(ids, doc_ids, vecs, metas)
    client = QdrantClient(location=":memory:")
    try:
        qdrant = QdrantVectorStore(client, "prop", DIM)
        qdrant.upsert(ids, doc_ids, vecs, metas)
        assert {c for c, _ in memory.search(vecs[1], 100, flt)} == expected
        assert {c for c, _ in qdrant.search(vecs[1], 100, flt)} == expected
    finally:
        client.close()


def test_memory_store_persists_metadata(tmp_path: Path) -> None:
    ids, doc_ids, vecs, metas = _rows(6)
    store = InMemoryVectorStore(DIM)
    store.upsert(ids, doc_ids, vecs, metas)
    store.save(tmp_path)
    loaded = InMemoryVectorStore.load(tmp_path, DIM)
    assert loaded.search(vecs[0], 10, _f(team="eng")) == store.search(vecs[0], 10, _f(team="eng"))


def test_memory_store_loads_legacy_files_with_fallback(tmp_path: Path) -> None:
    ids, doc_ids, vecs, metas = _rows(4)
    np.save(tmp_path / "vectors.npy", vecs)
    (tmp_path / "vector_ids.json").write_text(json.dumps({"ids": ids, "doc_ids": doc_ids}))  # pre-metadata format
    loaded = InMemoryVectorStore.load(tmp_path, DIM, dict(zip(ids, metas, strict=True)))
    assert {c for c, _ in loaded.search(vecs[0], 10, _f(team="eng"))} == {"c0", "c3"}
    assert InMemoryVectorStore.load(tmp_path, DIM).search(vecs[0], 10, _f(team="eng")) == []


# -- end to end through the index and hybrid retriever ---------------------------


def _corpus() -> list[Document]:
    topics = ["leader election", "log replication", "snapshots", "membership changes"]
    docs = []
    for i in range(12):
        team = TEAMS[i % 3]
        docs.append(
            Document(
                f"doc{i}",
                f"# Raft {topics[i % 4]}\n\nRaft consensus notes about {topics[i % 4]} written by the {team} team.",
                title=f"Raft {i}",
                metadata={"team": team, "year": 2019 + i % 6},
            )
        )
    return docs


@pytest.mark.parametrize("mode", list(SearchMode))
def test_hybrid_search_respects_filter(mode: SearchMode) -> None:
    index = Index(MarkdownChunker(size=80), HashingEmbedder(128))
    index.ingest(_corpus())
    retriever = HybridRetriever(index, RetrievalConfig(mode=mode, candidate_k=3))
    flt = _f(team="ops", year={"gte": 2020})
    hits = retriever.search("raft leader election", 10, flt=flt)
    expected = {d.id for d in _corpus() if flt.matches(d.id, d.metadata)}
    assert expected == {"doc1", "doc4", "doc7", "doc10"}
    assert {h.chunk.doc_id for h in hits} == expected


def test_hybrid_returns_k_matches_even_when_top_results_are_filtered_out() -> None:
    index = Index(MarkdownChunker(size=80), HashingEmbedder(128))
    docs = [Document(f"hot{i}", "raft raft raft leader election raft", metadata={"team": "eng"}) for i in range(10)]
    docs += [Document(f"cold{i}", f"leader notes {i}", metadata={"team": "ops"}) for i in range(3)]
    index.ingest(docs)
    retriever = HybridRetriever(index, RetrievalConfig(candidate_k=5))
    hits = retriever.search("raft leader election", 3, flt=_f(team="ops"))
    assert sorted(h.chunk.doc_id for h in hits) == ["cold0", "cold1", "cold2"]


def test_empty_doc_id_allow_list_returns_nothing(index: Index) -> None:
    flt = MetadataFilter(doc_ids=frozenset())
    assert HybridRetriever(index).search("raft", 5, flt=flt) == []


def test_index_reload_keeps_filters_working(tmp_path: Path) -> None:
    index = Index(MarkdownChunker(size=80), HashingEmbedder(128))
    index.ingest(_corpus())
    index.save(tmp_path)
    reloaded = Index(MarkdownChunker(size=80), HashingEmbedder(128))
    assert reloaded.load(tmp_path)
    flt = _f(team="data")
    for mode in SearchMode:
        hits = HybridRetriever(reloaded, RetrievalConfig(mode=mode)).search("raft", 20, flt=flt)
        assert hits and {h.chunk.metadata["team"] for h in hits} == {"data"}
