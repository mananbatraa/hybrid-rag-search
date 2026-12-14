from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import strategies as st

from hybrid_rag.api.app import create_app
from hybrid_rag.cli import main
from hybrid_rag.config import Settings
from hybrid_rag.embeddings import HashingEmbedder
from hybrid_rag.eval.dataset import load_beir
from hybrid_rag.eval.retrieval import EvalConfig, EvalResult, queries_by_route, route_table
from hybrid_rag.index import Index
from hybrid_rag.ingest.chunking import MarkdownChunker
from hybrid_rag.ingest.loaders import load_directory
from hybrid_rag.retrieval.hybrid import Fusion, HybridRetriever, RetrievalConfig, SearchCache, SearchMode
from hybrid_rag.retrieval.routing import Route, content_tokens, is_identifier, route_query
from hybrid_rag.service import build_service
from tests.conftest import HANDBOOK


@pytest.mark.parametrize(
    "token",
    [
        "SQLSTATE",
        "40001",
        "429",
        "serialization_failure",
        "max.poll.interval.ms",
        "prevLogIndex",
        "InstallSnapshot",
        "XFetch",
        "BM25",
        "k1",
        "X25519",
        "RS256",
        "Retry-After",
        "Idempotency-Key",
        "G-Counter",
        "OR-Set",
        "DLQ",
        "ERR_CONN_RESET",
        "fsync_v2",
    ],
)
def test_identifier_like_tokens(token: str) -> None:
    assert is_identifier(token)


@pytest.mark.parametrize(
    "token",
    ["leader", "Raft", "How", "I", "B-tree", "size-tiered", "exactly-once", "60", "2024s", "traceparent"],
)
def test_ordinary_words_are_not_identifiers(token: str) -> None:
    # "2024s" has letters and digits, so it *is* identifier-like; keep the list honest.
    assert is_identifier(token) is (token == "2024s")


def test_content_tokens_keep_case_and_drop_stopwords() -> None:
    assert content_tokens("what does SQLSTATE 40001 mean?") == ["SQLSTATE", "40001", "mean"]
    assert content_tokens("the max.poll.interval.ms.") == ["max.poll.interval.ms"]


@pytest.mark.parametrize(
    ("query", "route"),
    [
        ("what does SQLSTATE 40001 serialization_failure mean", Route.LEXICAL),
        ("prevLogIndex prevLogTerm consistency check", Route.LEXICAL),
        ("429 Too Many Requests Retry-After header", Route.LEXICAL),
        ("two doctors both go off call because each saw the other was on call", Route.SEMANTIC),
        ("how do I stop all my clients from retrying at the same moment", Route.SEMANTIC),
        ("traceparent header format", Route.BALANCED),  # short keyword query, no identifiers
        ("replay messages from the DLQ after fixing the bug", Route.BALANCED),  # 1 identifier in 6 words
        ("", Route.BALANCED),
        ("the of and", Route.BALANCED),
    ],
)
def test_route_examples(query: str, route: Route) -> None:
    assert route_query(query, {}).route is route


def test_route_multiplies_the_favoured_weight_only() -> None:
    base = {"bm25": 0.5, "dense": 3.0}
    lexical = route_query("SQLSTATE 40001", base, boost=2.5)
    assert lexical.weights == {"bm25": 1.25, "dense": 3.0}
    assert lexical.identifiers == ("SQLSTATE", "40001") and lexical.content_words == 2
    semantic = route_query("merge edits from offline devices automatically", base, boost=2.5)
    assert semantic.weights == {"bm25": 0.5, "dense": 7.5}
    assert base == {"bm25": 0.5, "dense": 3.0}  # not mutated
    assert route_query("leader election", {}).weights == {"bm25": 1.0, "dense": 1.0}


def test_a_retriever_switched_off_stays_off() -> None:
    assert route_query("SQLSTATE 40001", {"bm25": 0.0, "dense": 1.0}).weights["bm25"] == 0.0
    assert route_query("merge edits from offline devices", {"bm25": 1.0, "dense": 0.0}).weights["dense"] == 0.0


def test_boost_below_one_is_rejected() -> None:
    with pytest.raises(ValueError, match="boost"):
        route_query("x", {}, boost=0.5)
    with pytest.raises(ValueError, match="adaptive_boost"):
        RetrievalConfig(adaptive=True, adaptive_boost=0.9)


@given(
    st.text(alphabet=st.characters(categories=("L", "N", "Zs", "Pd", "Pc", "Po")), max_size=80),
    st.floats(min_value=0, max_value=5),
    st.floats(min_value=0, max_value=5),
    st.floats(min_value=1, max_value=4),
)
def test_route_scales_at_most_one_weight_by_boost(query: str, wb: float, wd: float, boost: float) -> None:
    r = route_query(query, {"bm25": wb, "dense": wd}, boost)
    assert r == route_query(query, {"bm25": wb, "dense": wd}, boost)  # deterministic
    expected = {
        Route.LEXICAL: {"bm25": wb * boost, "dense": wd},
        Route.SEMANTIC: {"bm25": wb, "dense": wd * boost},
        Route.BALANCED: {"bm25": wb, "dense": wd},
    }[r.route]
    assert r.weights == expected
    assert set(r.identifiers) <= set(content_tokens(query))


@pytest.fixture(scope="module")
def handbook_index() -> Index:
    idx = Index(MarkdownChunker(size=160), HashingEmbedder(512))
    idx.ingest(load_directory(HANDBOOK / "docs"))
    return idx


@pytest.mark.parametrize("fusion", list(Fusion))
@pytest.mark.parametrize(
    "query",
    [
        "what does SQLSTATE 40001 serialization_failure mean",  # lexical
        "two doctors both go off call because each saw the other was on call",  # semantic
        "traceparent header format",  # balanced
    ],
)
def test_adaptive_search_equals_search_with_the_routed_weights(
    handbook_index: Index, fusion: Fusion, query: str
) -> None:
    base = RetrievalConfig(fusion=fusion, weights={"bm25": 1.0, "dense": 0.7})
    adaptive = base.with_overrides(adaptive=True, adaptive_boost=3.0)
    retriever = HybridRetriever(handbook_index)
    routed = retriever.route(query, adaptive)
    assert routed is not None
    expected = retriever.search(query, 10, base.with_overrides(weights=routed.weights))
    got = retriever.search(query, 10, adaptive)
    assert [(h.chunk.id, h.score) for h in got] == [(h.chunk.id, h.score) for h in expected]
    if routed.route is not Route.BALANCED:
        # The tilt is real: the same query with the base weights is scored differently.
        plain = retriever.search(query, 10, base)
        assert [h.score for h in plain] != [h.score for h in got]


def test_route_is_none_unless_adaptive_hybrid(index: Index) -> None:
    r = HybridRetriever(index)
    assert r.route("SQLSTATE 40001") is None
    assert r.route("SQLSTATE 40001", RetrievalConfig(mode=SearchMode.BM25, adaptive=True)) is None
    assert r.route("SQLSTATE 40001", RetrievalConfig(adaptive=True)) is not None


def test_cache_does_not_mix_adaptive_and_plain_results(index: Index) -> None:
    cache = SearchCache(16)
    r = HybridRetriever(index, cache=cache)
    r.search("AppendEntries RPCs leader", 3)
    r.search("AppendEntries RPCs leader", 3, RetrievalConfig(adaptive=True))
    r.search("AppendEntries RPCs leader", 3, RetrievalConfig(adaptive=True, adaptive_boost=3.0))
    assert (cache.misses, cache.hits) == (3, 0)
    r.search("AppendEntries RPCs leader", 3, RetrievalConfig(adaptive=True))
    assert cache.hits == 1
    # With routing off the boost is irrelevant, so it must not split the cache.
    assert RetrievalConfig(adaptive_boost=3.0).cache_key() == RetrievalConfig().cache_key()


def test_api_reports_the_route_and_honours_the_setting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_ADAPTIVE_FUSION", "true")
    monkeypatch.setenv("RAG_ADAPTIVE_BOOST", "3")
    svc = build_service(Settings(_env_file=None, index_dir=tmp_path, persist=False), with_llm=False)
    c = TestClient(create_app(svc))
    docs = [{"id": d.id, "text": d.text, "title": d.title} for d in load_directory(HANDBOOK / "docs")]
    assert c.post("/documents", json={"documents": docs}).status_code == 200
    retrieval = c.get("/stats").json()["retrieval"]
    assert retrieval["adaptive"] is True and retrieval["adaptive_boost"] == 3.0

    body = c.post("/search", json={"query": "SQLSTATE 40001 serialization_failure"}).json()
    assert body["route"] == {
        "route": "lexical",
        "identifiers": ["SQLSTATE", "40001", "serialization_failure"],
        "weights": {"bm25": 3.0, "dense": 1.0},
    }
    assert body["hits"][0]["doc_id"] == "isolation-anomalies.md"
    # A request can switch routing off, and non-hybrid modes never route.
    assert c.post("/search", json={"query": "SQLSTATE 40001", "adaptive": False}).json()["route"] is None
    assert c.post("/search", json={"query": "SQLSTATE 40001", "mode": "bm25"}).json()["route"] is None


def test_api_route_is_off_by_default(tmp_path: Path) -> None:
    svc = build_service(Settings(_env_file=None, index_dir=tmp_path, persist=False), with_llm=False)
    c = TestClient(create_app(svc))
    c.post("/documents", json={"documents": [{"id": "a", "text": "# A\n\nleader election"}]})
    assert c.post("/search", json={"query": "leader"}).json()["route"] is None
    routed = c.post("/search", json={"query": "merge edits from offline devices", "adaptive": True}).json()
    assert routed["route"]["route"] == "semantic" and routed["route"]["weights"] == {"bm25": 1.0, "dense": 2.0}


def test_adaptive_boost_setting_is_validated() -> None:
    with pytest.raises(ValueError, match="adaptive_boost"):
        Settings(_env_file=None, adaptive_boost=0.5)


def test_cli_search_prints_the_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / "index"))
    assert main(["ingest", str(HANDBOOK / "docs")]) == 0
    capsys.readouterr()
    assert main(["search", "prevLogIndex prevLogTerm consistency check", "-k", "1", "--adaptive"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("route: lexical (bm25 x2, dense x1) identifiers ['prevLogIndex', 'prevLogTerm']")
    assert "raft-log-replication.md" in out
    assert main(["search", "prevLogIndex", "-k", "1"]) == 0
    assert "route:" not in capsys.readouterr().out


def test_handbook_routes_and_route_table() -> None:
    dataset = load_beir(HANDBOOK)
    groups = queries_by_route(dataset.judged_queries)
    assert {g: len(ids) for g, ids in groups.items()} == {"lexical": 13, "semantic": 44, "balanced": 11}
    # Every keyword-style query that is all identifiers routes lexical; no paraphrase does.
    assert {"q01", "q07", "q19"} <= set(groups["lexical"])
    assert {"q21", "q22", "q27"} <= set(groups["semantic"])

    def result(name: str, score: float) -> EvalResult:
        per_query = {q: {"ndcg@10": score} for q in dataset.judged_queries}
        return EvalResult(EvalConfig(name), {"ndcg@10": score}, 0.0, 0.0, per_query)

    table = route_table([result("A", 0.5), result("B", 0.75)], groups)
    lines = table.splitlines()
    assert lines[0] == "| Configuration (ndcg@10) | lexical (13) | semantic (44) | balanced (11) | all |"
    assert lines[3] == "| B | **0.750** | **0.750** | **0.750** | **0.750** |"


def test_eval_cli_reports_route_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "res"
    assert main(["eval", "--dataset", str(HANDBOOK), "--out", str(out)]) == 0
    md = out.with_suffix(".md").read_text()
    assert "by query route (adaptive fusion router)" in md
    assert "| Hybrid (RRF, adaptive) |" in md
    data = json.loads(out.with_suffix(".json").read_text())
    assert data["routes"] == {"lexical": 13, "semantic": 44, "balanced": 11}
