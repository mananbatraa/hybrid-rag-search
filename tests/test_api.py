from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from hybrid_rag.api.app import create_app
from hybrid_rag.config import Settings
from hybrid_rag.generation.answer import AnswerGenerator
from hybrid_rag.generation.llm import LLMError, LLMRefusal, LLMResponse
from hybrid_rag.service import RagService, build_service
from tests.conftest import FakeLLM, ReverseReranker, StreamingFakeLLM

DOCS = [
    {
        "id": "raft",
        "title": "Raft",
        "text": "# Raft\n\n## Elections\n\nA candidate needs votes from a majority to become leader.",
        "metadata": {"team": "storage", "year": 2014, "tags": ["consensus"]},
    },
    {
        "id": "outbox",
        "title": "Outbox",
        "text": "# Outbox\n\nThe relay publishes outbox rows to the broker.",
        "metadata": {"team": "platform", "year": 2021, "tags": ["messaging"]},
    },
]


@pytest.fixture
def service(tmp_path: Path) -> RagService:
    return build_service(Settings(index_dir=tmp_path / "idx", chunk_size=50), with_llm=False)


@pytest.fixture
def client(service: RagService) -> TestClient:
    c = TestClient(create_app(service))
    assert c.post("/documents", json={"documents": DOCS}).status_code == 200
    return c


def test_health_and_stats(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    stats = client.get("/stats").json()
    assert stats["documents"] == 2 and stats["chunks"] == stats["vectors"] == 2
    assert stats["damaged_documents"] == 0
    assert stats["embedder"] == "hashing-512" and stats["chunker"] == "markdown"
    assert stats["reranker"] is None and stats["answering"] is False
    assert stats["retrieval"] == {
        "mode": "hybrid",
        "fusion": "rrf",
        "weights": {"bm25": 1.0, "dense": 1.0},
        "rrf_k": 60,
        "candidate_k": 50,
        "rerank": False,
        "rerank_top_n": 10,
        "adaptive": False,
        "adaptive_boost": 2.0,
    }


def test_fusion_defaults_come_from_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_FUSION", "weighted")
    monkeypatch.setenv("RAG_BM25_WEIGHT", "0.5")
    monkeypatch.setenv("RAG_DENSE_WEIGHT", "2")
    svc = build_service(Settings(_env_file=None, index_dir=tmp_path, persist=False), with_llm=False)
    c = TestClient(create_app(svc))
    assert c.post("/documents", json={"documents": DOCS}).status_code == 200
    retrieval = c.get("/stats").json()["retrieval"]
    assert retrieval["fusion"] == "weighted" and retrieval["weights"] == {"bm25": 0.5, "dense": 2.0}
    # A request can still pick the other fusion; the configured weights apply to it too.
    r = c.post("/search", json={"query": "leader majority", "fusion": "rrf"})
    assert r.status_code == 200 and r.json()["hits"][0]["doc_id"] == "raft"


def test_zero_weight_turns_a_retriever_off_in_fusion(tmp_path: Path) -> None:
    # With BM25 weighted 0, each fused RRF score is exactly the dense contribution
    # 1 / (rrf_k + dense rank), in dense order; with weight 1 BM25 would add to it.
    settings = Settings(_env_file=None, index_dir=tmp_path, persist=False, bm25_weight=0, cache_size=0)
    c = TestClient(create_app(build_service(settings, with_llm=False)))
    c.post("/documents", json={"documents": DOCS})
    fused = c.post("/search", json={"query": "relay broker"}).json()["hits"]
    dense = c.post("/search", json={"query": "relay broker", "mode": "dense"}).json()["hits"]
    assert [h["chunk_id"] for h in fused] == [h["chunk_id"] for h in dense]
    assert [h["score"] for h in fused] == pytest.approx([1 / (60 + rank) for rank in range(1, len(dense) + 1)])


def test_both_weights_zero_is_rejected() -> None:
    with pytest.raises(ValueError, match="cannot both be 0"):
        Settings(_env_file=None, bm25_weight=0, dense_weight=0)


def test_ingest_persists_and_replaces(client: TestClient, service: RagService) -> None:
    r = client.post("/documents", json={"documents": [{"id": "raft", "text": "Raft uses terms."}]})
    assert r.json() == {"documents": 1, "chunks": 1, "replaced": 1, "unchanged": 0, "embedded": 1, "reused": 0}
    assert len(list(service.settings.index_dir.glob("chunks-*.jsonl"))) == 1
    reloaded = build_service(service.settings, with_llm=False)
    assert reloaded.index.document_count == 2


def test_ingest_is_incremental_and_force_reembeds(client: TestClient, service: RagService) -> None:
    doc = {"id": "notes", "text": "# Notes\n\n## A\n\nAlpha section.\n\n## B\n\nBeta section.", "title": "Notes"}
    first = client.post("/documents", json={"documents": [doc]}).json()
    assert first["embedded"] == first["chunks"] == 2
    generation = service.index.generation
    again = client.post("/documents", json={"documents": [doc]}).json()
    assert again == {"documents": 1, "chunks": 0, "replaced": 0, "unchanged": 1, "embedded": 0, "reused": 0}
    assert service.index.generation == generation  # nothing written: caches stay valid
    edited = {**doc, "text": doc["text"].replace("Beta section.", "Beta section, revised.")}
    r = client.post("/documents", json={"documents": [edited]}).json()
    assert (r["replaced"], r["embedded"], r["reused"]) == (1, 1, 1)
    forced = client.post("/documents", json={"documents": [edited], "force": True}).json()
    assert (forced["unchanged"], forced["embedded"], forced["reused"]) == (0, 2, 0)


def test_ingest_validation(client: TestClient) -> None:
    assert client.post("/documents", json={"documents": []}).status_code == 422
    dup = {"documents": [{"id": "x", "text": "a"}, {"id": "x", "text": "b"}]}
    r = client.post("/documents", json=dup)
    assert r.status_code == 422 and "duplicate" in r.json()["detail"]


def test_search(client: TestClient) -> None:
    r = client.post("/search", json={"query": "who becomes leader", "k": 1})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "hybrid"
    hit = body["hits"][0]
    assert hit["doc_id"] == "raft" and hit["context"] == "Raft > Elections"
    assert hit["ref"] == "raft#elections" and hit["section"] == "Elections"
    assert hit["text"].startswith("A candidate")
    assert set(hit["ranks"]) <= {"bm25", "dense"}
    assert "Server-Timing" in r.headers


def test_search_modes_and_validation(client: TestClient) -> None:
    body = client.post("/search", json={"query": "relay broker", "mode": "bm25"}).json()
    assert body["mode"] == "bm25" and list(body["hits"][0]["ranks"]) == ["bm25"]
    assert client.post("/search", json={"query": "x", "mode": "magic"}).status_code == 422
    assert client.post("/search", json={"query": ""}).status_code == 422
    assert client.post("/search", json={"query": "x", "k": 0}).status_code == 422
    r = client.post("/search", json={"query": "x", "rerank": True})
    assert r.status_code == 400 and "reranking" in r.json()["detail"]


def test_search_with_reranker(client: TestClient, service: RagService) -> None:
    service.retriever.reranker = ReverseReranker()
    hits = client.post("/search", json={"query": "leader broker", "rerank": True}).json()["hits"]
    assert hits[0]["rerank_score"] is not None


def test_delete(client: TestClient) -> None:
    assert client.delete("/documents/raft").status_code == 204
    assert client.delete("/documents/raft").status_code == 404
    assert client.get("/stats").json()["documents"] == 1


def test_answer_requires_llm(client: TestClient) -> None:
    r = client.post("/answer", json={"question": "who leads?"})
    assert r.status_code == 503


def test_answer_with_citations(client: TestClient, service: RagService) -> None:
    llm = FakeLLM("A candidate needs a majority [1]. Bogus [5].")
    service.generator = AnswerGenerator(llm)
    r = client.post("/answer", json={"question": "what does a candidate need?", "k": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "A candidate needs a majority [1]. Bogus."
    assert body["grounded"] is True and body["model"] == "fake-model"
    assert body["citations"][0]["doc_id"] == "raft"
    assert body["invalid_citations"] == [5]
    assert len(body["sources"]) == 2
    # Section-aware: the cited chunk sits under "## Elections" in the raft fixture.
    cite = body["citations"][0]
    assert cite["ref"] == "raft#elections" and cite["anchor"] == "elections" and cite["section"] == "Elections"
    assert body["cited_sections"] == [
        {
            "ref": "raft#elections",
            "doc_id": "raft",
            "anchor": "elections",
            "title": "Raft",
            "section": "Elections",
            "citations": [1],
        }
    ]
    assert body["sources"][0]["ref"] == "raft#elections"


class _FailingLLM(FakeLLM):
    def __init__(self, exc: Exception) -> None:
        super().__init__()
        self.exc = exc

    def complete(self, system: str, prompt: str, max_tokens: int = 4096) -> LLMResponse:
        raise self.exc


@pytest.mark.parametrize(("exc", "status"), [(LLMRefusal("declined"), 422), (LLMError("down"), 502)])
def test_answer_errors(client: TestClient, service: RagService, exc: Exception, status: int) -> None:
    service.generator = AnswerGenerator(_FailingLLM(exc))
    assert client.post("/answer", json={"question": "leader?"}).status_code == status


def test_lifespan_builds_service_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path))
    monkeypatch.setenv("RAG_CHUNKER", "sentence")
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    with TestClient(create_app()) as c:
        stats = c.get("/stats").json()
    assert stats["chunker"] == "sentence" and stats["answering"] is False


def test_service_enables_llm_with_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    svc = build_service(Settings(index_dir=tmp_path, persist=False))
    assert svc.generator is not None
    svc_off = build_service(Settings(index_dir=tmp_path, persist=False), with_llm=False)
    with pytest.raises(RuntimeError, match="not configured"):
        svc_off.answer("q")


# -- metadata filters --------------------------------------------------------------


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_search_with_filter(client: TestClient, mode: str) -> None:
    q = {"query": "who becomes leader", "mode": mode}
    unfiltered = {h["doc_id"] for h in client.post("/search", json=q).json()["hits"]}
    assert "raft" in unfiltered
    for flt, expected in [
        ({"metadata": {"team": "platform"}}, {"outbox"}),
        ({"metadata": {"year": {"gte": 2015}}}, {"outbox"}),
        ({"metadata": {"tags": ["consensus", "nothing"]}}, {"raft"}),
        ({"doc_ids": ["raft"], "metadata": {"team": "platform"}}, set()),
    ]:
        hits = client.post("/search", json={**q, "filter": flt}).json()["hits"]
        assert {h["doc_id"] for h in hits} <= expected and {h["doc_id"] for h in hits} == expected & unfiltered


@pytest.mark.parametrize(
    "flt",
    [
        {"metadata": {"year": {"between": [1, 2]}}},
        {"metadata": {"year": {}}},
        {"metadata": {"team": []}},
        {"metadata": {"score": 0.5}},
        {"unknown": 1},
    ],
)
def test_search_filter_validation(client: TestClient, flt: dict[str, Any]) -> None:
    assert client.post("/search", json={"query": "x", "filter": flt}).status_code == 422


def test_stats_report_cache(client: TestClient) -> None:
    client.post("/search", json={"query": "leader"})
    client.post("/search", json={"query": "leader"})
    cache = client.get("/stats").json()["cache"]
    assert cache["hits"] >= 1 and cache["size"] >= 1 and cache["maxsize"] == 256


# -- streaming answers -------------------------------------------------------------


def _events(text: str) -> list[tuple[str, Any]]:
    out = []
    for frame in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in frame.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_answer_stream(client: TestClient, service: RagService) -> None:
    service.generator = AnswerGenerator(StreamingFakeLLM("A majority [1]. Bad [7].", piece=3))
    with client.stream("POST", "/answer/stream", json={"question": "what does a candidate need?", "k": 2}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        events = _events(r.read().decode())
    names = [e for e, _ in events]
    assert names[0] == "sources" and names[-1] == "done" and set(names[1:-1]) == {"delta"}
    assert "".join(d["text"] for e, d in events if e == "delta") == "A majority [1]. Bad [7]."
    done = events[-1][1]
    assert done["answer"] == "A majority [1]. Bad." and done["invalid_citations"] == [7]
    assert done["sources"] == events[0][1]
    assert events[0][1][0]["ref"] == "raft#elections"
    assert [c["ref"] for c in done["citations"]] == ["raft#elections"]
    assert done["cited_sections"][0]["citations"] == [1]


def test_answer_stream_with_filter(client: TestClient, service: RagService) -> None:
    llm = StreamingFakeLLM("Relay [1].")
    service.generator = AnswerGenerator(llm)
    body = {"question": "who becomes leader?", "filter": {"doc_ids": ["outbox"]}}
    with client.stream("POST", "/answer/stream", json=body) as r:
        events = _events(r.read().decode())
    assert {s["doc_id"] for s in events[0][1]} == {"outbox"}
    assert 'doc="raft"' not in llm.calls[0][1]


@pytest.mark.parametrize(("exc", "status"), [(LLMRefusal("declined"), 422), (LLMError("down"), 502)])
def test_answer_stream_error_event(client: TestClient, service: RagService, exc: Exception, status: int) -> None:
    service.generator = AnswerGenerator(StreamingFakeLLM("abcdefgh", piece=2, fail_after=(2, exc)))
    with client.stream("POST", "/answer/stream", json={"question": "leader?"}) as r:
        events = _events(r.read().decode())
    assert [e for e, _ in events] == ["sources", "delta", "delta", "error"]
    assert events[-1][1]["status"] == status


def test_answer_stream_requires_llm_and_validates(client: TestClient) -> None:
    assert client.post("/answer/stream", json={"question": "x"}).status_code == 503
    assert client.post("/answer/stream", json={"question": ""}).status_code == 422


def test_demo_page_is_served(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    page = r.text
    for endpoint in ('"/search"', '"/answer/stream"', '"/stats"'):
        assert endpoint in page
    assert "/" not in client.get("/openapi.json").json()["paths"]  # the demo is not an API route


def test_list_documents(client: TestClient) -> None:
    r = client.get("/documents")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 2
    assert [d["id"] for d in body["documents"]] == ["outbox", "raft"]
    raft = body["documents"][1]
    assert raft["title"] == "Raft" and raft["chunks"] == 1
    assert raft["sections"] == ["raft#elections"]
    assert raft["metadata"]["team"] == "storage"
    page = client.get("/documents", params={"limit": 1, "offset": 1}).json()
    assert page["total"] == 2 and [d["id"] for d in page["documents"]] == ["raft"]
    assert client.get("/documents", params={"limit": 0}).status_code == 422
    client.delete("/documents/raft")
    assert client.get("/documents").json()["total"] == 1
