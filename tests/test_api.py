from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hybrid_rag.api.app import create_app
from hybrid_rag.config import Settings
from hybrid_rag.generation.answer import AnswerGenerator
from hybrid_rag.generation.llm import LLMError, LLMRefusal, LLMResponse
from hybrid_rag.service import RagService, build_service
from tests.conftest import FakeLLM, ReverseReranker

DOCS = [
    {"id": "raft", "title": "Raft", "text": "# Raft\n\nA candidate needs votes from a majority to become leader."},
    {"id": "outbox", "title": "Outbox", "text": "# Outbox\n\nThe relay publishes outbox rows to the broker."},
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
    assert stats["embedder"] == "hashing-512" and stats["chunker"] == "markdown"
    assert stats["reranker"] is None and stats["answering"] is False


def test_ingest_persists_and_replaces(client: TestClient, service: RagService) -> None:
    r = client.post("/documents", json={"documents": [{"id": "raft", "text": "Raft uses terms."}]})
    assert r.json() == {"documents": 1, "chunks": 1, "replaced": 1}
    assert (service.settings.index_dir / "chunks.jsonl").exists()
    reloaded = build_service(service.settings, with_llm=False)
    assert reloaded.index.document_count == 2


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
    assert hit["doc_id"] == "raft" and hit["context"] == "Raft"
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
