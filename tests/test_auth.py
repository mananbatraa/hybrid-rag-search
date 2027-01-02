"""API keys: authentication, roles, and the document scope of a key."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import strategies as st

from hybrid_rag.api.app import create_app
from hybrid_rag.api.auth import Keyring, Role, create_key, hash_key, read_key_file
from hybrid_rag.cli import main
from hybrid_rag.config import Settings
from hybrid_rag.generation.answer import AnswerGenerator
from hybrid_rag.models import Document
from hybrid_rag.retrieval.filters import MetadataFilter, combine
from hybrid_rag.retrieval.hybrid import SearchMode
from hybrid_rag.service import RagService, build_service
from tests.conftest import StreamingFakeLLM

DOCS = [
    Document("faq", "# FAQ\n\nRefunds take five days.", title="FAQ", metadata={"audience": "public"}),
    Document("runbook", "# Runbook\n\nRefunds stuck? Restart.", title="Runbook", metadata={"audience": "support"}),
    Document("payroll", "# Payroll\n\nRefunds for salaries.", title="Payroll", metadata={"audience": "hr"}),
    Document("untagged", "# Draft\n\nRefunds nobody labelled.", title="Draft"),
]
SCOPE = {"metadata": {"audience": ["public", "support"]}}
VISIBLE = {"faq", "runbook"}


@pytest.fixture
def keys(tmp_path: Path) -> dict[str, str]:
    path = tmp_path / "keys.json"
    return {
        "writer": create_key(path, "ingest-job", Role.WRITER),
        "reader": create_key(path, "analyst", Role.READER),
        "scoped": create_key(path, "support-bot", Role.READER, SCOPE),
    }


@pytest.fixture(params=["memory", "qdrant"])
def service(request: pytest.FixtureRequest, tmp_path: Path, keys: dict[str, str]) -> RagService:
    settings = Settings(
        _env_file=None,
        index_dir=tmp_path / "idx",
        api_keys_file=tmp_path / "keys.json",
        vector_store=request.param,
        qdrant_url=":memory:",
    )
    svc = build_service(settings, with_llm=False)
    svc.index.ingest(DOCS)
    return svc


@pytest.fixture
def client(service: RagService) -> TestClient:
    return TestClient(create_app(service))


def _auth(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


REQUESTS: list[tuple[str, str, Any]] = [
    ("GET", "/stats", None),
    ("GET", "/documents", None),
    ("POST", "/documents", {"documents": [{"id": "new", "text": "hello"}]}),
    ("DELETE", "/documents/faq", None),
    ("POST", "/search", {"query": "refunds"}),
    ("POST", "/answer", {"question": "refunds"}),
    ("POST", "/answer/stream", {"question": "refunds"}),
]


@pytest.mark.parametrize(("method", "path", "body"), REQUESTS)
def test_every_data_route_needs_a_valid_key(client: TestClient, method: str, path: str, body: Any) -> None:
    for headers in ({}, _auth("rag_wrong"), {"Authorization": "Basic abc"}):
        r = client.request(method, path, json=body, headers=headers)
        assert r.status_code == 401 and r.headers["WWW-Authenticate"] == "Bearer"


def test_no_data_route_is_missing_from_the_list_above(client: TestClient) -> None:
    public = {("GET", "/healthz")}
    listed = {(m, "/documents/{doc_id}" if p.startswith("/documents/") else p) for m, p, _ in REQUESTS}
    spec = client.get("/openapi.json").json()["paths"]
    assert {(m.upper(), p) for p, ops in spec.items() for m in ops} - public == listed


def test_health_and_demo_page_stay_public(client: TestClient) -> None:
    assert client.get("/healthz").status_code == 200
    assert client.get("/").status_code == 200


def test_only_writers_change_the_index(client: TestClient, keys: dict[str, str]) -> None:
    new = {"documents": [{"id": "new", "text": "hello"}]}
    for who in ("reader", "scoped"):
        assert client.post("/documents", json=new, headers=_auth(keys[who])).status_code == 403
        assert client.delete("/documents/faq", headers=_auth(keys[who])).status_code == 403
    assert client.post("/documents", json=new, headers=_auth(keys["writer"])).status_code == 200
    assert client.delete("/documents/new", headers=_auth(keys["writer"])).status_code == 204


@pytest.mark.parametrize("mode", [m.value for m in SearchMode])
def test_scoped_key_only_finds_its_documents(client: TestClient, keys: dict[str, str], mode: str) -> None:
    def search(who: str, **extra: Any) -> set[str]:
        body = {"query": "refunds", "mode": mode, "k": 20, **extra}
        r = client.post("/search", json=body, headers=_auth(keys[who]))
        assert r.status_code == 200
        return {h["doc_id"] for h in r.json()["hits"]}

    # The unrestricted search runs first, so a cache shared between keys would leak its results.
    assert search("reader") == {d.id for d in DOCS}
    assert search("scoped") == VISIBLE
    # A request filter narrows the scope and can never widen it.
    assert search("scoped", filter={"metadata": {"audience": "public"}}) == {"faq"}
    assert search("scoped", filter={"metadata": {"audience": ["hr", "support"]}}) == {"runbook"}
    assert search("scoped", filter={"metadata": {"audience": "hr"}}) == set()
    assert search("scoped", filter={"doc_ids": ["payroll", "untagged"]}) == set()


def test_scoped_answers_never_show_the_model_other_documents(
    client: TestClient, service: RagService, keys: dict[str, str]
) -> None:
    llm = StreamingFakeLLM("Five days [1].")
    service.generator = AnswerGenerator(llm)
    for path in ("/answer", "/answer/stream"):
        r = client.post(path, json={"question": "refunds", "k": 20}, headers=_auth(keys["scoped"]))
        assert r.status_code == 200
        assert "payroll" not in r.text and "untagged" not in r.text
    assert len(llm.calls) == 2
    for _, prompt in llm.calls:
        assert "five days" in prompt and "salaries" not in prompt and "nobody labelled" not in prompt


def test_scoped_key_sees_only_its_documents_in_listing_and_stats(client: TestClient, keys: dict[str, str]) -> None:
    listed = client.get("/documents", headers=_auth(keys["scoped"])).json()
    assert listed["total"] == 2 and {d["id"] for d in listed["documents"]} == VISIBLE
    stats = client.get("/stats", headers=_auth(keys["scoped"])).json()
    assert stats["documents"] == stats["chunks"] == 2
    for whole_index in ("vectors", "vocabulary", "damaged_documents", "cache"):
        assert stats[whole_index] is None
    full = client.get("/stats", headers=_auth(keys["reader"])).json()
    assert full["documents"] == full["vectors"] == 4 and full["cache"] is not None


def test_stale_store_metadata_cannot_leak_a_restricted_document(
    client: TestClient, service: RagService, keys: dict[str, str]
) -> None:
    """The store still says ``public`` but the indexed document has since moved to ``hr``."""
    index = service.index
    cid = next(c.id for c in index.chunks() if c.doc_id == "payroll")
    vec = index.vectors.get_vectors([cid])[cid]
    index.vectors.upsert([cid], ["payroll"], vec[None, :], [{"audience": "public"}])
    scope = MetadataFilter.build(None, SCOPE["metadata"])  # type: ignore[arg-type]
    assert cid in {c for c, _ in index.vectors.search(vec, 20, scope)}  # the store alone would leak it
    r = client.post("/search", json={"query": "refunds", "mode": "dense", "k": 20}, headers=_auth(keys["scoped"]))
    assert {h["doc_id"] for h in r.json()["hits"]} == VISIBLE


def test_app_loads_keys_at_startup(tmp_path: Path, keys: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    """``uvicorn hybrid_rag.api.app:app`` builds its own service, so it takes the other path to the keys."""
    monkeypatch.setenv("RAG_API_KEYS_FILE", str(tmp_path / "keys.json"))
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / "idx"))
    with TestClient(create_app()) as c:
        assert c.get("/stats").status_code == 401
        assert c.get("/stats", headers=_auth(keys["reader"])).status_code == 200
    monkeypatch.setenv("RAG_API_KEYS_FILE", str(tmp_path / "missing.json"))
    with pytest.raises(ValueError, match="cannot read API key file"), TestClient(create_app()):
        pass


def test_blank_key_file_setting_means_open(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_API_KEYS_FILE", "")
    assert Settings(_env_file=None).api_keys_file is None


# -- the key file ------------------------------------------------------------------

H = "a" * 64


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"keys": []}, "at least 1"),
        ({"keys": [{"name": "a", "sha256": "secret"}]}, "pattern"),
        ({"keys": [{"name": "a", "sha256": H, "filters": {"doc_ids": ["x"]}}]}, "Extra inputs"),
        ({"keys": [{"name": "a", "sha256": H, "filter": {"metdata": {}}}]}, "Extra inputs"),
        ({"keys": [{"name": "a", "sha256": H, "filter": {}}]}, "filter is empty"),
        ({"keys": [{"name": "a", "sha256": H, "role": "writer", "filter": {"doc_ids": ["x"]}}]}, "only reader"),
        ({"keys": [{"name": "a", "sha256": H}, {"name": "b", "sha256": H}]}, "same sha256"),
        ({"keys": [{"name": "a", "sha256": H}, {"name": "a", "sha256": "b" * 64}]}, "same name"),
    ],
)
def test_bad_key_files_are_rejected(tmp_path: Path, data: Any, message: str) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=message):
        Keyring.load(path)


def test_empty_doc_id_list_scope_sees_nothing(tmp_path: Path) -> None:
    path = tmp_path / "k.json"
    key = create_key(path, "nobody", Role.READER, {"doc_ids": []})
    principal = Keyring.load(path).authenticate(key)
    assert principal is not None and principal.scope == MetadataFilter(doc_ids=frozenset())


def test_cli_creates_keys_and_stores_only_hashes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "new" / "keys.json"
    assert main(["create-key", "job", "--role", "writer", "--file", str(path)]) == 0
    writer = capsys.readouterr().out.strip()
    conds = ["--filter", "team=eng", "--filter", "team=ops", "--filter", "year>=2024", "--filter", "doc_id=a"]
    assert main(["create-key", "bot", *conds, "--file", str(path)]) == 0
    bot = capsys.readouterr().out.strip()
    assert writer != bot and writer not in path.read_text() and bot not in path.read_text()
    assert [k.sha256 for k in read_key_file(path).keys] == [hash_key(writer), hash_key(bot)]
    principal = Keyring.load(path).authenticate(bot)
    assert principal is not None and principal.role is Role.READER
    assert principal.scope == MetadataFilter.build(["a"], {"team": ["eng", "ops"], "year": {"gte": 2024}})

    before = path.read_text()
    assert main(["create-key", "bot", "--file", str(path)]) == 2
    assert "same name" in capsys.readouterr().err
    assert main(["create-key", "w2", "--role", "writer", "--filter", "team=eng", "--file", str(path)]) == 2
    assert path.read_text() == before


def test_cli_create_key_needs_a_file(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.delenv("RAG_API_KEYS_FILE", raising=False)
    assert main(["create-key", "bot"]) == 2
    assert "RAG_API_KEYS_FILE" in capsys.readouterr().err


# -- combining filters -------------------------------------------------------------

_teams = st.lists(st.sampled_from(["a", "b", "c"]), min_size=1, max_size=2, unique=True)
_filters = st.builds(
    MetadataFilter.build,
    st.none() | st.lists(st.sampled_from(["d0", "d1", "d2"]), max_size=2),
    st.fixed_dictionaries({}, optional={"team": _teams, "year": st.builds(lambda y: {"gte": y}, st.integers(0, 4))}),
)


@given(
    a=_filters,
    b=_filters,
    doc=st.sampled_from(["d0", "d1", "d2"]),
    meta=st.fixed_dictionaries({}, optional={"team": _teams, "year": st.integers(0, 4)}),
)
def test_combined_filter_matches_exactly_the_intersection(
    a: MetadataFilter | None, b: MetadataFilter | None, doc: str, meta: dict[str, Any]
) -> None:
    def ok(flt: MetadataFilter | None) -> bool:
        return flt is None or flt.matches(doc, meta)

    assert ok(combine(a, b)) == (ok(a) and ok(b))
