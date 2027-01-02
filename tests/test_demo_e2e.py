"""Browser tests for the demo page at ``/``: a real Chromium against a live uvicorn server.

The server runs the real API with a hashing embedder and a fake streaming LLM, so these tests
need no network. They are skipped only when no Chromium can be launched; CI installs one and sets
``RAG_REQUIRE_E2E=1`` so a missing browser fails there instead of skipping.
"""

from __future__ import annotations

import os
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import uvicorn
from playwright.sync_api import Browser, Page, expect, sync_playwright

from hybrid_rag.api.app import create_app
from hybrid_rag.api.auth import Keyring, Role, create_key
from hybrid_rag.config import Settings
from hybrid_rag.generation.answer import AnswerGenerator
from hybrid_rag.generation.llm import LLMError, LLMResponse, LLMStreamEvent
from hybrid_rag.models import Document
from hybrid_rag.service import RagService, build_service
from tests.conftest import ReverseReranker, StreamingFakeLLM

DOCS = [
    Document(
        "raft",
        "# Raft\n\n## Elections\n\nA candidate needs votes from a majority to become leader.\n\n"
        "## Log replication\n\nThe leader appends entries and replicates them with AppendEntries.",
        title="Raft",
        metadata={"team": "storage", "year": 2014},
    ),
    Document(
        "outbox",
        "# Outbox\n\nThe relay publishes outbox rows to the broker after the transaction commits.",
        title="Outbox",
        metadata={"team": "platform", "year": 2021},
    ),
]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def service(tmp_path_factory: pytest.TempPathFactory) -> RagService:
    svc = build_service(Settings(index_dir=Path(tmp_path_factory.mktemp("idx")), chunk_size=40), with_llm=False)
    svc.index.ingest(DOCS)
    svc.retriever.reranker = ReverseReranker()
    return svc


@pytest.fixture(autouse=True)
def _reset(service: RagService) -> None:
    service.generator = AnswerGenerator(StreamingFakeLLM("A candidate needs a majority [1]. Also [9].", piece=3))


@pytest.fixture(scope="module")
def base_url(service: RagService) -> Iterator[str]:
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(service), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("uvicorn did not start")
        time.sleep(0.02)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(5)


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    with sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as exc:  # no browser installed
            if os.environ.get("RAG_REQUIRE_E2E") == "1":
                raise
            pytest.skip(f"Chromium not available: {exc}")
        yield b
        b.close()


@pytest.fixture
def page(browser: Browser, base_url: str) -> Iterator[Page]:
    context = browser.new_context(base_url=base_url)
    pg = context.new_page()
    errors: list[str] = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto("/")
    expect(pg.locator("#stats")).to_contain_text("2 documents")
    yield pg
    context.close()
    assert errors == [], f"JavaScript errors: {errors}"


def test_stats_and_capabilities(page: Page) -> None:
    stats = page.locator("#stats")
    expect(stats).to_contain_text("embedder hashing-512")
    expect(stats).to_contain_text("reranker reverse")
    expect(stats).to_contain_text("answers on")
    expect(page.locator("#ask-btn")).to_be_enabled()
    expect(page.locator("#rerank")).to_be_enabled()


def test_search_shows_ranked_hits_with_sections(page: Page) -> None:
    page.fill("#query", "candidate majority votes")
    page.click("#search-btn")
    first = page.locator("#hits li.hit").first
    expect(first).to_have_attribute("data-ref", "raft#elections")
    expect(first.locator(".section")).to_have_text("\u203a Elections")
    expect(first.locator(".badges")).to_contain_text("BM25 #1")
    expect(first.locator(".badges")).to_contain_text("dense #")
    expect(page.locator("#status")).to_contain_text("hit(s) in")
    expect(page.locator("#results-title")).to_have_text("Results (hybrid)")


def test_adaptive_fusion_shows_the_query_route(page: Page) -> None:
    expect(page.locator("#adaptive")).not_to_be_checked()  # server default is off
    page.fill("#query", "AppendEntries RPC replication")
    page.check("#adaptive")
    page.click("#search-btn")
    expect(page.locator("#results-title")).to_have_text("Results (hybrid, lexical route: bm25 \u00d72, dense \u00d71)")
    expect(page.locator("#hits li.hit").first).to_have_attribute("data-ref", "raft#log-replication")
    page.select_option("#mode", "bm25")  # routing only applies to hybrid search
    page.click("#search-btn")
    expect(page.locator("#results-title")).to_have_text("Results (bm25)")


def test_bm25_mode_and_metadata_filter(page: Page) -> None:
    page.fill("#query", "relay broker leader")
    page.select_option("#mode", "bm25")
    page.fill("#filter", "team=platform year>=2020")
    page.click("#search-btn")
    expect(page.locator("#results-title")).to_have_text("Results (bm25)")
    hits = page.locator("#hits li.hit")
    expect(hits).to_have_count(1)
    expect(hits.first).to_have_attribute("data-ref", "outbox")
    expect(hits.first.locator(".badges")).not_to_contain_text("dense")


def test_bad_filter_is_reported_without_a_request(page: Page) -> None:
    page.fill("#query", "anything")
    page.fill("#filter", "year>=soon")
    page.click("#search-btn")
    expect(page.locator("#status")).to_have_text('range filter "year>=soon" needs a number')
    expect(page.locator("#status")).to_have_class("error")


def test_rerank_toggle_reports_rerank_scores(page: Page) -> None:
    page.fill("#query", "leader")
    page.check("#rerank")
    page.click("#search-btn")
    expect(page.locator("#hits li.hit").first.locator(".badges")).to_contain_text("rerank ")


def test_ask_streams_a_cited_answer(page: Page) -> None:
    page.fill("#query", "How does a candidate become leader?")
    page.click("#ask-btn")
    expect(page.locator("#status")).to_contain_text("Answered in")
    answer = page.locator("#answer-text")
    # The server strips the citation that points at no source; the page says so.
    expect(answer).to_have_text("A candidate needs a majority [1]. Also.")
    expect(answer.locator("a.cite")).to_have_text(["[1]"])
    expect(page.locator("#answer-notes")).to_contain_text("Dropped citations that point at no source: [9]")
    expect(page.locator("#cited-sections li").first).to_have_attribute("data-ref", "raft#elections")
    expect(page.locator("#results-title")).to_have_text("Sources")
    expect(page.locator("#answer-meta")).to_contain_text("model fake-stream · 1 citation(s)")
    answer.locator("a.cite").first.click()
    expect(page.locator("#src-1")).to_have_class("hit flash")


class GatedLLM(StreamingFakeLLM):
    """Streams the first piece, then waits for ``release`` so a test can inspect the partial answer."""

    def __init__(self) -> None:
        super().__init__("Leader [9] and [1].")
        self.release = threading.Event()

    def stream(self, system: str, prompt: str, max_tokens: int = 4096) -> Iterator[LLMStreamEvent]:
        yield "Leader [9]"
        if not self.release.wait(10):
            raise LLMError("test never released the stream")
        yield " and [1]."
        yield LLMResponse(text=self.text, model="gated", stop_reason="end_turn")


def test_partial_answer_flags_out_of_range_citations(page: Page, service: RagService) -> None:
    llm = GatedLLM()
    service.generator = AnswerGenerator(llm)
    page.fill("#query", "leader")
    page.click("#ask-btn")
    expect(page.locator("#status")).to_have_text("Generating answer…")
    expect(page.locator("#answer-text a.cite.invalid")).to_have_text("[9]")
    expect(page.locator("#ask-btn")).to_be_disabled()
    llm.release.set()
    expect(page.locator("#answer-text")).to_have_text("Leader and [1].")
    expect(page.locator("#answer-text a.cite.invalid")).to_have_count(0)


def test_stream_error_is_shown(page: Page, service: RagService) -> None:
    service.generator = AnswerGenerator(StreamingFakeLLM("abcdefgh", piece=2, fail_after=(2, LLMError("overloaded"))))
    page.fill("#query", "leader")
    page.click("#ask-btn")
    expect(page.locator("#status")).to_have_text("Answer failed (502): overloaded")
    expect(page.locator("#answer-text")).to_have_text("")
    expect(page.locator("#ask-btn")).to_be_enabled()


def test_query_string_runs_a_search(browser: Browser, base_url: str) -> None:
    context = browser.new_context(base_url=base_url)
    pg = context.new_page()
    pg.goto("/?q=outbox+relay")
    expect(pg.locator("#query")).to_have_value("outbox relay")
    expect(pg.locator("#hits li.hit").first).to_have_attribute("data-ref", "outbox")
    context.close()


def test_asks_for_an_api_key_when_the_server_needs_one(page: Page, service: RagService, tmp_path: Path) -> None:
    path = tmp_path / "keys.json"
    key = create_key(path, "demo", Role.READER, {"doc_ids": ["raft"]})
    app = create_app(service)
    port = _free_port()
    app.state.keyring = Keyring.load(path)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        page.goto(f"http://127.0.0.1:{port}/")
        expect(page.locator("#stats")).to_contain_text("missing API key")
        page.get_by_label("API key").fill("rag_wrong")
        page.get_by_role("button", name="Use key").click()
        expect(page.locator("#stats")).to_contain_text("invalid API key")
        page.get_by_label("API key").fill(key)
        page.get_by_label("API key").press("Enter")
        expect(page.locator("#stats")).to_contain_text("1 documents")
        expect(page.get_by_label("API key")).to_be_hidden()
        page.get_by_label("Query").fill("outbox relay broker leader")
        page.get_by_role("button", name="Search").click()
        expect(page.locator(".hit").first).to_be_visible()
        assert all(r.startswith("raft") for r in page.locator(".hit").evaluate_all("n => n.map(e => e.dataset.ref)"))
        page.get_by_role("button", name="Ask").click()
        expect(page.locator("#status")).to_contain_text("Answered in")
    finally:
        server.should_exit = True
        thread.join(5)
