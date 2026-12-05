from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from hybrid_rag.embeddings import HashingEmbedder
from hybrid_rag.generation.llm import LLMResponse, LLMStreamEvent
from hybrid_rag.index import Index
from hybrid_rag.ingest.chunking import MarkdownChunker
from hybrid_rag.models import Document

ROOT = Path(__file__).resolve().parent.parent
HANDBOOK = ROOT / "data" / "handbook"


@pytest.fixture
def docs() -> list[Document]:
    return [
        Document(
            "raft",
            "# Raft\n\n## Elections\n\nFollowers become candidates after an election timeout and request votes. "
            "A candidate needs a majority of votes.\n\n## Replication\n\nThe leader sends AppendEntries RPCs.",
            title="Raft",
        ),
        Document(
            "outbox",
            "# Outbox\n\nWrite the event row in the same transaction as the business change. "
            "A relay publishes outbox rows to the broker.",
            title="Outbox",
        ),
        Document(
            "bloom",
            "# Bloom filters\n\nA Bloom filter is a probabilistic set with false positives but no false negatives.",
            title="Bloom filters",
        ),
    ]


@pytest.fixture
def index(docs: list[Document]) -> Index:
    idx = Index(MarkdownChunker(size=40), HashingEmbedder(256))
    idx.ingest(docs)
    return idx


class FakeLLM:
    """Records prompts and returns canned answers."""

    def __init__(self, text: str = "Answer [1].", json_reply: dict[str, Any] | None = None) -> None:
        self.text = text
        self.json_reply = json_reply or {"claims": []}
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, prompt: str, max_tokens: int = 4096) -> LLMResponse:
        self.calls.append((system, prompt))
        return LLMResponse(text=self.text, model="fake-model", stop_reason="end_turn")

    def complete_json(self, system: str, prompt: str, schema: dict[str, Any], max_tokens: int = 4096) -> dict[str, Any]:
        self.calls.append((system, prompt))
        return self.json_reply


class StreamingFakeLLM(FakeLLM):
    """A FakeLLM that streams its canned text in fixed-size pieces.

    ``fail_after`` raises that exception after that many deltas (mid-stream failure).
    """

    def __init__(self, text: str = "Answer [1].", piece: int = 4, fail_after: tuple[int, Exception] | None = None):
        super().__init__(text)
        self.piece = piece
        self.fail_after = fail_after

    def stream(self, system: str, prompt: str, max_tokens: int = 4096) -> Iterator[LLMStreamEvent]:
        self.calls.append((system, prompt))
        for n, i in enumerate(range(0, len(self.text), self.piece)):
            if self.fail_after is not None and n == self.fail_after[0]:
                raise self.fail_after[1]
            yield self.text[i : i + self.piece]
        yield LLMResponse(text=self.text, model="fake-stream", stop_reason="end_turn")


class ReverseReranker:
    """Scores passages by reverse position, so reranking visibly reorders results."""

    name = "reverse"

    def __init__(self) -> None:
        self.calls: list[tuple[str, Sequence[str]]] = []

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        self.calls.append((query, passages))
        return [float(i) for i in range(len(passages))]


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()
