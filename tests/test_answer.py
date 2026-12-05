from __future__ import annotations

from hybrid_rag.generation.answer import (
    NOT_FOUND,
    SYSTEM_PROMPT,
    AnswerGenerator,
    build_prompt,
    format_sources,
    parse_citations,
)
from hybrid_rag.index import Index
from hybrid_rag.models import Chunk, SearchHit
from hybrid_rag.retrieval.hybrid import HybridRetriever
from tests.conftest import FakeLLM


def _hits(n: int) -> list[SearchHit]:
    return [
        SearchHit(
            Chunk(f"d{i}#0", f"d{i}", f"text {i}", 0, 10 * i, 10 * i + 6, title=f"T{i}", context=f"T{i} > S"), 1.0
        )
        for i in range(1, n + 1)
    ]


def test_parse_valid_and_grouped_citations() -> None:
    text, cites, invalid = parse_citations("A is true [1]. B holds [2, 1]. C [3,2].", _hits(3))
    assert text == "A is true [1]. B holds [2, 1]. C [3, 2]."
    assert [c.number for c in cites] == [1, 2, 3]
    assert cites[1].doc_id == "d2" and cites[1].start == 20 and cites[1].end == 26
    assert invalid == []


def test_parse_strips_out_of_range_citations() -> None:
    text, cites, invalid = parse_citations("A [1, 7]. B [9]. C [0].", _hits(2))
    assert text == "A [1]. B. C."
    assert [c.number for c in cites] == [1]
    assert invalid == [7, 9, 0]


def test_parse_dedupes_numbers_in_one_marker() -> None:
    text, cites, _ = parse_citations("X [2, 2].", _hits(2))
    assert text == "X [2]."
    assert len(cites) == 1


def test_format_sources_numbers_and_truncates() -> None:
    hits = _hits(2)
    out = format_sources(hits, max_chars=3)
    assert '<source id="1" doc="d1">' in out and '<source id="2" doc="d2">' in out
    assert "tex ..." in out
    assert "T1 > S" in out


def test_generator_answers_with_citations(index: Index) -> None:
    llm = FakeLLM("Candidates need a majority of votes [1].")
    hits = HybridRetriever(index).search("how many votes does a candidate need", 3)
    answer = AnswerGenerator(llm).answer("how many votes does a candidate need", hits)
    assert answer.grounded
    assert answer.citations[0].chunk_id == hits[0].chunk.id
    assert answer.model == "fake-model"
    system, prompt = llm.calls[0]
    assert system == SYSTEM_PROMPT
    assert prompt == build_prompt("how many votes does a candidate need", hits)
    assert prompt.endswith("Question: how many votes does a candidate need")


def test_generator_not_found_is_ungrounded(index: Index) -> None:
    llm = FakeLLM(NOT_FOUND)
    hits = HybridRetriever(index).search("weather in Phoenix", 2)
    answer = AnswerGenerator(llm).answer("weather in Phoenix", hits)
    assert not answer.grounded and answer.citations == []


def test_generator_without_hits_skips_llm() -> None:
    llm = FakeLLM()
    answer = AnswerGenerator(llm).answer("anything", [])
    assert answer.text == NOT_FOUND and not answer.grounded
    assert llm.calls == []
