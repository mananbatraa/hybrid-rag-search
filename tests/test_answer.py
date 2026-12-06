from __future__ import annotations

import pytest

from hybrid_rag.generation.answer import (
    NOT_FOUND,
    SYSTEM_PROMPT,
    AnswerGenerator,
    DeltaEvent,
    DoneEvent,
    SourcesEvent,
    build_prompt,
    format_sources,
    parse_citations,
)
from hybrid_rag.generation.llm import LLMRefusal
from hybrid_rag.index import Index
from hybrid_rag.models import Chunk, SearchHit
from hybrid_rag.retrieval.hybrid import HybridRetriever
from tests.conftest import FakeLLM, StreamingFakeLLM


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


def test_stream_events_order_and_final_answer() -> None:
    llm = StreamingFakeLLM("Leaders need votes [2]. Nope [9].", piece=5)
    events = list(AnswerGenerator(llm).stream("q?", _hits(2)))
    assert isinstance(events[0], SourcesEvent) and len(events[0].hits) == 2
    deltas = [e.text for e in events if isinstance(e, DeltaEvent)]
    assert len(deltas) > 3 and "".join(deltas) == "Leaders need votes [2]. Nope [9]."
    done = events[-1]
    assert isinstance(done, DoneEvent)
    assert done.answer.text == "Leaders need votes [2]. Nope."  # validated only at the end
    assert done.answer.invalid_citations == [9] and done.answer.model == "fake-stream"
    assert [c.number for c in done.answer.citations] == [2]


def test_stream_falls_back_to_complete_for_non_streaming_llm() -> None:
    events = list(AnswerGenerator(FakeLLM("All good [1].")).stream("q?", _hits(1)))
    assert [type(e) for e in events] == [SourcesEvent, DeltaEvent, DoneEvent]
    assert isinstance(events[-1], DoneEvent) and events[-1].answer.model == "fake-model"


def test_stream_without_hits_skips_llm() -> None:
    llm = StreamingFakeLLM()
    events = list(AnswerGenerator(llm).stream("q?", []))
    assert isinstance(events[1], DeltaEvent) and events[1].text == NOT_FOUND
    assert isinstance(events[-1], DoneEvent) and events[-1].answer.grounded is False
    assert llm.calls == []


def test_stream_error_propagates_after_partial() -> None:
    llm = StreamingFakeLLM("abcdefghijkl", piece=2, fail_after=(3, LLMRefusal("declined")))
    events = AnswerGenerator(llm).stream("q?", _hits(1))
    seen = [next(events) for _ in range(4)]  # sources + three deltas
    with pytest.raises(LLMRefusal):
        next(events)
    assert [e.text for e in seen if isinstance(e, DeltaEvent)] == ["ab", "cd", "ef"]


def _section_hits() -> list[SearchHit]:
    def hit(cid: str, anchor: str, context: str) -> SearchHit:
        return SearchHit(Chunk(cid, "raft", f"text {cid}", 0, 0, 5, title="Raft", context=context, anchor=anchor), 1.0)

    return [
        hit("raft#0", "elections", "Raft > Elections"),
        hit("raft#1", "pre-vote", "Raft > Elections > Pre-vote"),
        hit("raft#2", "elections", "Raft > Elections"),
        hit("raft#3", "", "Raft"),
    ]


def test_citations_carry_section_ref_and_heading_path() -> None:
    _, cites, _ = parse_citations("A [2]. B [1]. C [4].", _section_hits())
    assert [(c.ref, c.section) for c in cites] == [
        ("raft#pre-vote", "Elections > Pre-vote"),
        ("raft#elections", "Elections"),
        ("raft", ""),
    ]


def test_cited_sections_group_chunks_of_one_section() -> None:
    llm = FakeLLM("A [3]. B [2]. C [1, 3]. D [4].")
    answer = AnswerGenerator(llm).answer("q", _section_hits())
    groups = answer.cited_sections()
    assert [(g.ref, g.numbers) for g in groups] == [("raft#elections", [3, 1]), ("raft#pre-vote", [2]), ("raft", [4])]
    assert groups[0].section == "Elections" and groups[0].title == "Raft"
