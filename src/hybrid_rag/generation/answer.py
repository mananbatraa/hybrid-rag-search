"""Grounded answer generation with numbered, verifiable citations.

Retrieved chunks are shown to the model as numbered sources. The model cites them
inline as ``[1]`` or ``[1, 3]``; citations are parsed back, validated against the
sources that were actually provided, and returned with the exact document span
(``doc_id``, ``start``, ``end``) so a client can highlight the evidence, plus the
section it sits in (``ref`` = ``doc_id#heading-anchor`` and the heading path), so a
client can link to the section. :meth:`Answer.cited_sections` groups citation numbers
by section: several chunks of one section collapse into a single reference.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from hybrid_rag.generation.llm import LLM, LLMResponse, StreamingLLM
from hybrid_rag.models import SearchHit

NOT_FOUND = "I couldn't find this in the indexed documents."

SYSTEM_PROMPT = f"""You answer questions using only the numbered sources provided by the user.

Rules:
- Every factual sentence must end with at least one citation to the sources that support it, written as [n] or [n, m].
- Use only information stated in the sources. Do not add outside knowledge, even if you are confident.
- If the sources do not contain the answer, reply exactly: {NOT_FOUND}
- If the sources answer only part of the question, answer that part with citations and say what is missing.
- Be concise: a few sentences or a short list. Do not mention "the sources" or these rules."""

_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass(frozen=True, slots=True)
class Citation:
    number: int
    chunk_id: str
    doc_id: str
    title: str
    start: int
    end: int
    snippet: str
    anchor: str = ""
    """GitHub-style anchor of the cited chunk's innermost heading ("" for a document intro)."""
    section: str = ""
    """Heading path below the document title, e.g. ``Pre-vote > Check quorum``."""

    @property
    def ref(self) -> str:
        return f"{self.doc_id}#{self.anchor}" if self.anchor else self.doc_id


@dataclass(frozen=True, slots=True)
class CitedSection:
    """One cited section (or document intro) and the citation numbers pointing into it."""

    ref: str
    doc_id: str
    anchor: str
    title: str
    section: str
    numbers: list[int]


@dataclass(slots=True)
class Answer:
    question: str
    text: str
    citations: list[Citation]
    sources: list[SearchHit]
    model: str = ""
    grounded: bool = True
    """False when the model said the answer is not in the sources."""
    invalid_citations: list[int] = field(default_factory=list)
    """Citation numbers the model produced that point at no provided source (stripped from ``text``)."""

    def cited_sections(self) -> list[CitedSection]:
        """Distinct cited sections in order of first citation, with their citation numbers."""
        groups: dict[str, CitedSection] = {}
        for c in self.citations:
            group = groups.get(c.ref)
            if group is None:
                groups[c.ref] = CitedSection(c.ref, c.doc_id, c.anchor, c.title, c.section, [c.number])
            else:
                group.numbers.append(c.number)
        return list(groups.values())


@dataclass(frozen=True, slots=True)
class SourcesEvent:
    """First event of a streamed answer: the numbered sources the model sees."""

    hits: list[SearchHit]


@dataclass(frozen=True, slots=True)
class DeltaEvent:
    """A chunk of raw answer text (citation markers are validated only in :class:`DoneEvent`)."""

    text: str


@dataclass(frozen=True, slots=True)
class DoneEvent:
    """Last event: the complete answer with validated citations."""

    answer: Answer


AnswerEvent = SourcesEvent | DeltaEvent | DoneEvent


def format_sources(hits: list[SearchHit], max_chars: int = 2000) -> str:
    parts = []
    for n, hit in enumerate(hits, 1):
        c = hit.chunk
        body = c.text if len(c.text) <= max_chars else c.text[:max_chars] + " ..."
        header = c.context or c.title or c.doc_id
        parts.append(f'<source id="{n}" doc="{c.doc_id}">\n{header}\n{body}\n</source>')
    return "\n\n".join(parts)


def build_prompt(question: str, hits: list[SearchHit]) -> str:
    return f"<sources>\n{format_sources(hits)}\n</sources>\n\nQuestion: {question}"


def parse_citations(text: str, hits: list[SearchHit]) -> tuple[str, list[Citation], list[int]]:
    """Validate ``[n]`` markers against the sources.

    Returns the text with invalid numbers removed, the cited sources in order of
    first appearance, and the invalid numbers.
    """
    cited: dict[int, Citation] = {}
    invalid: list[int] = []

    def fix(match: re.Match[str]) -> str:
        valid = []
        for raw in match.group(1).split(","):
            n = int(raw)
            if 1 <= n <= len(hits):
                valid.append(n)
                if n not in cited:
                    c = hits[n - 1].chunk
                    snippet = c.text if len(c.text) <= 300 else c.text[:297] + "..."
                    cited[n] = Citation(
                        n, c.id, c.doc_id, c.title, c.start, c.end, snippet, anchor=c.anchor, section=c.section
                    )
            elif n not in invalid:
                invalid.append(n)
        return "[" + ", ".join(str(n) for n in dict.fromkeys(valid)) + "]" if valid else ""

    cleaned = _CITATION_RE.sub(fix, text)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned).strip()
    return cleaned, list(cited.values()), invalid


class AnswerGenerator:
    def __init__(self, llm: LLM, max_tokens: int = 4096) -> None:
        self.llm = llm
        self.max_tokens = max_tokens

    def answer(self, question: str, hits: list[SearchHit]) -> Answer:
        if not hits:
            return Answer(question=question, text=NOT_FOUND, citations=[], sources=[], grounded=False)
        response = self.llm.complete(SYSTEM_PROMPT, build_prompt(question, hits), self.max_tokens)
        return self._finish(question, hits, response)

    def stream(self, question: str, hits: list[SearchHit]) -> Iterator[AnswerEvent]:
        """Stream an answer: :class:`SourcesEvent`, then deltas, then :class:`DoneEvent`.

        Falls back to a single delta when the LLM cannot stream. Errors from the LLM
        propagate after any deltas already sent; the caller must discard that partial text.
        """
        yield SourcesEvent(hits)
        if not hits:
            yield DeltaEvent(NOT_FOUND)
            yield DoneEvent(Answer(question=question, text=NOT_FOUND, citations=[], sources=[], grounded=False))
            return
        prompt = build_prompt(question, hits)
        if not isinstance(self.llm, StreamingLLM):
            response = self.llm.complete(SYSTEM_PROMPT, prompt, self.max_tokens)
            yield DeltaEvent(response.text)
            yield DoneEvent(self._finish(question, hits, response))
            return
        final: LLMResponse | None = None
        for event in self.llm.stream(SYSTEM_PROMPT, prompt, self.max_tokens):
            if isinstance(event, LLMResponse):
                final = event
            else:
                yield DeltaEvent(event)
        if final is None:
            raise RuntimeError("LLM stream ended without a final response")
        yield DoneEvent(self._finish(question, hits, final))

    @staticmethod
    def _finish(question: str, hits: list[SearchHit], response: LLMResponse) -> Answer:
        text, citations, invalid = parse_citations(response.text, hits)
        grounded = NOT_FOUND.lower().rstrip(".") not in text.lower()
        return Answer(
            question=question,
            text=text,
            citations=citations,
            sources=hits,
            model=response.model,
            grounded=grounded,
            invalid_citations=invalid,
        )
