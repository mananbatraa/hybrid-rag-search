"""Chunking strategies.

Every strategy returns character spans into the original document, so each chunk
keeps exact ``start``/``end`` offsets for citations. Sizes are measured in
whitespace-delimited words, a cheap and model-agnostic proxy for tokens.

* :class:`FixedWindowChunker` - sliding window of N words with overlap. Baseline.
* :class:`SentenceChunker` - packs whole sentences up to N words, carries the last
  sentence(s) over as overlap. Never cuts a sentence unless it alone is too long.
* :class:`MarkdownChunker` - splits on headings first and prefixes every chunk with
  its heading path (``Title > Section > Subsection``) as context, then packs each
  section with the sentence chunker.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from hybrid_rag.models import Chunk, Document

_WORD_RE = re.compile(r"\S+")
# Sentence boundary: terminal punctuation followed by whitespace, or a blank line.
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])[\"')\]]*\s+|\n\s*\n")
_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)
_FENCE_RE = re.compile(r"^(```|~~~)", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int
    context: str = ""


def _word_spans(text: str, offset: int = 0) -> list[tuple[int, int]]:
    return [(m.start() + offset, m.end() + offset) for m in _WORD_RE.finditer(text)]


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _word_count(text: str) -> int:
    return len(_WORD_RE.findall(text))


class Chunker(ABC):
    """Splits a :class:`Document` into :class:`Chunk` objects."""

    name: str = "base"

    def chunk(self, doc: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        title_ctx = doc.title.strip()
        for span in self.spans(doc.text, title_ctx):
            start, end = _trim(doc.text, span.start, span.end)
            if start >= end:
                continue
            context = span.context or title_ctx
            chunks.append(
                Chunk(
                    id=f"{doc.id}#{len(chunks)}",
                    doc_id=doc.id,
                    text=doc.text[start:end],
                    position=len(chunks),
                    start=start,
                    end=end,
                    title=doc.title,
                    context=context,
                    metadata=dict(doc.metadata),
                )
            )
        return chunks

    @abstractmethod
    def spans(self, text: str, title: str) -> list[Span]:
        """Return the character spans making up the chunks of ``text``."""


class FixedWindowChunker(Chunker):
    name = "fixed"

    def __init__(self, size: int = 200, overlap: int = 40) -> None:
        if size <= 0:
            raise ValueError("size must be positive")
        if not 0 <= overlap < size:
            raise ValueError("overlap must be in [0, size)")
        self.size = size
        self.overlap = overlap

    def spans(self, text: str, title: str) -> list[Span]:
        return self._windows(_word_spans(text))

    def _windows(self, words: list[tuple[int, int]], context: str = "") -> list[Span]:
        if not words:
            return []
        out: list[Span] = []
        step = self.size - self.overlap
        i = 0
        while True:
            window = words[i : i + self.size]
            out.append(Span(window[0][0], window[-1][1], context))
            if i + self.size >= len(words):
                break
            i += step
        return out


class SentenceChunker(Chunker):
    name = "sentence"

    def __init__(self, size: int = 200, overlap_sentences: int = 1) -> None:
        if size <= 0:
            raise ValueError("size must be positive")
        if overlap_sentences < 0:
            raise ValueError("overlap_sentences must be >= 0")
        self.size = size
        self.overlap_sentences = overlap_sentences
        self._fallback = FixedWindowChunker(size, min(size // 5, size - 1))

    def spans(self, text: str, title: str) -> list[Span]:
        return self.spans_in(text, 0, len(text))

    def spans_in(self, text: str, start: int, end: int, context: str = "") -> list[Span]:
        sentences = self._sentences(text, start, end)
        out: list[Span] = []
        current: list[tuple[int, int, int]] = []  # (start, end, words)
        words = 0
        for s_start, s_end in sentences:
            n = _word_count(text[s_start:s_end])
            if n > self.size:
                # A single oversized sentence: flush, then window it.
                if current:
                    out.append(Span(current[0][0], current[-1][1], context))
                    current, words = [], 0
                out.extend(self._fallback._windows(_word_spans(text[s_start:s_end], s_start), context))
                continue
            if current and words + n > self.size:
                out.append(Span(current[0][0], current[-1][1], context))
                carry = current[-self.overlap_sentences :] if self.overlap_sentences else []
                # Only carry overlap if it leaves room for new material.
                if sum(c[2] for c in carry) + n > self.size:
                    carry = []
                current = list(carry)
                words = sum(c[2] for c in current)
            current.append((s_start, s_end, n))
            words += n
        if current:
            last = Span(current[0][0], current[-1][1], context)
            # Skip a trailing chunk made only of carried-over overlap.
            if not out or last.end > out[-1].end:
                out.append(last)
        return out

    @staticmethod
    def _sentences(text: str, start: int, end: int) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        pos = start
        for m in _SENTENCE_END_RE.finditer(text, start, end):
            s, e = _trim(text, pos, m.start())
            if s < e:
                out.append((s, e))
            pos = m.end()
        s, e = _trim(text, pos, end)
        if s < e:
            out.append((s, e))
        return out


class MarkdownChunker(Chunker):
    name = "markdown"

    def __init__(self, size: int = 200, overlap_sentences: int = 1) -> None:
        self.size = size
        self._sentences = SentenceChunker(size, overlap_sentences)

    def spans(self, text: str, title: str) -> list[Span]:
        headings = self._headings(text)
        out: list[Span] = []
        path: list[tuple[int, str]] = []  # (level, heading text)
        # Text before the first heading belongs to the document title.
        boundaries = [(0, 0, "")] + [(m_start, level, h) for m_start, level, h in headings]
        for idx, (pos, level, heading) in enumerate(boundaries):
            if idx > 0:
                while path and path[-1][0] >= level:
                    path.pop()
                path.append((level, heading))
                # Section body starts after the heading line.
                line_end = text.find("\n", pos)
                body_start = len(text) if line_end == -1 else line_end + 1
            else:
                body_start = 0
            body_end = boundaries[idx + 1][0] if idx + 1 < len(boundaries) else len(text)
            if body_start >= body_end or not text[body_start:body_end].strip():
                continue
            parts = [title] if title else []
            parts.extend(h for _, h in path if h != title)
            context = " > ".join(parts)
            out.extend(self._sentences.spans_in(text, body_start, body_end, context))
        return out

    @staticmethod
    def _headings(text: str) -> list[tuple[int, int, str]]:
        fenced: list[tuple[int, int]] = []
        fences = [m.start() for m in _FENCE_RE.finditer(text)]
        for a, b in zip(fences[::2], fences[1::2], strict=False):
            fenced.append((a, b))
        if len(fences) % 2:
            fenced.append((fences[-1], len(text)))
        out = []
        for m in _HEADING_RE.finditer(text):
            if any(a <= m.start() < b for a, b in fenced):
                continue
            out.append((m.start(), len(m.group(1)), m.group(2).strip()))
        return out


def make_chunker(strategy: str, size: int = 200, overlap: int = 40) -> Chunker:
    """Build a chunker by name. ``overlap`` is words for ``fixed``, sentences otherwise."""
    match strategy:
        case "fixed":
            return FixedWindowChunker(size, overlap)
        case "sentence":
            return SentenceChunker(size, min(overlap, 3))
        case "markdown":
            return MarkdownChunker(size, min(overlap, 3))
    raise ValueError(f"unknown chunking strategy: {strategy!r} (fixed, sentence, markdown)")
