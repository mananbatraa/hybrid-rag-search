"""Passage-level relevance judgements for long documents.

Document-level qrels cannot tell chunking strategies apart once a document is longer
than a chunk: any chunk of the right document counts as a hit. Passage-level qrels
name a section instead, as ``<doc id>#<heading slug>`` (``storage#b-trees``), and a
retrieved chunk counts for the section it mostly lies in.

Each Markdown document is partitioned at every heading of the judged level or higher
(``#`` .. ``##`` when the qrels name ``##`` sections). Text before the first such
heading is the document's intro, unit ``<doc id>#``. A chunk maps to the single unit
it overlaps most, so a chunk straddling two sections is credited to only one of them:
large or misaligned chunks are not rewarded for touching many sections.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from hybrid_rag.models import Chunk, Document

_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)
_FENCE_RE = re.compile(r"^(```|~~~)", re.MULTILINE)
_SLUG_STRIP_RE = re.compile(r"[^a-z0-9]+")

SEPARATOR = "#"


def slugify(heading: str) -> str:
    """GitHub-style anchor: lowercase, runs of other characters become one hyphen."""
    return _SLUG_STRIP_RE.sub("-", heading.lower()).strip("-")


def is_passage_id(unit: str) -> bool:
    return SEPARATOR in unit


def split_passage_id(unit: str) -> tuple[str, str]:
    doc_id, _, anchor = unit.partition(SEPARATOR)
    return doc_id, anchor


@dataclass(frozen=True, slots=True)
class Section:
    unit: str
    """``<doc id>#<slug>`` (``<doc id>#`` for the intro)."""
    level: int
    start: int
    end: int


def markdown_headings(text: str) -> list[tuple[int, int, str]]:
    """(offset, level, heading text) for every heading outside fenced code blocks."""
    fences = [m.start() for m in _FENCE_RE.finditer(text)]
    fenced = list(zip(fences[::2], fences[1::2], strict=False))
    if len(fences) % 2:
        fenced.append((fences[-1], len(text)))
    return [
        (m.start(), len(m.group(1)), m.group(2).strip())
        for m in _HEADING_RE.finditer(text)
        if not any(a <= m.start() < b for a, b in fenced)
    ]


def sections(doc: Document, max_level: int) -> list[Section]:
    """Partition ``doc`` at headings of level <= ``max_level``. Covers ``[0, len(text))`` exactly."""
    cuts = [(pos, level, slugify(h)) for pos, level, h in markdown_headings(doc.text) if level <= max_level]
    out: list[Section] = []
    first = cuts[0][0] if cuts else len(doc.text)
    if first > 0:
        out.append(Section(f"{doc.id}{SEPARATOR}", 0, 0, first))
    for i, (pos, level, slug) in enumerate(cuts):
        end = cuts[i + 1][0] if i + 1 < len(cuts) else len(doc.text)
        out.append(Section(f"{doc.id}{SEPARATOR}{slug}", level, pos, end))
    return out


class PassageMap:
    """Maps retrieved chunks to the judged unit (document or section) they belong to."""

    def __init__(self, corpus: Iterable[Document], judged_units: Iterable[str]) -> None:
        docs = {d.id: d for d in corpus}
        judged = {u for u in judged_units if is_passage_id(u)}
        self._sections: dict[str, list[Section]] = {}
        self.level = 0
        if not judged:
            return
        # The judged level is the deepest heading level any judged anchor sits at, so every
        # judged section is a unit of the partition. Levels are found per document.
        levels: list[int] = []
        by_doc: dict[str, set[str]] = {}
        for unit in judged:
            doc_id, anchor = split_passage_id(unit)
            if doc_id not in docs:
                raise ValueError(f"qrels reference unknown documents: [{doc_id!r}]")
            by_doc.setdefault(doc_id, set()).add(anchor)
        for doc_id, anchors in by_doc.items():
            found: dict[str, int] = {}  # slug -> shallowest level it appears at
            for _, level, h in markdown_headings(docs[doc_id].text):
                found[slugify(h)] = min(level, found.get(slugify(h), level))
            missing = sorted(a for a in anchors if a and a not in found)
            if missing:
                raise ValueError(f"qrels reference unknown sections of {doc_id!r}: {missing[:5]}")
            levels.extend(found[a] for a in anchors if a)
        self.level = max(levels, default=1)
        for doc in docs.values():
            parts = sections(doc, self.level)
            slugs = [s.unit for s in parts]
            dupes = sorted({u for u in slugs if slugs.count(u) > 1})
            if dupes and doc.id in by_doc:
                raise ValueError(f"ambiguous section anchors in {doc.id!r}: {dupes[:5]}")
            self._sections[doc.id] = parts

    @property
    def enabled(self) -> bool:
        return bool(self._sections)

    def sections_of(self, doc_id: str) -> list[Section]:
        return list(self._sections.get(doc_id, ()))

    def unit(self, chunk: Chunk) -> str:
        """The section ``chunk`` overlaps most (first on ties); the doc id when not partitioned."""
        parts = self._sections.get(chunk.doc_id)
        if not parts:
            return chunk.doc_id
        best, best_overlap = parts[0].unit, -1
        for s in parts:
            overlap = min(chunk.end, s.end) - max(chunk.start, s.start)
            if overlap > best_overlap:
                best, best_overlap = s.unit, overlap
        return best


def judged_units(qrels: Mapping[str, Mapping[str, int]]) -> set[str]:
    return {u for rel in qrels.values() for u in rel}
