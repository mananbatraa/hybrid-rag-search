"""Markdown structure shared by chunking (heading paths, anchors) and passage-level eval."""

from __future__ import annotations

import re

_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)
_FENCE_RE = re.compile(r"^(```|~~~)", re.MULTILINE)
_SLUG_STRIP_RE = re.compile(r"[^a-z0-9]+")


def slugify(heading: str) -> str:
    """GitHub-style anchor: lowercase, runs of other characters become one hyphen."""
    return _SLUG_STRIP_RE.sub("-", heading.lower()).strip("-")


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


def heading_anchors(headings: list[tuple[int, int, str]]) -> list[str]:
    """Unique anchors for ``headings`` in document order.

    Repeated slugs get ``-1``, ``-2``... suffixes, the way GitHub renders them, so an
    anchor links to the right heading in a rendered Markdown file.
    """
    seen: dict[str, int] = {}
    out: list[str] = []
    for _, _, text in headings:
        base = slugify(text)
        n = seen.get(base, 0)
        out.append(base if n == 0 else f"{base}-{n}")
        seen[base] = n + 1
    return out
