from __future__ import annotations

from itertools import pairwise

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hybrid_rag.ingest.chunking import (
    FixedWindowChunker,
    MarkdownChunker,
    SentenceChunker,
    make_chunker,
)
from hybrid_rag.models import Chunk, Document


def _words(n: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_fixed_window_sizes_and_overlap() -> None:
    doc = Document("d", _words(25))
    chunks = FixedWindowChunker(size=10, overlap=3).chunk(doc)
    assert [len(c.text.split()) for c in chunks] == [10, 10, 10, 4]
    assert chunks[1].text.split()[:3] == chunks[0].text.split()[-3:]
    assert chunks[-1].text.split()[-1] == "w24"


def test_fixed_window_rejects_bad_config() -> None:
    with pytest.raises(ValueError, match="overlap"):
        FixedWindowChunker(size=10, overlap=10)
    with pytest.raises(ValueError, match="size"):
        FixedWindowChunker(size=0)


def test_offsets_point_into_original_text() -> None:
    text = "  Alpha beta.   Gamma delta!\n\nEpsilon zeta?  "
    doc = Document("d", text)
    for chunker in (FixedWindowChunker(3, 1), SentenceChunker(3, 0), MarkdownChunker(3, 0)):
        for c in chunker.chunk(doc):
            assert text[c.start : c.end] == c.text
            assert c.text == c.text.strip()


def test_sentence_chunker_never_splits_a_sentence() -> None:
    sents = [f"Sentence number {i} has exactly seven words." for i in range(10)]
    doc = Document("d", " ".join(sents))
    chunks = SentenceChunker(size=20, overlap_sentences=0).chunk(doc)
    for c in chunks:
        assert c.text.endswith(".")
        assert c.text.startswith("Sentence")
        assert len(c.text.split()) <= 20
    assert " ".join(c.text for c in chunks) == doc.text


def test_sentence_chunker_overlap_carries_last_sentence() -> None:
    sents = [f"S{i} a b c d." for i in range(6)]
    chunks = SentenceChunker(size=12, overlap_sentences=1).chunk(Document("d", " ".join(sents)))
    assert len(chunks) > 1
    for prev, nxt in pairwise(chunks):
        last_sentence = prev.text.split(". ")[-1]
        assert nxt.text.startswith(last_sentence.rstrip("."))


def test_sentence_chunker_windows_an_oversized_sentence() -> None:
    long = _words(50) + "."
    doc = Document("d", f"Short one. {long} Another short.")
    chunks = SentenceChunker(size=20, overlap_sentences=0).chunk(doc)
    assert all(len(c.text.split()) <= 20 for c in chunks)
    joined = " ".join(c.text for c in chunks)
    assert "w0" in joined and "w49." in joined and "Another short." in joined


def test_markdown_chunker_heading_path_context() -> None:
    text = (
        "# Guide\n\nIntro text.\n\n## Caching\n\nCache stuff.\n\n"
        "### Invalidation\n\nTTL stuff.\n\n## Queues\n\nQueue stuff."
    )
    chunks = MarkdownChunker(size=50).chunk(Document("g", text, title="Guide"))
    by_text = {c.text: c.context for c in chunks}
    assert by_text["Intro text."] == "Guide"
    assert by_text["Cache stuff."] == "Guide > Caching"
    assert by_text["TTL stuff."] == "Guide > Caching > Invalidation"
    assert by_text["Queue stuff."] == "Guide > Queues"
    assert all("#" not in c.text for c in chunks)


def test_markdown_chunker_ignores_headings_in_code_fences() -> None:
    text = "# Doc\n\nBefore.\n\n```bash\n# not a heading\necho hi\n```\n\nAfter."
    chunks = MarkdownChunker(size=100).chunk(Document("d", text, title="Doc"))
    assert len(chunks) == 1
    assert "# not a heading" in chunks[0].text
    assert chunks[0].context == "Doc"


def test_markdown_chunker_without_title_uses_headings_only() -> None:
    chunks = MarkdownChunker(size=50).chunk(Document("d", "## A\n\nText a.\n\n## B\n\nText b."))
    assert [c.context for c in chunks] == ["A", "B"]


def test_chunk_ids_and_positions_are_sequential() -> None:
    chunks = FixedWindowChunker(5, 0).chunk(Document("doc-1", _words(17), metadata={"k": "v"}))
    assert [c.id for c in chunks] == [f"doc-1#{i}" for i in range(4)]
    assert [c.position for c in chunks] == list(range(4))
    assert all(c.metadata == {"k": "v"} and c.doc_id == "doc-1" for c in chunks)


def test_empty_document_has_no_chunks() -> None:
    for name in ("fixed", "sentence", "markdown"):
        assert make_chunker(name).chunk(Document("d", "   \n\n ")) == []


def test_make_chunker_unknown() -> None:
    with pytest.raises(ValueError, match="unknown chunking"):
        make_chunker("semantic")


_text = st.lists(
    st.one_of(
        st.text(alphabet="abcdefg", min_size=1, max_size=8),
        st.sampled_from([". ", "! ", "\n\n", "\n# H\n", "\n## Sub\n", "```\n", "  "]),
    ),
    max_size=120,
).map(" ".join)


@settings(max_examples=150, deadline=None)
@given(text=_text, size=st.integers(1, 30), strategy=st.sampled_from(["fixed", "sentence", "markdown"]))
def test_every_word_is_covered_and_offsets_valid(text: str, size: int, strategy: str) -> None:
    chunker = make_chunker(strategy, size, min(1, size - 1) if strategy == "fixed" else 1)
    chunks = chunker.chunk(Document("d", text))
    for c in chunks:
        assert 0 <= c.start < c.end <= len(text)
        assert text[c.start : c.end] == c.text
    covered: set[int] = set()
    for c in chunks:
        covered.update(range(c.start, c.end))
    # Every non-heading word character must be in some chunk.
    import re

    heading_lines: set[int] = set()
    if strategy == "markdown":
        for m in re.finditer(r"^#{1,6}[ \t]+.+$", text, re.MULTILINE):
            heading_lines.update(range(m.start(), m.end()))
    for m in re.finditer(r"\S+", text):
        if m.start() in heading_lines:
            continue
        assert m.start() in covered, (m.group(), text)


def test_markdown_chunker_records_section_anchor_and_path() -> None:
    text = (
        "# Guide\n\nIntro text.\n\n## Caching & TTLs\n\nCache stuff.\n\n"
        "### Invalidation\n\nTTL stuff.\n\n## Queues\n\nQueue stuff."
    )
    chunks = MarkdownChunker(size=50).chunk(Document("g", text, title="Guide"))
    by_text = {c.text: c for c in chunks}
    # The document-title heading is not a section: the intro links to the document.
    assert by_text["Intro text."].anchor == "" and by_text["Intro text."].ref == "g"
    assert by_text["Intro text."].section == ""
    assert by_text["Cache stuff."].ref == "g#caching-ttls"
    assert by_text["Cache stuff."].section == "Caching & TTLs"
    assert by_text["TTL stuff."].ref == "g#invalidation"
    assert by_text["TTL stuff."].section == "Caching & TTLs > Invalidation"
    assert by_text["Queue stuff."].ref == "g#queues"


def test_markdown_chunker_dedupes_repeated_anchors_like_github() -> None:
    text = "## Setup\n\nFirst.\n\n## Usage\n\nUse.\n\n## Setup\n\nSecond.\n\n## Setup\n\nThird."
    chunks = MarkdownChunker(size=50).chunk(Document("d", text))
    assert [c.anchor for c in chunks] == ["setup", "usage", "setup-1", "setup-2"]


def test_section_anchor_survives_long_sections_split_into_many_chunks() -> None:
    body = " ".join(f"Sentence number {i} is here." for i in range(40))
    chunks = MarkdownChunker(size=30).chunk(Document("d", f"# D\n\n## Long part\n\n{body}", title="D"))
    assert len(chunks) > 3
    assert {c.ref for c in chunks} == {"d#long-part"}


@pytest.mark.parametrize("strategy", ["fixed", "sentence"])
def test_non_markdown_chunkers_have_no_anchor(strategy: str) -> None:
    chunks = make_chunker(strategy, 20, 2).chunk(Document("d", "## H\n\n" + _words(50), title="T"))
    assert chunks and all(c.anchor == "" and c.ref == "d" and c.section == "" for c in chunks)


def test_chunk_round_trips_anchor_and_loads_old_records() -> None:
    chunk = MarkdownChunker(size=50).chunk(Document("g", "# G\n\n## Part\n\nText.", title="G"))[0]
    assert Chunk.from_dict(chunk.to_dict()) == chunk
    old = chunk.to_dict()
    del old["anchor"]  # indexes saved before anchors existed
    assert Chunk.from_dict(old).anchor == ""
