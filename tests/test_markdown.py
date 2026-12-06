from __future__ import annotations

from hybrid_rag.markdown import heading_anchors, markdown_headings, slugify


def test_slugify_matches_github_anchors() -> None:
    assert slugify("Pre-vote & Check Quorum") == "pre-vote-check-quorum"
    assert slugify("  B-trees (on disk)  ") == "b-trees-on-disk"
    assert slugify("SQLSTATE 40001") == "sqlstate-40001"


def test_headings_skip_fenced_code() -> None:
    text = "# A\n\n```\n# not\n```\n\n## B ##\n"
    assert [(lvl, h) for _, lvl, h in markdown_headings(text)] == [(1, "A"), (2, "B")]


def test_heading_anchors_suffix_duplicates_in_order() -> None:
    headings = markdown_headings("# Notes\n\n## Notes\n\n### Example\n\n## Example\n\n## notes")
    assert heading_anchors(headings) == ["notes", "notes-1", "example", "example-1", "notes-2"]
