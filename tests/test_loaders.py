from __future__ import annotations

from pathlib import Path

import pytest

from hybrid_rag.ingest.loaders import load_directory, load_jsonl, parse_front_matter


def test_front_matter_parsed() -> None:
    meta, body = parse_front_matter(
        '---\nteam: platform\nyear: 2024\ndraft: false\ntags: [kafka, "consumers"]\n# a comment\n---\n# Doc\n\nBody.'
    )
    assert meta == {"team": "platform", "year": 2024, "draft": False, "tags": ["kafka", "consumers"]}
    assert body == "# Doc\n\nBody."


@pytest.mark.parametrize(
    "text",
    [
        "# No front matter\n\n---\nkey: v\n---\n",
        "---\nnot a key value line\n---\nbody",
        "---\nunterminated: yes\nbody",
        "---\n\n---\nbody",
    ],
)
def test_front_matter_left_alone_when_invalid(text: str) -> None:
    meta, body = parse_front_matter(text)
    assert meta == {}
    assert body in (text, "body")


def test_load_directory_metadata(tmp_path: Path) -> None:
    (tmp_path / "ops").mkdir()
    (tmp_path / "ops" / "runbook.md").write_text("---\ntitle: Pager runbook\nteam: sre\n---\n# Heading\n\nText.")
    (tmp_path / "readme.txt").write_text("plain text")
    (tmp_path / "skip.bin").write_bytes(b"\x00")
    docs = {d.id: d for d in load_directory(tmp_path)}
    assert set(docs) == {"ops/runbook.md", "readme.txt"}
    runbook = docs["ops/runbook.md"]
    assert runbook.title == "Pager runbook" and runbook.text.startswith("# Heading")
    assert runbook.metadata == {"team": "sre", "source": "ops/runbook.md", "folder": "ops"}
    assert docs["readme.txt"].metadata == {"source": "readme.txt", "folder": ""}


def test_load_jsonl_errors(tmp_path: Path) -> None:
    bad = tmp_path / "c.jsonl"
    bad.write_text('{"_id": "a"}\n')
    with pytest.raises(ValueError, match="id and text"):
        list(load_jsonl(bad))
