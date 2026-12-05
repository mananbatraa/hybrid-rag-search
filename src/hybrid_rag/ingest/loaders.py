"""Load documents from disk: a directory of text/markdown files or a JSONL corpus."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from hybrid_rag.models import Document

TEXT_SUFFIXES = frozenset({".md", ".markdown", ".txt", ".rst"})


def _title_from_markdown(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
        if stripped:
            break
    return fallback


def load_directory(root: Path) -> Iterator[Document]:
    """Yield one document per text/markdown file under ``root`` (recursively).

    The document id is the path relative to ``root``, so re-ingesting the same tree
    replaces documents instead of duplicating them.
    """
    if not root.is_dir():
        raise NotADirectoryError(root)
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if not text.strip():
            continue
        rel = path.relative_to(root).as_posix()
        yield Document(
            id=rel,
            text=text,
            title=_title_from_markdown(text, path.stem.replace("-", " ").replace("_", " ")),
            metadata={"source": rel},
        )


def load_jsonl(path: Path) -> Iterator[Document]:
    """Yield documents from a BEIR-style ``corpus.jsonl`` (``_id``/``id``, ``title``, ``text``)."""
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            doc_id = row.get("_id", row.get("id"))
            if doc_id is None or "text" not in row:
                raise ValueError(f"{path}:{lineno}: each row needs an id and text")
            meta = row.get("metadata") or {}
            yield Document(
                id=str(doc_id), text=str(row["text"]), title=str(row.get("title") or ""), metadata=dict(meta)
            )
