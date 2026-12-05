"""Load documents from disk: a directory of text/markdown files or a JSONL corpus."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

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


_FRONT_MATTER_RE = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)", re.DOTALL)
_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")


def _scalar(raw: str) -> str | int | bool:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
        return raw[1:-1]
    if raw in ("true", "false"):
        return raw == "true"
    if re.fullmatch(r"-?\d+", raw):
        return int(raw)
    return raw


def parse_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """Split a leading ``---`` block of ``key: value`` lines from a Markdown document.

    A deliberately small YAML subset (no nesting): strings, integers, ``true``/``false``
    and inline lists ``[a, b]``. Returns ``({}, text)`` when there is no valid block, so
    a document that merely starts with a horizontal rule is left untouched.
    """
    match = _FRONT_MATTER_RE.match(text)
    if not match:
        return {}, text
    meta: dict[str, Any] = {}
    for line in match.group(1).splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, sep, value = line.partition(":")
        key = key.strip()
        if not sep or not _KEY_RE.match(key):
            return {}, text
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            meta[key] = [_scalar(v) for v in value[1:-1].split(",") if v.strip()]
        else:
            meta[key] = _scalar(value)
    return meta, text[match.end() :]


def load_directory(root: Path) -> Iterator[Document]:
    """Yield one document per text/markdown file under ``root`` (recursively).

    The document id is the path relative to ``root``, so re-ingesting the same tree
    replaces documents instead of duplicating them. Markdown front matter becomes
    document metadata (filterable at query time) alongside ``source`` and ``folder``.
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
        meta, text = parse_front_matter(text)
        title = meta.pop("title", None)
        folder = path.parent.relative_to(root).as_posix()
        meta.update(source=rel, folder="" if folder == "." else folder)
        yield Document(
            id=rel,
            text=text,
            title=str(title) if title else _title_from_markdown(text, path.stem.replace("-", " ").replace("_", " ")),
            metadata=meta,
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
