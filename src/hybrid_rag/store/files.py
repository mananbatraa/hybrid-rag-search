"""Crash-safe file writes for index snapshots."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any


@contextmanager
def durable_open(path: Path, mode: str = "w") -> Iterator[IO[Any]]:
    """Open ``path`` for writing and fsync it on success, so later steps can rely on its bytes."""
    with path.open(mode, encoding=None if "b" in mode else "utf-8") as fh:
        yield fh
        fh.flush()
        os.fsync(fh.fileno())


def fsync_directory(directory: Path) -> None:
    """Make renames and new files in ``directory`` durable (a no-op where unsupported)."""
    if os.name != "posix":
        return
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def replace_durably(path: Path, text: str) -> None:
    """Atomically replace ``path``: a crash leaves either the old content or the new one."""
    tmp = path.with_name(path.name + ".tmp")
    with durable_open(tmp) as fh:
        fh.write(text)
    fsync_directory(path.parent)  # everything the new content refers to is on disk first
    tmp.replace(path)
    fsync_directory(path.parent)
