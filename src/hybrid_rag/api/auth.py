"""API keys: who may call the HTTP API, and which documents each caller can see.

Keys live in a JSON file (``RAG_API_KEYS_FILE``) that stores only their SHA-256::

    {"keys": [
      {"name": "ingest-job", "sha256": "...", "role": "writer"},
      {"name": "support-bot", "sha256": "...", "role": "reader",
       "filter": {"metadata": {"audience": ["public", "support"]}}}
    ]}

A reader's ``filter`` uses the request filter syntax and is AND-ed into every retrieval,
so documents outside it never become candidates, sources for the LLM, or listing entries.
Loading is strict: an unknown field (a misspelt ``filter``, say) or an empty filter stops the
server instead of quietly granting access to everything.

A plain SHA-256 is enough because keys are 256-bit random strings, not passwords.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, ValidationError, model_validator

from hybrid_rag.api.schemas import FilterIn
from hybrid_rag.retrieval.filters import MetadataFilter, combine
from hybrid_rag.store.files import replace_durably


class Role(StrEnum):
    READER = "reader"
    """Search, ask, list documents and read stats, within the key's filter."""
    WRITER = "writer"
    """Everything a reader can do, plus ingesting and deleting documents."""


@dataclass(frozen=True, slots=True)
class Principal:
    """The authenticated caller."""

    name: str
    role: Role
    scope: MetadataFilter | None = None
    """Documents this caller may see; ``None`` means all of them."""

    def restrict(self, requested: MetadataFilter | None) -> MetadataFilter | None:
        """The filter to run: the caller's own request, narrowed to what the key may see."""
        return combine(self.scope, requested)


ANONYMOUS = Principal("anonymous", Role.WRITER)
"""Every caller, when no key file is configured."""


class KeyEntry(BaseModel):
    model_config = {"extra": "forbid"}

    name: str = Field(min_length=1, max_length=100)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    role: Role = Role.READER
    filter: FilterIn | None = None

    @model_validator(mode="after")
    def _valid(self) -> KeyEntry:
        if self.filter is None:
            return self
        if self.role is Role.WRITER:
            raise ValueError(f"key {self.name!r}: only reader keys can have a filter")
        if self.filter.to_filter() is None:
            raise ValueError(f"key {self.name!r}: the filter is empty; remove it to allow every document")
        return self


class KeyFile(BaseModel):
    model_config = {"extra": "forbid"}

    keys: list[KeyEntry] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self) -> KeyFile:
        for what, values in (("name", [k.name for k in self.keys]), ("sha256", [k.sha256 for k in self.keys])):
            if len(set(values)) != len(values):
                raise ValueError(f"two keys have the same {what}")
        return self


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def read_key_file(path: Path) -> KeyFile:
    try:
        return KeyFile.model_validate_json(path.read_bytes())
    except OSError as exc:
        raise ValueError(f"cannot read API key file {path}: {exc.strerror}") from exc
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'file'}: {e['msg']}" for e in exc.errors())
        raise ValueError(f"invalid API key file {path}: {problems}") from exc


def create_key(path: Path, name: str, role: Role, scope: dict[str, Any] | None = None) -> str:
    """Add a new key to ``path`` (created if missing) and return it; only its hash is stored."""
    key = "rag_" + secrets.token_urlsafe(32)
    entry: dict[str, Any] = {"name": name, "sha256": hash_key(key), "role": role}
    if scope is not None:
        entry["filter"] = scope
    existing = read_key_file(path).model_dump(mode="json", exclude_none=True)["keys"] if path.exists() else []
    data = {"keys": [*existing, entry]}
    try:
        KeyFile.model_validate(data)
    except ValidationError as exc:
        raise ValueError("; ".join(e["msg"] for e in exc.errors())) from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_durably(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return key


class Keyring:
    """Looks callers up by the hash of the key they present."""

    def __init__(self, entries: list[KeyEntry]) -> None:
        self._by_hash = {
            e.sha256: Principal(e.name, e.role, e.filter.to_filter() if e.filter is not None else None) for e in entries
        }

    @classmethod
    def load(cls, path: Path) -> Keyring:
        return cls(read_key_file(path).keys)

    def authenticate(self, key: str) -> Principal | None:
        # Comparing hashes leaks nothing useful through timing: a caller cannot pick a key
        # whose SHA-256 shares a chosen prefix with a stored one.
        return self._by_hash.get(hash_key(key))


_bearer = HTTPBearer(auto_error=False, description="API key, when the server has RAG_API_KEYS_FILE set")


def current_principal(
    request: Request, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]
) -> Principal:
    keyring: Keyring | None = request.app.state.keyring
    if keyring is None:
        return ANONYMOUS
    principal = keyring.authenticate(credentials.credentials) if credentials is not None else None
    if principal is None:
        detail = "missing API key" if credentials is None else "invalid API key"
        raise HTTPException(401, f"{detail} (send Authorization: Bearer <key>)", {"WWW-Authenticate": "Bearer"})
    return principal


Caller = Annotated[Principal, Depends(current_principal)]


def require_writer(caller: Caller) -> Principal:
    if caller.role is not Role.WRITER:
        raise HTTPException(403, f"API key {caller.name!r} is read-only")
    return caller


Writer = Annotated[Principal, Depends(require_writer)]
