"""Query-adaptive fusion: tilt the fusion weights per query from the query's surface form.

Lexical and dense retrieval fail on different queries. BM25 is near perfect on exact
identifiers (``SQLSTATE 40001``, ``max.poll.interval.ms``, ``InstallSnapshot``) that an
embedding model blurs into their neighbourhood, while dense retrieval wins on paraphrases
that share almost no words with the answer ("two doctors both go off call..."). Fixed
fusion weights have to pick one compromise for both.

The router looks only at the query text, so it costs microseconds and needs no training
data or extra model:

- ``lexical``: at least a third of the content words look like identifiers (mixed letters
  and digits, ``snake_case``, ``dotted.names``, ``camelCase`` / ``PascalCase``, ``ALLCAPS``,
  ``Header-Names``, codes of three or more digits). BM25's weight is multiplied by ``boost``.
- ``semantic``: no identifiers at all and at least ``min_semantic_words`` content words, the
  shape of a natural-language question or claim. The dense weight is multiplied by ``boost``.
- ``balanced``: everything else (short keyword queries, a single identifier in a sentence);
  the configured weights are used unchanged.

Weights are multiplied, never replaced, so a retriever switched off with weight 0 stays off.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from hybrid_rag.text import STOPWORDS


class Route(StrEnum):
    LEXICAL = "lexical"
    SEMANTIC = "semantic"
    BALANCED = "balanced"


# Same shape as the lexical tokenizer (identifiers with inner '-' / '.' stay whole), but
# case is kept because capitalisation is part of what makes a token look like an identifier.
_TOKEN_RE = re.compile(r"[\w][\w\-\.]*[\w]|[\w]", re.UNICODE)
_INNER_PUNCT_RE = re.compile(r"\w[_.]\w")
_CAMEL_RE = re.compile(r"[a-z][A-Z]|[A-Z]{2,}[a-z]")
_HEADER_RE = re.compile(r"^[A-Z0-9][A-Za-z0-9]*(?:-[A-Z0-9][A-Za-z0-9]*)+$")

LEXICAL_SHARE = 1 / 3
"""Share of content words that must look like identifiers for the ``lexical`` route."""


def is_identifier(token: str) -> bool:
    """Whether a (case-preserved) token looks like code, a config key, an error code or a name."""
    has_alpha = any(c.isalpha() for c in token)
    has_digit = any(c.isdigit() for c in token)
    if has_digit:
        # Mixed letters and digits (BM25, X25519, k1, RS256) or a code (429, 40001).
        return has_alpha or sum(c.isdigit() for c in token) >= 3
    if _INNER_PUNCT_RE.search(token):  # serialization_failure, max.poll.interval.ms
        return True
    if _CAMEL_RE.search(token):  # prevLogIndex, InstallSnapshot, XFetch
        return True
    letters = [c for c in token if c.isalpha()]
    if len(letters) >= 2 and all(c.isupper() for c in letters):  # SQLSTATE, RPC, DLQ, OR-SET
        return True
    return bool(_HEADER_RE.match(token))  # Retry-After, Idempotency-Key, G-Counter


@dataclass(frozen=True, slots=True)
class QueryRoute:
    route: Route
    identifiers: tuple[str, ...]
    content_words: int
    weights: dict[str, float]
    """The fusion weights this query is searched with (base weights times the route's boost)."""


def content_tokens(query: str) -> list[str]:
    """Case-preserved query tokens minus stopwords."""
    out = []
    for raw in _TOKEN_RE.findall(query):
        tok = raw.strip(".-")
        if tok and tok.lower() not in STOPWORDS:
            out.append(tok)
    return out


def route_query(
    query: str,
    base_weights: Mapping[str, float],
    boost: float = 2.0,
    *,
    min_semantic_words: int = 4,
) -> QueryRoute:
    """Classify ``query`` and return the fusion weights to search it with."""
    if boost < 1:
        raise ValueError("boost must be >= 1")
    tokens = content_tokens(query)
    identifiers = tuple(t for t in tokens if is_identifier(t))
    weights = {"bm25": 1.0, "dense": 1.0, **base_weights}
    if tokens and identifiers and len(identifiers) / len(tokens) >= LEXICAL_SHARE:
        route = Route.LEXICAL
        weights["bm25"] *= boost
    elif not identifiers and len(tokens) >= min_semantic_words:
        route = Route.SEMANTIC
        weights["dense"] *= boost
    else:
        route = Route.BALANCED
    return QueryRoute(route, identifiers, len(tokens), weights)
