"""Tokenisation shared by BM25 and the hashing embedder.

Deliberately small and dependency free: lowercase, split on word characters, drop
English stopwords and apply a light suffix stemmer. Identifiers such as
``ERR_CONN_RESET`` or ``fsync`` are kept intact, which is where lexical search beats
dense embeddings.
"""

from __future__ import annotations

import re
from functools import lru_cache

_TOKEN_RE = re.compile(r"[\w][\w\-\.]*[\w]|[\w]", re.UNICODE)

STOPWORDS: frozenset[str] = frozenset(
    [
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "more",
        "most",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    ]
)


@lru_cache(maxsize=65536)
def stem(word: str) -> str:
    """A light, conservative suffix stemmer (plural and common verb endings)."""
    if len(word) <= 3 or not word.isalpha():
        return word
    for suffix, min_len in (("ies", 4), ("sses", 5), ("ness", 6), ("ing", 6), ("ed", 5)):
        if word.endswith(suffix) and len(word) >= min_len + len(suffix) - 2:
            if suffix == "ies":
                return word[:-3] + "y"
            if suffix == "sses":
                return word[:-2]
            return word[: -len(suffix)]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def raw_tokens(text: str) -> list[str]:
    """Lowercased word tokens, trailing punctuation inside tokens stripped."""
    return [t.strip(".-") for t in _TOKEN_RE.findall(text.lower()) if t.strip(".-")]


def tokenize(text: str) -> list[str]:
    """Tokens for lexical matching: stopwords removed, light stemming applied."""
    return [stem(t) for t in raw_tokens(text) if t not in STOPWORDS]
