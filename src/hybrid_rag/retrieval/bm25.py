"""Okapi BM25 over an inverted index, implemented from scratch.

Supports incremental adds and removals (documents can be re-ingested), with IDF and
average length computed at query time from live statistics. Scoring accumulates
per-posting contributions in a dict, so cost is proportional to the postings of the
query terms rather than to the corpus size.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter
from collections.abc import Callable, Iterable

from hybrid_rag.text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75, tokenizer: Callable[[str], list[str]] = tokenize) -> None:
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("require k1 >= 0 and 0 <= b <= 1")
        self.k1 = k1
        self.b = b
        self._tokenize = tokenizer
        self._postings: dict[str, dict[str, int]] = {}
        self._lengths: dict[str, int] = {}
        self._terms: dict[str, tuple[str, ...]] = {}
        self._total_len = 0

    def __len__(self) -> int:
        return len(self._lengths)

    def __contains__(self, item_id: object) -> bool:
        return item_id in self._lengths

    @property
    def vocabulary_size(self) -> int:
        return len(self._postings)

    def add(self, items: Iterable[tuple[str, str]]) -> None:
        """Index ``(id, text)`` pairs. Re-adding an id replaces it."""
        for item_id, text in items:
            if item_id in self._lengths:
                self.remove([item_id])
            tf = Counter(self._tokenize(text))
            self._lengths[item_id] = sum(tf.values())
            self._terms[item_id] = tuple(tf)
            self._total_len += self._lengths[item_id]
            for term, count in tf.items():
                self._postings.setdefault(term, {})[item_id] = count

    def remove(self, item_ids: Iterable[str]) -> None:
        for item_id in item_ids:
            length = self._lengths.pop(item_id, None)
            if length is None:
                continue
            self._total_len -= length
            for term in self._terms.pop(item_id, ()):
                posting = self._postings.get(term)
                if posting is None:
                    continue
                posting.pop(item_id, None)
                if not posting:
                    del self._postings[term]

    def idf(self, term: str) -> float:
        """BM25+ style non-negative IDF: ``ln(1 + (N - df + 0.5) / (df + 0.5))``."""
        n = len(self._lengths)
        df = len(self._postings.get(term, ()))
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> dict[str, float]:
        """Score every item sharing at least one term with the query."""
        if not self._lengths:
            return {}
        avg_len = self._total_len / len(self._lengths) or 1.0
        k1, b = self.k1, self.b
        acc: dict[str, float] = {}
        # Each distinct query term counts once per occurrence (query term frequency).
        for term, qtf in Counter(self._tokenize(query)).items():
            posting = self._postings.get(term)
            if not posting:
                continue
            idf = self.idf(term) * qtf
            for item_id, tf in posting.items():
                norm = k1 * (1.0 - b + b * self._lengths[item_id] / avg_len)
                acc[item_id] = acc.get(item_id, 0.0) + idf * tf * (k1 + 1.0) / (tf + norm)
        return acc

    def search(self, query: str, k: int = 10, allow: Callable[[str], bool] | None = None) -> list[tuple[str, float]]:
        """Top-``k`` ``(id, score)`` pairs, best first; ties broken by id for determinism.

        ``allow`` pre-filters candidates (e.g. a metadata filter) before top-k selection.
        """
        if k <= 0:
            return []
        scored = self.scores(query)
        items = scored.items() if allow is None else ((i, s) for i, s in scored.items() if allow(i))
        return heapq.nsmallest(k, items, key=lambda kv: (-kv[1], kv[0]))
