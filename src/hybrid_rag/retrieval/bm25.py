"""Okapi BM25 over an inverted index, implemented from scratch.

Supports incremental adds and removals (documents can be re-ingested), with IDF and
average length computed at query time from live statistics. Scoring is term-at-a-time:
per-posting contributions accumulate in a dict, so cost is proportional to the postings
of the query terms rather than to the corpus size.

Top-``k`` search adds exact MaxScore-style dynamic pruning (Turtle & Flood, 1995). Each
query term has an upper bound on what it can add to any item's score (its IDF times the
largest tf-saturation value in its posting list). Terms are processed rarest first;
once the ``k``-th best partial score exceeds the sum of the bounds of the terms not yet
processed, no unseen item can reach the top ``k``, so the long posting lists of common
terms only update the items already accumulated (and candidates that can no longer
catch up are dropped). The result is identical to exhaustive scoring, scores included:
both paths add each item's term contributions in the same order.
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
        # Per-term max of the tf-saturation factor; depends on the average length, so any
        # write invalidates it. Filled lazily by top-k search (one pass over a posting).
        self._max_tf_factor: dict[str, float] = {}

    def __len__(self) -> int:
        return len(self._lengths)

    def __contains__(self, item_id: object) -> bool:
        return item_id in self._lengths

    @property
    def vocabulary_size(self) -> int:
        return len(self._postings)

    def add(self, items: Iterable[tuple[str, str]]) -> None:
        """Index ``(id, text)`` pairs. Re-adding an id replaces it."""
        self._max_tf_factor = {}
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
        self._max_tf_factor = {}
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

    def _query_terms(self, query: str) -> list[tuple[str, float, dict[str, int]]]:
        """``(term, idf * qtf, posting)`` for query terms in the index, rarest first.

        The order is canonical: exhaustive and pruned scoring both add contributions in it,
        so they produce bit-identical scores.
        """
        terms = []
        for term, qtf in Counter(self._tokenize(query)).items():
            posting = self._postings.get(term)
            if posting:
                terms.append((term, self.idf(term) * qtf, posting))
        terms.sort(key=lambda t: (-t[1], t[0]))
        return terms

    def _norms(self) -> tuple[float, float, float]:
        avg_len = self._total_len / len(self._lengths) or 1.0
        return self.k1, self.b, avg_len

    def scores(self, query: str) -> dict[str, float]:
        """Score every item sharing at least one term with the query (exhaustive)."""
        if not self._lengths:
            return {}
        k1, b, avg_len = self._norms()
        lengths = self._lengths
        acc: dict[str, float] = {}
        for _, weight, posting in self._query_terms(query):
            for item_id, tf in posting.items():
                norm = k1 * (1.0 - b + b * lengths[item_id] / avg_len)
                acc[item_id] = acc.get(item_id, 0.0) + weight * tf * (k1 + 1.0) / (tf + norm)
        return acc

    def search(
        self,
        query: str,
        k: int = 10,
        allow: Callable[[str], bool] | None = None,
        *,
        prune: bool = True,
    ) -> list[tuple[str, float]]:
        """Top-``k`` ``(id, score)`` pairs, best first; ties broken by id for determinism.

        ``allow`` pre-filters candidates (e.g. a metadata filter) before top-k selection.
        ``prune=False`` scores every matching item (the reference the pruned path must equal).
        """
        if k <= 0 or not self._lengths:
            return []
        if prune:
            scored = self._pruned_scores(query, k, allow)
        else:
            scored = self.scores(query)
            if allow is not None:
                scored = {i: s for i, s in scored.items() if allow(i)}
        return heapq.nsmallest(k, scored.items(), key=lambda kv: (-kv[1], kv[0]))

    def _max_factor(self, term: str, posting: dict[str, int], k1: float, b: float, avg_len: float) -> float:
        cached = self._max_tf_factor.get(term)
        if cached is None:
            lengths = self._lengths
            cached = max(
                tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * lengths[i] / avg_len)) for i, tf in posting.items()
            )
            self._max_tf_factor[term] = cached
        return cached

    def _pruned_scores(self, query: str, k: int, allow: Callable[[str], bool] | None) -> dict[str, float]:
        """Exact scores for a superset of the top ``k`` (MaxScore pruning, see module doc)."""
        terms = self._query_terms(query)
        if not terms:
            return {}
        k1, b, avg_len = self._norms()
        lengths = self._lengths
        bounds = [weight * self._max_factor(term, posting, k1, b, avg_len) for term, weight, posting in terms]
        # rest[i]: the most terms i.. can add to any item. Inflated slightly so float
        # rounding in the sums can never make a bound fall below a real score.
        rest = [0.0] * (len(terms) + 1)
        for i in range(len(terms) - 1, -1, -1):
            rest[i] = rest[i + 1] + bounds[i]
        rest = [r * (1.0 + 1e-9) + 1e-12 for r in rest]

        acc: dict[str, float] = {}
        rejected: set[str] = set()
        admitting = True
        for i, (_, weight, posting) in enumerate(terms):
            if admitting and len(acc) >= k and rest[i] < (threshold := heapq.nlargest(k, acc.values())[-1]):
                # No item outside ``acc`` can reach the k-th score any more; drop the
                # accumulated items that cannot catch up either.
                admitting = False
                acc = {d: s for d, s in acc.items() if s + rest[i] >= threshold}
            elif not admitting:  # tighten the candidate set as the threshold rises
                threshold = heapq.nlargest(k, acc.values())[-1]
                acc = {d: s for d, s in acc.items() if s + rest[i] >= threshold}
            if admitting:
                for item_id, tf in posting.items():
                    if item_id not in acc:
                        if item_id in rejected:
                            continue
                        if allow is not None and not allow(item_id):
                            rejected.add(item_id)
                            continue
                    norm = k1 * (1.0 - b + b * lengths[item_id] / avg_len)
                    acc[item_id] = acc.get(item_id, 0.0) + weight * tf * (k1 + 1.0) / (tf + norm)
            elif len(acc) < len(posting):  # walk the candidates, probe the posting (values only change)
                for item_id, s in acc.items():
                    probed = posting.get(item_id)
                    if probed:
                        norm = k1 * (1.0 - b + b * lengths[item_id] / avg_len)
                        acc[item_id] = s + weight * probed * (k1 + 1.0) / (probed + norm)
            else:
                for item_id, tf in posting.items():
                    partial = acc.get(item_id)
                    if partial is not None:
                        norm = k1 * (1.0 - b + b * lengths[item_id] / avg_len)
                        acc[item_id] = partial + weight * tf * (k1 + 1.0) / (tf + norm)
        return acc
