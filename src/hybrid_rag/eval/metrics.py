"""Standard IR metrics over a ranked list of document ids.

All functions take the ranked ids (best first, duplicates already removed) and the
graded relevance judgements for one query.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def recall_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """Fraction of relevant documents found in the top ``k``."""
    if not relevant:
        return 0.0
    return sum(1 for d in ranked[:k] if relevant.get(d, 0) > 0) / sum(1 for v in relevant.values() if v > 0)


def precision_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    if k <= 0:
        return 0.0
    return sum(1 for d in ranked[:k] if relevant.get(d, 0) > 0) / k


def hit_rate_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    return 1.0 if any(relevant.get(d, 0) > 0 for d in ranked[:k]) else 0.0


def mrr_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """Reciprocal rank of the first relevant document within the top ``k``."""
    for i, d in enumerate(ranked[:k], 1):
        if relevant.get(d, 0) > 0:
            return 1.0 / i
    return 0.0


def dcg(gains: Sequence[float]) -> float:
    return float(sum((math.pow(2.0, g) - 1.0) / math.log2(i + 2) for i, g in enumerate(gains)))


def ndcg_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """nDCG@k with exponential gain ``2^rel - 1`` (graded relevance)."""
    ideal = dcg(sorted((float(v) for v in relevant.values() if v > 0), reverse=True)[:k])
    if ideal == 0:
        return 0.0
    return dcg([float(relevant.get(d, 0)) for d in ranked[:k]]) / ideal


def dedupe(ids: Sequence[str]) -> list[str]:
    """Keep the first occurrence of each id (chunk hits -> document ranking)."""
    return list(dict.fromkeys(ids))
