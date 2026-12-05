"""Rank fusion: combine ranked lists from several retrievers into one."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[str]],
    k: int = 60,
    weights: Mapping[str, float] | None = None,
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion (Cormack, Clarke & Buettcher, SIGIR 2009).

    ``score(d) = sum_r w_r / (k + rank_r(d))`` with 1-based ranks. RRF needs no score
    calibration between retrievers, which is why it is the default here: BM25 scores
    are unbounded while cosine similarities live in [-1, 1].
    Ties are broken by best single rank, then id, so output is deterministic.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    fused: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    for name, ranked in rankings.items():
        w = 1.0 if weights is None else weights.get(name, 1.0)
        if w == 0:
            continue
        seen: set[str] = set()
        for rank, item in enumerate(ranked, start=1):
            if item in seen:  # a retriever listing an item twice only counts once
                continue
            seen.add(item)
            fused[item] = fused.get(item, 0.0) + w / (k + rank)
            best_rank[item] = min(best_rank.get(item, rank), rank)
    return sorted(fused.items(), key=lambda kv: (-kv[1], best_rank[kv[0]], kv[0]))


def weighted_score_fusion(
    scored: Mapping[str, Sequence[tuple[str, float]]],
    weights: Mapping[str, float] | None = None,
) -> list[tuple[str, float]]:
    """Convex combination of min-max normalised scores (the usual alternative to RRF).

    Items missing from a retriever's list contribute 0 for that retriever. Included
    so the evaluation harness can compare it against RRF.
    """
    fused: dict[str, float] = {}
    for name, results in scored.items():
        if not results:
            continue
        w = 1.0 if weights is None else weights.get(name, 1.0)
        values = [s for _, s in results]
        lo, hi = min(values), max(values)
        span = hi - lo
        for item, s in results:
            norm = 1.0 if span == 0 else (s - lo) / span
            fused[item] = fused.get(item, 0.0) + w * norm
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
