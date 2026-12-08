"""Benchmark BM25 top-k search: exhaustive scoring vs MaxScore pruning.

Runs every query both ways, checks the results are identical (ids, order and scores) and
prints a Markdown table of per-query latency. Exits 1 if any result differs.

    uv run python scripts/bench_bm25.py                        # synthetic Zipf corpus, 100k docs
    uv run python scripts/bench_bm25.py --docs 20000
    uv run python scripts/bench_bm25.py --dataset data/beir/scifact   # real corpus + queries

The synthetic corpus draws words from a Zipf distribution (like natural text: a few very
common terms with long posting lists, a long tail of rare ones); each query is 2-6 words
sampled from a random document.
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from hybrid_rag.eval.dataset import load_beir
from hybrid_rag.retrieval.bm25 import BM25Index


def synthetic(n_docs: int, vocab: int = 30_000, avg_len: int = 60, seed: int = 0) -> list[tuple[str, str]]:
    rng = np.random.default_rng(seed)
    p = 1.0 / np.arange(1, vocab + 1) ** 1.07
    p /= p.sum()
    words = [f"w{i}" for i in range(vocab)]
    lengths = rng.poisson(avg_len, n_docs) + 5
    ids = rng.choice(vocab, size=int(lengths.sum()), p=p)
    docs, offset = [], 0
    for i, n in enumerate(lengths):
        docs.append((f"d{i}", " ".join(words[j] for j in ids[offset : offset + n])))
        offset += n
    return docs


def sample_queries(docs: list[tuple[str, str]], n: int, seed: int = 1) -> list[str]:
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        tokens = rnd.choice(docs)[1].split()
        out.append(" ".join(rnd.sample(tokens, min(len(tokens), rnd.randint(2, 6)))))
    return out


def timed(fn: Callable[[], object]) -> tuple[float, object]:
    start = time.perf_counter()
    result = fn()
    return (time.perf_counter() - start) * 1000.0, result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, help="BEIR-layout directory (default: synthetic corpus)")
    ap.add_argument("--docs", type=int, default=100_000, help="synthetic corpus size")
    ap.add_argument("--queries", type=int, default=300, help="synthetic query count")
    ap.add_argument("-k", type=int, nargs="+", default=[10, 50], help="top-k values (50 = hybrid candidate depth)")
    args = ap.parse_args()

    if args.dataset:
        ds = load_beir(args.dataset)
        docs = [(d.id, f"{d.title}\n{d.text}") for d in ds.corpus]
        queries = list(ds.queries.values())
        name = ds.name
    else:
        docs = synthetic(args.docs)
        queries = sample_queries(docs, args.queries)
        name = f"synthetic Zipf ({args.docs:,} docs)"

    idx = BM25Index()
    build_ms, _ = timed(lambda: idx.add(docs))
    stats = f"{len(docs):,} docs, {idx.vocabulary_size:,} terms, {len(queries)} queries"
    print(f"{name}: {stats}, indexed in {build_ms / 1000:.1f} s\n")
    # First pruned pass computes each query term's bound once (cached until the next write).
    cold_ms, _ = timed(lambda: [idx.search(q, max(args.k)) for q in queries])

    print("| k | exhaustive p50 / p95 (ms) | pruned p50 / p95 (ms) | mean speedup | identical |")
    print("|---|---|---|---|---|")
    ok = True
    for k in args.k:
        ex_t, pr_t, same = [], [], 0
        for q in queries:
            t_ex, r_ex = timed(lambda q=q, k=k: idx.search(q, k, prune=False))
            t_pr, r_pr = timed(lambda q=q, k=k: idx.search(q, k))
            ex_t.append(t_ex)
            pr_t.append(t_pr)
            same += r_ex == r_pr
        ok &= same == len(queries)

        def p(ts: list[float], pct: int) -> float:
            return statistics.quantiles(ts, n=100)[pct - 1]

        print(
            f"| {k} | {p(ex_t, 50):.2f} / {p(ex_t, 95):.2f} | {p(pr_t, 50):.2f} / {p(pr_t, 95):.2f} "
            f"| {sum(ex_t) / sum(pr_t):.1f}x | {same}/{len(queries)} |"
        )
    print(f"\nFirst pruned pass (computes term bounds): {cold_ms / len(queries):.2f} ms/query.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
