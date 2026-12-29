"""Benchmark incremental ingest: what re-ingesting a corpus costs after typical changes.

Builds an index from a corpus, then re-ingests it after each scenario and reports wall time
and how many chunks went to the embedding model versus how many reused a stored vector.
After every scenario the incrementally updated index is checked against a from-scratch
build of the same corpus (same chunks, same vectors); the script exits 1 on any difference.

    uv run python scripts/bench_ingest.py                                   # handbook chapters, hashing
    uv run python scripts/bench_ingest.py --embedder fastembed              # bge-small (real model)
    uv run python scripts/bench_ingest.py --corpus data/beir/scifact/corpus.jsonl --edit-fraction 0.01
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from hybrid_rag.embeddings import Embedder, make_embedder
from hybrid_rag.index import Index, IngestResult
from hybrid_rag.ingest.chunking import make_chunker
from hybrid_rag.ingest.loaders import load_jsonl
from hybrid_rag.models import Document

ROOT = Path(__file__).resolve().parent.parent


def edit(docs: list[Document], fraction: float, seed: int = 0) -> list[Document]:
    """Append one sentence to the end of ``fraction`` of the documents (a typical small edit)."""
    rnd = random.Random(seed)
    picked = set(rnd.sample(range(len(docs)), max(1, round(len(docs) * fraction))))
    return [
        replace(d, text=d.text.rstrip() + " This sentence was added in a later revision.\n") if i in picked else d
        for i, d in enumerate(docs)
    ]


def same_index(a: Index, b: Index) -> bool:
    """Same chunks (order aside: replaced documents move to the end) and same vectors."""
    ca, cb = (sorted(i.chunks(), key=lambda c: c.id) for i in (a, b))
    if ca != cb:
        return False
    ids = [c.id for c in ca]
    va, vb = a.vectors.get_vectors(ids), b.vectors.get_vectors(ids)
    # ONNX models can differ in the last float bits with batch composition (padding), so
    # vectors count as equal at cosine >= 0.9999 rather than bit for bit.
    return va.keys() == vb.keys() and all(float(np.dot(va[i], vb[i])) >= 0.9999 for i in ids)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, default=ROOT / "data" / "handbook-chapters" / "corpus.jsonl")
    ap.add_argument("--embedder", choices=["hashing", "fastembed"], default="hashing")
    ap.add_argument("--chunk-size", type=int, default=160)
    ap.add_argument("--edit-fraction", type=float, default=0.1, help="share of documents edited in that scenario")
    args = ap.parse_args()

    docs = list(load_jsonl(args.corpus))
    embedder: Embedder = make_embedder(args.embedder)

    def new_index() -> Index:
        return Index(make_chunker("markdown", args.chunk_size, 1), embedder)

    idx = new_index()
    edited = edit(docs, args.edit_fraction)
    retagged = [replace(d, metadata={**d.metadata, "owner": "platform"}) for d in edited]
    renamed = [replace(d, id=f"moved/{d.id}") for d in retagged]
    scenarios: list[tuple[str, list[Document], bool]] = [
        ("Cold build", docs, False),
        ("Re-ingest, nothing changed", docs, False),
        (f"{args.edit_fraction:.0%} of documents edited (one sentence appended)", edited, False),
        ("Metadata changed on every document", retagged, False),
        ("Every document renamed (new id, same text)", renamed, False),
        ("Forced full re-ingest (`--force`)", renamed, True),
    ]
    print(f"{args.corpus.parent.name}: {len(docs)} documents, embedder {embedder.name}\n")
    print("| Scenario | time (s) | docs skipped | chunks written | embedded | vectors reused | matches rebuild |")
    print("|---|---|---|---|---|---|---|")
    ok = True
    for name, corpus, force in scenarios:
        start = time.perf_counter()
        r: IngestResult = idx.ingest(corpus, force=force)
        idx.delete(sorted(set(idx.document_ids()) - {d.id for d in corpus}))  # what `ingest --prune` does
        elapsed = time.perf_counter() - start
        rebuilt = new_index()
        rebuilt.ingest(corpus)
        same = same_index(idx, rebuilt)
        ok &= same
        print(
            f"| {name} | {elapsed:.2f} | {r.unchanged}/{r.documents} | {r.chunks} | {r.embedded} "
            f"| {r.reused} | {'yes' if same else 'NO'} |"
        )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
