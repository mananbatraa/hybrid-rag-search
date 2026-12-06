# Hybrid RAG Search

[![CI](https://github.com/mananbatraa/hybrid-rag-search/actions/workflows/ci.yml/badge.svg)](https://github.com/mananbatraa/hybrid-rag-search/actions/workflows/ci.yml)

A retrieval-augmented search service built around **retrieval quality and measurement**:
BM25 and dense embeddings fused with **reciprocal rank fusion**, optional **cross-encoder
reranking**, **Qdrant** as the vector store, a **FastAPI** search API, grounded answers from
**Claude** with **verifiable, section-aware citations** (`doc#heading-anchor` plus the exact
character span), and an **evaluation harness** (recall@k,
MRR, nDCG, complete@k for multi-passage questions, LLM-judged faithfulness, per-query error
analysis) that produces the tables below.
Query-time **metadata filters** run inside both retrievers, answers can **stream over SSE**, and
repeated searches hit an index-versioned **LRU cache**.

The BM25 index, chunkers, fusion, metrics and citation handling are implemented from scratch;
models (fastembed ONNX embeddings and cross-encoders), the vector database and the LLM sit behind
small protocols so every stage can be swapped and unit-tested without network access.

## Contents

- [Architecture](#architecture)
- [Quick start](#quick-start)
- [HTTP API](#http-api)
- [Configuration](#configuration)
- [Evaluation](#evaluation)
- [Design decisions](#design-decisions)
- [Testing](#testing)
- [Project layout](#project-layout)

## Architecture

```mermaid
flowchart LR
  subgraph Ingest
    D[Documents<br/>.md / .txt / JSONL] --> C[Chunker<br/>markdown / sentence / fixed]
    C -->|chunk text + heading path<br/>+ char offsets| E[Embedder<br/>bge-small / hashing]
    C --> B[(BM25 inverted index)]
    E --> V[(Vector store<br/>Qdrant / in-memory)]
    C --> S[(Chunk store<br/>chunks.jsonl)]
  end
  subgraph Query
    Q[Query + metadata filter] --> K{LRU cache<br/>keyed by index generation}
    K -->|miss| B2[BM25 top-50<br/>pre-filtered]
    K -->|miss| V2[Dense top-50<br/>Qdrant payload filter]
    B2 --> F[Reciprocal rank fusion]
    V2 --> F
    F --> R[Cross-encoder rerank<br/>top-30, optional]
    R --> H[Hits with per-retriever ranks]
    K -->|hit| H
    H --> L[Claude: answer with numbered sources]
    L --> P[Citation parser<br/>validates n, maps to doc span]
  end
  B -.-> B2
  V -.-> V2
  S -.-> H
```

```mermaid
sequenceDiagram
  participant Client
  participant API as FastAPI
  participant Ret as HybridRetriever
  participant LLM as Claude
  Client->>API: POST /answer {"question": ...}
  API->>Ret: search(question, k=6)
  Ret->>Ret: BM25 + dense -> RRF -> rerank
  Ret-->>API: hits (chunk text, doc_id, start/end, ranks)
  API->>LLM: system rules + <source id="n"> blocks
  LLM-->>API: "... [1, 3]"
  API->>API: drop citations to unknown sources, map [n] to doc spans
  API-->>Client: answer, citations[{doc_id, start, end, snippet}], sources
```

## Quick start

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-extras                       # 'models' extra = fastembed (ONNX embeddings + rerankers)

# Index the bundled handbook (35 Markdown docs) and search it
uv run hybrid-rag ingest data/handbook/docs
uv run hybrid-rag search "what happens when a cached item expires and everyone misses at once"
uv run hybrid-rag search "max.poll.interval.ms" --mode bm25

# Real embeddings and reranking (downloads ~100 MB of ONNX models on first use)
export RAG_EMBEDDER=fastembed RAG_RERANKER=cross-encoder RAG_INDEX_DIR=var/index-bge
uv run hybrid-rag ingest data/handbook/docs

# Metadata filters (repeat a key to OR values; front matter in .md files becomes metadata)
uv run hybrid-rag search "consumer rebalancing" --filter doc_id=kafka-consumer-groups.md
uv run hybrid-rag search "retries" --filter team=payments --filter "year>=2024"   # with your own metadata

# Cited answers from Claude
ant auth login            # or: export ANTHROPIC_API_KEY=...
uv run hybrid-rag ask "Why do retries need jitter?"
uv run hybrid-rag ask "Why do retries need jitter?" --stream     # print tokens as they arrive

# HTTP API
uv run hybrid-rag serve --port 8000
```

With Docker (API + Qdrant):

```bash
docker compose up -d --build --wait
uv run python scripts/smoke_api.py http://localhost:8000   # ingests the handbook, runs checks
RAG_EMBEDDER=fastembed RAG_RERANKER=cross-encoder docker compose up -d   # real models
```

## HTTP API

Interactive docs at `/docs`. Every response carries a `Server-Timing` header.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/documents` | Ingest up to 1000 documents; re-ingesting an id replaces it |
| `DELETE` | `/documents/{id}` | Remove a document from every index |
| `POST` | `/search` | Ranked chunks; `mode` = `hybrid` / `bm25` / `dense`, `fusion` = `rrf` / `weighted`, `rerank` |
| `POST` | `/answer` | Claude answer with citations (503 without credentials, 422 on refusal) |
| `POST` | `/answer/stream` | The same answer as Server-Sent Events: `sources`, `delta`..., then `done` or `error` |
| `GET` | `/stats` | Document, chunk, vector and vocabulary counts, active models, cache hit/miss counts |

`/search`, `/answer` and `/answer/stream` accept an optional `filter`:

```jsonc
{
  "query": "retry storms",
  "filter": {
    "doc_ids": ["exponential-backoff-jitter", "circuit-breaker"],   // optional allow-list
    "metadata": {
      "team": ["payments", "platform"],   // any of (a list-valued field matches if any element does)
      "year": {"gte": 2024},              // numeric range: gt / gte / lt / lte
      "draft": false                      // equality: string, integer or boolean
    }
  }
}
```

Conditions are AND-ed. Filters are applied **before** top-k selection in each retriever (a mask in
the in-memory store, a native payload filter inside Qdrant's HNSW search, an allow-predicate in
BM25), so a selective filter still returns `k` results. Document metadata comes from the
`metadata` field on ingest, or from `key: value` front matter when ingesting a directory of
Markdown files (`source` and `folder` are added automatically).

Streaming (`curl -N` keeps the connection unbuffered):

```text
$ curl -N localhost:8000/answer/stream -H 'content-type: application/json' -d '{"question": "Why add jitter?"}'
event: sources
data: [{"chunk_id": "exponential-backoff-jitter#1", "doc_id": "exponential-backoff-jitter", ...}]

event: delta
data: {"text": "Without jitter, clients that failed together retry"}

event: delta
data: {"text": " together, so every retry wave hits the recovering service at once [1]."}

event: done
data: {"answer": "...", "citations": [{"number": 1, "doc_id": "exponential-backoff-jitter", ...}], ...}
```

Citation markers in `delta` events are raw model output; the `done` event carries the validated
answer (unknown citation numbers removed) with document spans. An `error` event after some deltas
means the partial text must be discarded.
| `GET` | `/healthz` | Liveness |

```bash
curl -s localhost:8000/answer -H 'content-type: application/json' \
  -d '{"question": "How does a client retry a payment safely?", "k": 6}'
# Example response (abridged)
```

```jsonc
{
  "answer": "The client sends a unique Idempotency-Key header; the server stores the key with the response and returns the stored response on a retry instead of executing again [1]. Retries should also use exponential backoff with jitter [2].",
  "grounded": true,
  "citations": [
    {"number": 1, "doc_id": "idempotency-keys", "ref": "idempotency-keys#protocol", "anchor": "protocol",
     "title": "Idempotency keys", "section": "Protocol", "start": 229, "end": 628, "snippet": "The client generates a unique key, ..."},
    {"number": 2, "doc_id": "exponential-backoff-jitter", "ref": "exponential-backoff-jitter#why-jitter-matters",
     "section": "Why jitter matters", "start": 499, "end": 964, "snippet": "If thousands of clients fail at the same moment, ..."}
  ],
  "cited_sections": [
    {"ref": "idempotency-keys#protocol", "title": "Idempotency keys", "section": "Protocol", "citations": [1]},
    {"ref": "exponential-backoff-jitter#why-jitter-matters", "title": "Exponential backoff with jitter",
     "section": "Why jitter matters", "citations": [2]}
  ],
  "invalid_citations": [],
  "sources": ["... the retrieved chunks with scores and per-retriever ranks ..."]
}
```

`start`/`end` are character offsets into the original document, so a UI can highlight the exact
supporting passage. `ref` is `doc_id#anchor`, where the anchor is the GitHub-style slug of the
innermost Markdown heading above the chunk (repeated headings get `-1`, `-2` suffixes, as GitHub
renders them), so a citation links straight to the section of a rendered Markdown file; `section`
is the heading path below the document title. `cited_sections` groups citation numbers by section:
when the model cites two chunks of one long section, the reader sees one reference. Search hits
carry the same `ref` and `section`, plus `ranks: {"bm25": 3, "dense": 1}`, which shows which
retriever found each hit. `hybrid-rag ask` prints `[1] idempotency-keys#protocol (Idempotency keys > Protocol)`.

## Configuration

Environment variables (or `.env`), all prefixed `RAG_`:

| Variable | Default | Meaning |
|---|---|---|
| `RAG_CHUNKER` | `markdown` | `markdown` (heading-aware), `sentence` or `fixed` |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `160` / `1` | words per chunk; overlap in sentences (words for `fixed`) |
| `RAG_EMBEDDER` | `hashing` | `fastembed` for real embeddings, `hashing` for an offline baseline |
| `RAG_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | any fastembed text model |
| `RAG_VECTOR_STORE` | `memory` | `qdrant` to use `RAG_QDRANT_URL` / `RAG_QDRANT_COLLECTION` |
| `RAG_RERANKER` | `none` | `cross-encoder` with `RAG_RERANKER_MODEL` (`Xenova/ms-marco-MiniLM-L-6-v2`) |
| `RAG_RERANK_TOP_N` | `10` | fused candidates rescored by the cross-encoder (top 10 matched top 30 at 3.5x less latency) |
| `RAG_CANDIDATE_K` / `RAG_RRF_K` | `50` / `60` | first-stage depth per retriever; RRF constant |
| `RAG_CACHE_SIZE` | `256` | LRU entries of search results (per process); `0` disables |
| `RAG_ANTHROPIC_MODEL` | `claude-opus-5-5` | model for answers and the faithfulness judge |
| `RAG_ANSWER_EFFORT` | `medium` | `low` ... `max` |
| `RAG_INDEX_DIR` / `RAG_PERSIST` | `./var/index` / `true` | where chunks (and in-memory vectors) are saved |

## Evaluation

```bash
uv run hybrid-rag eval --dataset data/handbook --chunking               # offline baseline
uv run hybrid-rag eval --dataset data/handbook-chapters --chunking      # long docs, passage-level qrels
uv run hybrid-rag eval --dataset data/handbook-chapters --embedder fastembed \
  --rerank --reranker-model BAAI/bge-reranker-base --rerank-top-n 30 --cache-latency
uv run hybrid-rag eval --dataset data/handbook --embedder fastembed --rerank --chunking
./scripts/fetch_beir.sh scifact && uv run hybrid-rag eval --dataset data/beir/scifact --embedder fastembed --rerank
uv run hybrid-rag eval --dataset data/handbook --embedder fastembed --faithfulness 30   # needs Claude credentials

# Error analysis: which queries does hybrid win or lose against each single retriever?
uv run hybrid-rag eval --dataset data/handbook --compare "Hybrid (RRF)" BM25 Dense --per-query results/pq.jsonl
```

`--compare` adds win/loss counts and the largest per-query swings to the report;
`--per-query` writes every configuration's metrics for every query as JSONL for deeper digging.
CI runs both for the bge-small benchmarks and puts the tables in the job summary.

**Datasets.** Any [BEIR](https://github.com/beir-cellar/beir)-format dataset works.
`data/handbook` is a hand-labeled set bundled with the repo: 35 engineering-handbook documents
(Raft, outbox, idempotency, LSM trees, rate limiting, ...) and 68 queries with graded judgements
(2 = answers the question, 1 = partially relevant). Of the first 60, a third are keyword-style
(`SQLSTATE 40001`, `max.poll.interval.ms`), a third are paraphrases that share few words with
the answer ("two doctors both go off call..."), and a third are mixed. Nine are **multi-passage**
questions whose full answer needs two documents ("B-tree or LSM tree for a write-heavy workload",
"retry with jittered backoff but stop once a circuit breaker opens"). SciFact (BEIR) adds 5,183
scientific abstracts and 300 expert-labeled claims.

`data/handbook-chapters` is the harder split. The same 35 documents are merged into 7 long
chapters of 840 to 1,250 words ("Storage engines" = WAL, B-trees, LSM trees, Bloom filters, MVCC),
each original document becoming a `##` section, and the same 68 queries are judged **per
section** (`storage#b-trees`). Retrieving the right chapter is easy; landing on the right section
of it is not, which is exactly what chunking decides. Both splits are generated by
`scripts/build_handbook_dataset.py`, and CI fails if the committed files drift from it.

**Metrics.** Chunks are collapsed to a ranking of judged units (first occurrence wins) and scored with
recall@k, MRR@10, nDCG@10 (graded gain `2^rel - 1`) and hit@1. **complete@k** is 1 when every
unit with the query's top grade is in the top k: recall gives partial credit for one of two needed
sections, complete@k asks whether the generator would see the whole answer. Reports add a table
restricted to the multi-passage queries (those with two or more top-grade units). Faithfulness is LLM-judged: Claude
splits each answer into atomic claims and checks every claim against the sources the answer was
given; citation precision is the share of cited sources that actually support a claim.

**Passage-level judgements.** A qrels corpus-id of the form `<doc id>#<heading slug>` names a
section. Every Markdown document is then partitioned at headings of the judged level (text before
the first heading is the intro, `<doc id>#`), and each retrieved chunk is credited to the **one**
section it overlaps most. Crediting every section a chunk touches would reward huge chunks for
spanning many sections; crediting one makes a chunk that straddles a boundary pay for it.
`eval --cache-latency` adds a cold (cache miss) versus warm (cache hit) latency table.

### Results: offline baseline (hashing embedder, no model downloads)

The `hashing` embedder is feature hashing over words, bigrams and character trigrams. It is not
semantic, so "Dense" here measures fuzzy lexical overlap. These numbers come from
`uv run hybrid-rag eval --chunking` and are reproducible on any machine:

| Configuration | recall@5 | recall@10 | mrr@10 | ndcg@10 | hit@1 |
|---|---:|---:|---:|---:|---:|
| BM25 | **0.942** | **0.969** | **0.968** | **0.949** | **0.956** |
| Dense (hashing) | 0.863 | 0.951 | 0.887 | 0.879 | 0.838 |
| Hybrid (weighted) | 0.931 | **0.969** | 0.959 | 0.941 | 0.941 |
| Hybrid (RRF) | 0.924 | 0.962 | 0.942 | 0.926 | 0.912 |

With two lexical retrievers, fusion has nothing to add over BM25, which is the expected result and
a useful sanity check on the harness.

On the long-document split the chunker matters (Hybrid RRF, hashing embedder, nDCG@10 per section):

| Chunker | recall@5 | recall@10 | mrr@10 | ndcg@10 | hit@1 |
|---|---:|---:|---:|---:|---:|
| fixed 160w / 32w overlap | 0.890 | **0.967** | 0.890 | 0.890 | 0.838 |
| fixed 320w / 64w overlap | 0.803 | 0.803 | 0.762 | 0.746 | 0.676 |
| sentence 160w | 0.864 | 0.938 | 0.870 | 0.859 | 0.809 |
| markdown 160w | **0.928** | **0.967** | **0.946** | **0.932** | **0.926** |
| markdown 80w | 0.924 | **0.967** | 0.938 | 0.927 | 0.912 |
| markdown 320w | **0.928** | **0.967** | **0.946** | **0.932** | **0.926** |

Heading-aware chunks never cross a section boundary, so they keep their score at 320 words, while
a 320-word fixed window straddles two or three sections and drops to 0.746. Sentence packing ignores
headings and loses the section title as context, which costs it 0.07 nDCG against the markdown
chunker at the same size. A test pins this ordering so a chunker regression fails CI.

The 9 multi-passage queries on the chapters (each needs two sections):

| Configuration | recall@5 | recall@10 | complete@5 | complete@10 |
|---|---:|---:|---:|---:|
| BM25 | **0.926** | 0.963 | **0.889** | 0.889 |
| Dense (hashing) | 0.630 | 0.796 | 0.444 | 0.667 |
| Hybrid (weighted) | 0.759 | **1.000** | 0.667 | **1.000** |
| Hybrid (RRF) | 0.815 | **1.000** | 0.778 | **1.000** |

Even with two lexical retrievers, fusion is the only configuration that gets both halves of every
multi-passage answer into the top 10: each retriever tends to find a different half. The
real-model results below are where fusion and reranking earn their keep.

### Results: bge-small + MiniLM cross-encoder

<!-- real-model-results -->
Embeddings `BAAI/bge-small-en-v1.5` (384-d), reranker `Xenova/ms-marco-MiniLM-L-6-v2` on the top 30
fused candidates, markdown chunker at 160 words. Produced by the `eval` CI job on a 4-vCPU GitHub
runner (CPU only, ONNX runtime); latency is per query and includes query embedding and reranking.

**SciFact** (BEIR; 5,183 abstracts -> 9,373 chunks, 300 queries):

| Configuration | recall@5 | recall@10 | mrr@10 | ndcg@10 | hit@1 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.714 | 0.770 | 0.612 | 0.647 | 0.523 | 1.2 |
| Dense (bge-small) | 0.779 | 0.848 | 0.684 | 0.719 | 0.600 | 29.9 |
| Hybrid (weighted) | **0.783** | **0.856** | **0.695** | **0.729** | **0.607** | 29.9 |
| Hybrid (RRF) | 0.782 | 0.847 | 0.680 | 0.713 | 0.597 | 33.8 |
| Hybrid (RRF) + rerank | 0.775 | 0.849 | 0.678 | 0.714 | 0.590 | 1904.7 |

**Handbook** (35 docs -> 141 chunks, 60 queries):

| Configuration | recall@5 | recall@10 | mrr@10 | ndcg@10 | hit@1 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.935 | 0.965 | **0.972** | 0.951 | **0.967** | 0.1 |
| Dense (bge-small) | 0.915 | 0.953 | 0.898 | 0.881 | 0.850 | 5.4 |
| Hybrid (weighted) | 0.932 | 0.978 | 0.955 | 0.939 | 0.933 | 5.4 |
| Hybrid (RRF) | 0.924 | **0.992** | 0.963 | 0.943 | 0.950 | 5.6 |
| Hybrid (RRF) + rerank | **0.953** | 0.983 | 0.971 | **0.956** | 0.950 | 674.5 |

Chunking strategies on the handbook (Hybrid RRF, bge-small):

| Chunker | recall@5 | recall@10 | mrr@10 | ndcg@10 | hit@1 |
|---|---:|---:|---:|---:|---:|
| fixed 160w / 32w overlap | **0.979** | 0.979 | 0.958 | 0.943 | 0.917 |
| sentence 160w | 0.944 | 0.974 | **0.967** | 0.935 | **0.950** |
| markdown 160w | 0.924 | **0.992** | 0.963 | 0.943 | **0.950** |
| markdown 80w | 0.915 | **0.992** | 0.963 | **0.944** | **0.950** |
| markdown 320w | 0.924 | **0.992** | 0.963 | 0.943 | **0.950** |

**Handbook chapters** (7 long docs -> 148 chunks, 60 queries, judged per section):

| Configuration | recall@5 | recall@10 | mrr@10 | ndcg@10 | hit@1 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.940 | 0.949 | 0.970 | 0.947 | **0.967** | 0.0 |
| Dense (bge-small) | 0.915 | 0.961 | 0.901 | 0.883 | 0.850 | 4.1 |
| Hybrid (weighted) | 0.932 | 0.978 | 0.952 | 0.935 | 0.933 | 4.1 |
| Hybrid (RRF) | 0.915 | **0.992** | 0.955 | 0.936 | 0.933 | 4.2 |
| Hybrid (RRF) + MiniLM rerank, top 30 | 0.953 | 0.983 | 0.971 | 0.956 | 0.950 | 295 |
| Hybrid (RRF) + MiniLM rerank, top 10 | 0.940 | **0.992** | 0.970 | 0.957 | 0.950 | 83 |
| Hybrid (RRF) + bge-reranker-base, top 30 | **0.957** | 0.969 | **0.981** | **0.961** | **0.967** | 2,370 |

Chunking strategies on the chapters (Hybrid RRF, bge-small):

| Chunker | recall@5 | recall@10 | mrr@10 | ndcg@10 | hit@1 |
|---|---:|---:|---:|---:|---:|
| fixed 160w / 32w overlap | **0.936** | 0.988 | 0.899 | 0.904 | 0.833 |
| fixed 320w / 64w overlap | 0.796 | 0.821 | 0.785 | 0.766 | 0.733 |
| sentence 160w | 0.928 | 0.975 | 0.900 | 0.903 | 0.850 |
| markdown 160w | 0.915 | **0.992** | 0.955 | 0.936 | **0.933** |
| markdown 80w | 0.924 | **0.992** | **0.956** | **0.939** | **0.933** |
| markdown 320w | 0.915 | **0.992** | 0.955 | 0.936 | **0.933** |

Search cache on the chapters (bge-small + MiniLM top 30, 60 queries): cold p50 309 ms, p95 353 ms;
warm (cache hit) p50 0.012 ms. A repeated query skips embedding, both retrievers and the
cross-encoder entirely.

What the numbers say:

- **Hybrid beats either retriever alone on SciFact** (nDCG@10 0.729 vs 0.719 dense and 0.647 BM25;
  recall@10 0.856 vs 0.848 and 0.770). The single-retriever baselines line up with published BEIR
  numbers for SciFact (BM25 about 0.665, bge-small about 0.72), which is a check on the harness itself.
- **Weighted fusion edged out RRF on SciFact**, while RRF won recall@10 on the handbook. The gap is
  small either way; RRF stays the default because it needs no per-dataset weight tuning.
- **Reranking is not free and not always a win.** The MS MARCO MiniLM cross-encoder lifts the top of
  the list on the handbook (nDCG@10 0.943 -> 0.956) but slightly hurts on SciFact, whose
  claim-verification queries are out of domain for a web-search reranker. It is off by default
  (`RAG_RERANKER=cross-encoder` to enable).
- **Rerank fewer candidates before reaching for a bigger model.** On the chapters, MiniLM on the top
  10 matches MiniLM on the top 30 (nDCG@10 0.957 vs 0.956, recall@10 0.992 vs 0.983) at 83 ms instead
  of 295 ms per query. `bge-reranker-base` is the most precise (hit@1 0.967, MRR 0.981) but costs
  2.4 s per query on CPU, 8x MiniLM, for +0.005 nDCG@10, and it pushes some relevant sections out of
  the top 10 (recall@10 0.969). Recommended setting: MiniLM with `RAG_RERANK_TOP_N=10`; the larger
  model only behind a GPU.
- **Chunking matters once documents are long.** On the chapters, heading-aware chunks hold nDCG@10
  at 0.936-0.939 for every size because they never cross a section boundary, while a 320-word fixed
  window drops to 0.766 and sentence packing to 0.903. On the short-document handbook the same
  chunkers are within 0.02 of each other, which is why the chapters split exists.
- **BM25 is hard to beat on hand-written handbook queries**: a third of them are exact identifiers.
  Hybrid's gains are on paraphrases (q26 "a node that was cut off ..." goes 0.000 -> 0.333 against
  BM25, q27 "undo the earlier steps ..." 0.356 -> 1.000 against dense); its losses are queries where
  one retriever was already perfect and the other drags a near miss into the top 3.
<!-- /real-model-results -->

## Design decisions

- **RRF as the default fusion.** BM25 scores are unbounded and query dependent; cosine similarities
  sit in a narrow band. Score fusion needs normalisation and per-dataset weights, while RRF uses
  ranks only and has one robust constant (k = 60). Min-max weighted fusion is implemented too so the
  harness can compare them.
- **BM25 written from scratch** with an inverted index, incremental add/remove (documents can be
  re-ingested or deleted), live IDF statistics and deterministic tie-breaking. A property-based test
  checks that incremental indexing equals bulk indexing and that removal fully restores state.
- **The tokenizer keeps identifiers intact** (`max.poll.interval.ms`, `ERR_CONN_RESET`), which is
  exactly where lexical search beats embeddings.
- **Chunks carry exact character offsets and a heading path.** Citations point at the real source
  span, and the heading path ("Raft > Voting rules") is prepended for indexing and for the LLM, so
  short chunks keep their context. Hypothesis tests check that every word of a document lands in
  some chunk and every offset slices back to the chunk text, for all three strategies.
- **Citations point at sections, not just documents.** In a 1,000-word chapter "see storage" is
  useless; `storage#lsm-trees` is a link. The anchor is computed at chunking time from the same
  heading parser the passage-level evaluation uses (`hybrid_rag.markdown`), so what the eval scores
  and what the API cites are the same units. Indexes saved before anchors existed load with empty
  anchors (citations fall back to the document) until re-ingested.
- **Citations are validated, not trusted.** The model cites numbered sources; numbers that do not
  correspond to a provided source are removed from the answer and reported in `invalid_citations`.
  An explicit "not found" sentence marks the answer ungrounded instead of letting the model guess.
- **Retrieve-then-rerank.** The cross-encoder rescores only the top 10 fused candidates (the
  chapters benchmark showed top 10 matching top 30 at a third of the latency); everything
  below keeps its fused order. First-stage recall at depth 50 is the ceiling the reranker works under,
  which is why hybrid retrieval comes first.
- **Exact search in memory, HNSW in Qdrant.** Below roughly a million vectors a numpy matrix product
  is fast and exact, and it needs no service; Qdrant is used when the index must be shared or
  persisted outside the API process. Both implement the same `VectorStore` protocol and run the same
  tests (Qdrant locally in `:memory:` mode, and against a real server in CI).
- **Claude call.** Adaptive thinking with an explicit effort level, structured outputs (JSON schema)
  for the faithfulness judge, and server-side refusal fallbacks enabled; a final refusal surfaces as
  HTTP 422 instead of an empty answer.
- **Filters are pre-filters, with one semantics.** `MetadataFilter` defines matching once in
  Python; the Qdrant store translates it to a native payload filter. A Hypothesis property test
  generates random filters and checks that the in-memory store, Qdrant and the reference predicate
  select exactly the same chunks. Post-filtering the fused top-k would silently return fewer than
  `k` results for selective filters, which a test also pins down.
- **Streaming keeps citation validation.** Deltas are forwarded as they arrive, but citations are
  parsed and validated on the complete text and sent in the final `done` event, so clients get low
  time-to-first-token without trusting unvalidated `[n]` markers. With server-side fallbacks, a
  mid-stream decline keeps the partial text and the fallback model continues on the same stream;
  only a refusal of the whole chain becomes an `error` event.
- **The cache is keyed by index generation.** Every ingest or delete bumps a counter that is part of
  the cache key, so writes never serve stale results and there is no invalidation bookkeeping; old
  entries age out of the LRU. It matters most with reranking, where one query costs a cross-encoder
  pass over 10 candidates.
- **Everything behind protocols** (`Embedder`, `VectorStore`, `Reranker`, `LLM`), so the full test
  suite runs offline in about three seconds with fakes, while CI also exercises the real models.

## Testing

```bash
uv run pytest -q                       # 220 tests, offline (3 more need Qdrant or model downloads)
uv run ruff check src tests scripts && uv run ruff format --check src tests scripts
uv run mypy                            # strict
RAG_TEST_QDRANT_URL=http://localhost:6333 uv run pytest tests/test_vector_stores.py
RAG_TEST_MODELS=1 uv run pytest tests/test_models.py   # downloads bge-small + MiniLM
```

CI runs lint and strict type checking, the test suite against a Qdrant service container, the
real-model tests and benchmarks (handbook and SciFact), and a Docker Compose smoke test that ingests
the handbook through the API, checks the top section (`doc#anchor`) for three queries and a
metadata-filtered search against Qdrant,
deletes a document and verifies the index
survives an API restart.

## Project layout

```
src/hybrid_rag/
  ingest/        chunking.py (fixed / sentence / markdown), loaders.py (+ front matter)
  retrieval/     bm25.py, fusion.py (RRF, weighted), rerank.py, filters.py, hybrid.py (+ search cache)
  store/         memory.py (numpy), qdrant.py
  generation/    llm.py (Claude, streaming), answer.py (prompt, citation parsing, answer events)
  eval/          metrics.py, dataset.py (BEIR), passages.py (section-level qrels),
                 retrieval.py (+ per-query comparison), latency.py (cache), faithfulness.py
  api/           app.py, schemas.py
  markdown.py    heading parser + GitHub-style anchors (chunking and passage eval)
  embeddings.py  index.py  service.py  config.py  cli.py
data/handbook/   labeled evaluation set (docs/, corpus.jsonl, queries.jsonl, qrels/)
data/handbook-chapters/   same docs as 7 long chapters, judged per section
scripts/         build_handbook_dataset.py, fetch_beir.sh, smoke_api.py
```
