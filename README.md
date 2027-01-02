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
repeated searches hit an index-versioned **LRU cache**. BM25 top-k uses exact **MaxScore dynamic
pruning** (10-14x faster on a 100k-document corpus, results bit-identical to exhaustive scoring), and
**query-adaptive fusion** can tilt each query toward BM25 or dense from its surface form.
Ingest is **incremental**: unchanged documents are skipped by content hash and an edited document
re-embeds only the chunks whose text changed (the rest reuse their stored vectors). Index saves are
**crash-safe**, and vectors that do not match their text are detected on load and repaired.
**API keys** can be limited to a set of documents, enforced before ranking, so a caller's searches and
answers never draw on documents the key may not see. A dependency-free **browser demo** at `/`
shows each hit's BM25 and dense ranks, and streams cited answers with clickable `[n]` markers.

The BM25 index, chunkers, fusion, metrics and citation handling are implemented from scratch;
models (fastembed ONNX embeddings and cross-encoders), the vector database and the LLM sit behind
small protocols so every stage can be swapped and unit-tested without network access.

## Contents

- [Architecture](#architecture)
- [Quick start](#quick-start)
- [Demo page](#demo-page)
- [HTTP API](#http-api)
- [Access control](#access-control)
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
    F --> R[Cross-encoder rerank<br/>top-10, optional]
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

# Re-running ingest is incremental: unchanged files are skipped, edited ones re-embed only
# changed chunks. --prune also deletes indexed documents whose files are gone; --force re-embeds all.
uv run hybrid-rag ingest data/handbook/docs --prune

# Check every vector against its chunk's text, and rebuild bad ones from the stored chunks
uv run hybrid-rag repair --check      # exit code 1 if any document is damaged
uv run hybrid-rag repair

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

## Demo page

`hybrid-rag serve` (or `docker compose up`) serves a single-file search page at
[`http://localhost:8000/`](http://localhost:8000/): plain HTML, CSS and JavaScript shipped inside the
package, no build step and no third-party scripts. It calls the same API as any other client:

- **Search** shows the ranked chunks with their section (`doc#anchor`), the fused score, and where
  each retriever ranked the chunk (`BM25 #4 · dense #10`), which makes it easy to see what fusion
  rescued. Mode, fusion, `k`, reranking and a metadata filter (`team=platform year>=2024
  doc_id=raft`) map onto the request body.
- **Ask** streams `/answer/stream` over `fetch` (an `EventSource` cannot POST). Sources appear as
  numbered cards first, then the answer text fills in; each `[n]` links to its card, a marker
  pointing past the sources is flagged while streaming, and the final `done` event lists the cited
  sections and any citations the server dropped. Without `ANTHROPIC_API_KEY` the button is disabled.
- When the server requires an API key, the page asks for one and keeps it for the life of the tab.
- `/?q=...` runs a search on load, so a result can be shared as a link.

![Demo page: hybrid search over the handbook, showing per-retriever ranks and section refs](docs/demo-search.png)

The page is covered by Playwright tests in a real Chromium against a live uvicorn server with a fake
streaming LLM (`tests/test_demo_e2e.py`): ranks and section refs, filters, reranking, streamed
answers with citation links, partial-answer citation flags, and stream errors.

## HTTP API

Interactive docs at `/docs`. Every response carries a `Server-Timing` header.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/documents` | Ingest up to 1000 documents; re-ingesting an id replaces it, incrementally (see [Incremental ingest](#incremental-ingest); `force: true` re-embeds) |
| `GET` | `/documents` | Indexed documents (`limit`/`offset`): title, chunk count, section refs, metadata |
| `DELETE` | `/documents/{id}` | Remove a document from every index |
| `POST` | `/search` | Ranked chunks; `mode` = `hybrid` / `bm25` / `dense`, `fusion` = `rrf` / `weighted`, `rerank`, `adaptive` (response then carries the query's `route` and weights) |
| `POST` | `/answer` | Claude answer with citations (503 without credentials, 422 on refusal) |
| `POST` | `/answer/stream` | The same answer as Server-Sent Events: `sources`, `delta`..., then `done` or `error` |
| `GET` | `/stats` | Document, chunk, vector and vocabulary counts, documents with damaged vectors, active models, cache hit/miss counts, retrieval defaults (fusion, weights, depths) |
| `GET` | `/healthz` | Liveness |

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

## Access control

By default the API is open, which suits a laptop but not a shared server (the server logs a warning).
Set `RAG_API_KEYS_FILE` and every route except `/healthz`, the static demo page and the API docs needs
`Authorization: Bearer <key>`:

```bash
export RAG_API_KEYS_FILE=var/keys.json
uv run hybrid-rag create-key ingest-job --role writer
uv run hybrid-rag create-key support-bot --filter audience=public --filter audience=support
uv run hybrid-rag serve        # keys are read at startup; restart after adding or removing one
```

`create-key` prints the key once; the file holds only its SHA-256.

| Role | May |
|---|---|
| `writer` | do everything, including `POST /documents` and `DELETE /documents/{id}` |
| `reader` | search, ask, list documents and read stats |

A reader key can carry a **document filter** (the same syntax as request filters). It is AND-ed into
every query inside each retriever, so for `support-bot` above:

- documents outside the filter are never candidates, never reach the reranker or Claude, and do not
  appear in `GET /documents`; `/stats` counts only visible documents and hides whole-index numbers;
- a request `filter` can narrow the scope but not widen it;
- a document with no `audience` metadata is hidden, so forgetting a label hides a document from the key
  instead of exposing it.

The key file is checked strictly at startup: an unknown field, an empty filter, a duplicate or a missing
file stops the server. What keys do not cover: BM25 term statistics come from the whole index, so
scores (not text) can hint at how common a word is in hidden documents; there is no rate limiting or
TLS here (put a proxy in front); and the CLI reads the index directly, so it relies on file permissions.

With Docker, create keys inside the container and restart with the setting:

```bash
docker compose exec -T api hybrid-rag create-key ingest-job --role writer --file /data/keys.json
RAG_API_KEYS_FILE=/data/keys.json docker compose up -d --wait
```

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
| `RAG_RERANK_TOP_N` | `10` | fused candidates rescored by the cross-encoder (top 10 matched top 30 quality at about a third of the latency) |
| `RAG_FUSION` | `rrf` | default fusion when a request does not set `fusion`: `rrf` or `weighted` |
| `RAG_BM25_WEIGHT` / `RAG_DENSE_WEIGHT` | `1.0` / `1.0` | per-retriever fusion weights (both fusions); `0` turns a retriever off in the fused list |
| `RAG_ADAPTIVE_FUSION` / `RAG_ADAPTIVE_BOOST` | `false` / `2.0` | [query-adaptive fusion](#query-adaptive-fusion): multiply the BM25 weight for identifier-heavy queries, the dense weight for natural-language ones; requests can set `adaptive` |
| `RAG_CANDIDATE_K` / `RAG_RRF_K` | `50` / `60` | first-stage depth per retriever; RRF constant |
| `RAG_CACHE_SIZE` | `256` | LRU entries of search results (per process); `0` disables |
| `RAG_ANTHROPIC_MODEL` | `claude-opus-5-5` | model for answers and the faithfulness judge |
| `RAG_ANSWER_EFFORT` | `medium` | `low` ... `max` |
| `RAG_API_KEYS_FILE` | unset | JSON file of API keys (see [Access control](#access-control)); unset leaves the API open |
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
Embeddings `BAAI/bge-small-en-v1.5` (384-d), reranker `Xenova/ms-marco-MiniLM-L-6-v2` on the top 10
fused candidates (the default), markdown chunker at 160 words. Produced by the `eval` CI job (run
47681279140) on a 4-vCPU GitHub runner (CPU only, ONNX runtime); latency is per query and includes
query embedding and reranking. Runner speed varies between runs by up to 3x, so compare latencies
within a table, not across READMEs.

**SciFact** (BEIR; 5,183 abstracts -> 9,373 chunks, 300 queries):

| Configuration | recall@5 | recall@10 | mrr@10 | ndcg@10 | hit@1 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.714 | 0.770 | 0.612 | 0.647 | 0.523 | 1.6 |
| Dense (bge-small) | 0.779 | 0.848 | 0.684 | 0.719 | 0.600 | 29.9 |
| Hybrid (weighted) | **0.783** | **0.856** | **0.695** | **0.729** | **0.607** | 35.9 |
| Hybrid (RRF) | 0.782 | 0.847 | 0.680 | 0.713 | 0.597 | 41.7 |
| Hybrid (RRF) + rerank (top 10) | 0.780 | 0.847 | 0.685 | 0.718 | 0.600 | 728 |

SciFact's 23 claims with two or more relevant abstracts:

| Configuration | recall@5 | recall@10 | complete@5 | complete@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.442 | 0.646 | 0.217 | 0.435 |
| Dense (bge-small) | **0.645** | **0.799** | **0.435** | **0.609** |
| Hybrid (weighted) | 0.607 | 0.777 | 0.348 | 0.565 |
| Hybrid (RRF) | 0.594 | 0.738 | 0.348 | 0.522 |
| Hybrid (RRF) + rerank (top 10) | 0.559 | 0.738 | 0.261 | 0.522 |

**Handbook** (35 docs -> 141 chunks, 68 queries):

| Configuration | recall@5 | recall@10 | mrr@10 | ndcg@10 | hit@1 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | **0.942** | 0.969 | 0.968 | 0.949 | **0.956** | 0.1 |
| Dense (bge-small) | 0.913 | 0.951 | 0.902 | 0.882 | 0.853 | 6.3 |
| Hybrid (weighted) | 0.928 | 0.980 | 0.960 | 0.942 | 0.941 | 6.4 |
| Hybrid (RRF) | 0.920 | **0.993** | 0.968 | 0.947 | **0.956** | 6.4 |
| Hybrid (RRF) + rerank (top 10) | 0.935 | **0.993** | **0.974** | **0.959** | **0.956** | 269 |

Chunking strategies on the handbook (Hybrid RRF, bge-small):

| Chunker | recall@5 | recall@10 | mrr@10 | ndcg@10 | hit@1 |
|---|---:|---:|---:|---:|---:|
| fixed 160w / 32w overlap | **0.974** | 0.982 | 0.963 | 0.946 | 0.926 |
| fixed 320w / 64w overlap | 0.958 | 0.989 | **0.978** | **0.958** | **0.956** |
| sentence 160w | 0.944 | 0.977 | 0.971 | 0.940 | **0.956** |
| markdown 160w | 0.920 | **0.993** | 0.968 | 0.947 | **0.956** |
| markdown 80w | 0.918 | **0.993** | 0.968 | 0.947 | **0.956** |
| markdown 320w | 0.920 | **0.993** | 0.968 | 0.947 | **0.956** |

**Handbook chapters** (7 long docs -> 148 chunks, 68 queries, judged per section):

| Configuration | recall@5 | recall@10 | mrr@10 | ndcg@10 | hit@1 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.942 | 0.955 | 0.964 | 0.942 | **0.956** | 0.1 |
| Dense (bge-small) | 0.908 | 0.958 | 0.905 | 0.885 | 0.853 | 6.1 |
| Hybrid (weighted) | 0.928 | 0.980 | 0.950 | 0.931 | 0.926 | 6.3 |
| Hybrid (RRF) | 0.913 | **0.993** | 0.945 | 0.929 | 0.912 | 6.3 |
| Hybrid (RRF) + MiniLM rerank, top 10 (default) | 0.940 | **0.993** | **0.974** | **0.957** | **0.956** | 269 |
| Hybrid (RRF) + MiniLM rerank, top 30 | 0.946 | 0.985 | **0.974** | **0.957** | **0.956** | 738 |
| Hybrid (RRF) + bge-reranker-base, top 30 | **0.950** | 0.973 | 0.973 | 0.954 | **0.956** | 5,933 |

The 9 multi-passage queries on the chapters (each needs two sections):

| Configuration | recall@5 | recall@10 | complete@5 | complete@10 |
|---|---:|---:|---:|---:|
| BM25 | **0.926** | 0.963 | **0.889** | 0.889 |
| Dense (bge-small) | 0.833 | 0.907 | 0.778 | 0.778 |
| Hybrid (weighted) | 0.870 | 0.963 | 0.778 | 0.889 |
| Hybrid (RRF) | 0.870 | **1.000** | 0.778 | **1.000** |
| Hybrid (RRF) + MiniLM rerank, top 10 | 0.907 | **1.000** | 0.778 | **1.000** |
| Hybrid (RRF) + MiniLM rerank, top 30 | 0.870 | **1.000** | 0.778 | **1.000** |
| Hybrid (RRF) + bge-reranker-base, top 30 | 0.870 | 0.963 | 0.778 | 0.889 |

Chunking strategies on the chapters (Hybrid RRF, bge-small):

| Chunker | recall@5 | recall@10 | mrr@10 | ndcg@10 | hit@1 |
|---|---:|---:|---:|---:|---:|
| fixed 160w / 32w overlap | **0.944** | 0.989 | 0.911 | 0.911 | 0.853 |
| fixed 320w / 64w overlap | 0.795 | 0.817 | 0.810 | 0.772 | 0.765 |
| sentence 160w | 0.929 | 0.978 | 0.912 | 0.909 | 0.868 |
| markdown 160w | 0.913 | **0.993** | 0.945 | 0.929 | **0.912** |
| markdown 80w | 0.920 | **0.993** | **0.946** | **0.931** | **0.912** |
| markdown 320w | 0.913 | **0.993** | 0.945 | 0.929 | **0.912** |

Search cache on the chapters (bge-small + MiniLM top 10, 68 queries): cold p50 271 ms, p95 315 ms;
warm (cache hit) p50 0.020 ms. A repeated query skips embedding, both retrievers and the
cross-encoder entirely.

What the numbers say:

- **Hybrid beats either retriever alone on SciFact** (nDCG@10 0.729 vs 0.719 dense and 0.647 BM25;
  recall@10 0.856 vs 0.848 and 0.770). The single-retriever baselines line up with published BEIR
  numbers for SciFact (BM25 about 0.665, bge-small about 0.72), which is a check on the harness itself.
- **Weighted fusion edged out RRF on SciFact**, while RRF won recall@10 on both handbook splits. The
  gap is small either way; RRF stays the default because it needs no per-dataset weight tuning.
- **Fusion is what gets multi-passage answers complete on the handbook.** On the chapters, Hybrid RRF
  puts both needed sections in the top 10 for all 9 two-part questions (complete@10 1.000) against
  0.889 for BM25 and 0.778 for dense: each retriever tends to find a different half. SciFact is the
  counterexample: on its 23 multi-abstract claims dense alone is best (complete@10 0.609 vs 0.522
  for RRF), because BM25 contributes mostly noise there and RRF gives that noise equal weight. Weighted fusion
  already closes part of that gap (0.565). For a corpus like that, `RAG_FUSION=weighted` or a tilt such
  as `RAG_DENSE_WEIGHT=2` (not benchmarked here) changes the server default without touching clients.
- **Rerank fewer candidates before reaching for a bigger model.** On the chapters, MiniLM on the top
  10 matches MiniLM on the top 30 (nDCG@10 0.957 for both) at 269 ms instead of 738 ms, and keeps
  recall@10 at 0.993 instead of 0.985. On SciFact, top 10 is also slightly better than the top 30 of
  the previous run (nDCG@10 0.718 vs 0.714) at 728 ms instead of 1.9 s. `bge-reranker-base` on the
  top 30 costs 5.9 s per query on CPU, 22x MiniLM top 10, scores lower (0.954), and pushes needed
  sections out of the top 10 (complete@10 0.889). Hence the default `RAG_RERANK_TOP_N=10`.
- **Reranking is not always a win.** The MS MARCO MiniLM cross-encoder lifts the top of the list on
  the handbook (nDCG@10 0.947 -> 0.959) but is flat on SciFact, whose claim-verification queries are
  out of domain for a web-search reranker. It is off by default (`RAG_RERANKER=cross-encoder`).
- **Chunking matters once documents are long.** On the chapters, heading-aware chunks hold nDCG@10
  at 0.929-0.931 for every size because they never cross a section boundary, while a 320-word fixed
  window drops to 0.772. On the short-document handbook the same 320-word window is actually the best
  row (0.958): most documents then fit in one chunk, so it never straddles anything. That contrast is
  why the chapters split exists.
- **BM25 is hard to beat on hand-written handbook queries**: a third of them are exact identifiers.
  Against BM25, hybrid's largest gains are a multi-passage query (q68 "invalidating a hot cache key
  without a thundering herd", nDCG@10 0.693 -> 1.000) and a mixed one (q43 "exact error codes and
  also synonyms", 0.615 -> 0.825); against dense, paraphrases with a rare keyword (q27 "undo the
  earlier steps ...", 0.387 -> 1.000). Its losses are queries where one retriever was already perfect
  and the other drags a near miss into the top 3 (q33 "add or remove a cache server ...", 1.000 -> 0.631).
<!-- /real-model-results -->

### Query-adaptive fusion

Fixed fusion weights are one compromise for two kinds of query. BM25 is near perfect on exact
identifiers (`SQLSTATE 40001`, `max.poll.interval.ms`, `prevLogIndex`) that an embedding model blurs
into their neighbourhood; dense retrieval wins on paraphrases that share few words with the answer.
`retrieval/routing.py` classifies each hybrid query from its text alone (microseconds, no model, no
training data) and multiplies one retriever's fusion weight by `RAG_ADAPTIVE_BOOST` (default 2):

| Route | When | Weights |
|---|---|---|
| `lexical` | at least a third of the content words look like identifiers: letters + digits (`BM25`, `X25519`), codes of 3+ digits (`429`), `snake_case`, `dotted.names`, `camelCase` / `PascalCase`, `ALLCAPS`, `Header-Names` | BM25 x boost |
| `semantic` | no identifiers and at least 4 content words (a question or a claim) | dense x boost |
| `balanced` | anything else (short keyword queries, one identifier inside a sentence) | unchanged |

Weights are multiplied, not replaced, so it composes with `RAG_BM25_WEIGHT` / `RAG_DENSE_WEIGHT`
and a retriever switched off with weight 0 stays off. Turn it on per server
(`RAG_ADAPTIVE_FUSION=true`) or per request (`"adaptive": true`); `/search` then returns the route,
the identifiers it found and the weights used, and `hybrid-rag search --adaptive` prints them.
Every eval report now has an nDCG@10 table per route, so the effect is visible where it happens
(CI run 49264912820, bge-small, same setup as the tables above):

| nDCG@10 | handbook lexical (13) | handbook semantic (44) | chapters lexical (13) | SciFact semantic (140) | SciFact all (300) |
|---|---:|---:|---:|---:|---:|
| Hybrid (weighted) | 0.984 | 0.919 | 0.982 | 0.745 | 0.729 |
| Hybrid (weighted, adaptive) | **0.997** | 0.913 | **0.994** | **0.752** | **0.733** |
| Hybrid (RRF) | 0.974 | **0.929** | 0.971 | 0.718 | 0.713 |
| Hybrid (RRF, adaptive) | 0.984 | 0.897 | 0.981 | 0.710 | 0.710 |

- **Weighted fusion + routing is the best configuration without a reranker on SciFact** (nDCG@10
  0.733, recall@10 0.858, hit@1 0.617; dense alone 0.719, RRF 0.713, RRF + MiniLM rerank 0.718 at
  20x the latency). On SciFact's 23 multi-abstract claims it also lifts recall@10 from 0.777 to 0.799
  and complete@10 from 0.565 to 0.609, matching dense alone, which was the gap the fixed weights
  left open.
- **The lexical route helps with both fusions**: identifier queries gain 0.010-0.013 nDCG@10 on
  both handbook splits, and with weighted fusion they reach 0.997 / 0.994.
- **The semantic route hurts RRF on the handbook** (0.929 -> 0.897): BM25 is the stronger retriever
  even on handbook paraphrases (0.931 vs 0.849 for dense), since most still carry a rare keyword, and
  in RRF a 2x weight lets dense's ranking outvote BM25's first place. Min-max weighted fusion
  keeps BM25's large score margin, so it loses only 0.006 there while gaining on SciFact.
- Overall nDCG@10 on the handbook splits is flat for weighted fusion (0.942 -> 0.940,
  0.931 -> 0.932) and down for RRF (0.947 -> 0.928). Routing therefore stays **off by default**;
  `RAG_FUSION=weighted RAG_ADAPTIVE_FUSION=true` is the setting to use on corpora where dense is the
  stronger retriever (SciFact-like prose), and the per-route table tells you which case you are in.

### BM25 top-k pruning (MaxScore)

`scripts/bench_bm25.py` runs every query through exhaustive scoring and through the pruned path,
asserts identical results (ids, order and scores) and reports latency. Synthetic corpus: 100,000
documents drawn from a Zipf word distribution (about 60 words each, 30k-term vocabulary), 300
queries of 2-6 words sampled from random documents; single CPU core, warm term bounds:

| k | exhaustive p50 / p95 (ms) | pruned p50 / p95 (ms) | mean speedup | identical |
|---|---|---|---|---|
| 10 | 60.53 / 133.51 | 1.31 / 20.45 | 13.9x | 300/300 |
| 50 (hybrid candidate depth) | 64.52 / 141.94 | 2.20 / 32.14 | 10.1x | 300/300 |

On real text the gain grows with corpus size. SciFact (5,183 abstracts, its 300 test claims as
queries, CI runner): k=10 p50 0.74 -> 0.30 ms (2.2x mean), k=50 0.79 -> 0.54 ms (1.3x), 300/300
identical; the claims are long and full of mid-frequency terms, and 5k documents leave little to
skip. The first query after a write pays for computing its terms' bounds (6.2 ms/query on average
over the first synthetic pass, still 10x under exhaustive). On the 7-document handbook chapters
there is nothing to prune and both paths take about 0.02 ms. CI reruns the benchmark on every push
to main, on the synthetic corpus and on SciFact, and fails if any result differs.

### Incremental ingest

Embedding is the expensive part of indexing, so re-ingesting a corpus only pays for what changed.
`scripts/bench_ingest.py` builds an index, re-ingests the corpus after each change below and
checks the result against a from-scratch build of the same corpus (same chunks, same vectors;
the script exits 1 otherwise). Handbook chapters (7 long Markdown documents, 148 chunks),
bge-small on a CI runner:

| Scenario | time (s) | docs skipped | chunks written | embedded | vectors reused | matches rebuild |
|---|---|---|---|---|---|---|
| Cold build | 4.12 | 0/7 | 148 | 148 | 0 | yes |
| Re-ingest, nothing changed | 0.00 | 7/7 | 0 | 0 | 0 | yes |
| 10% of documents edited (one sentence appended) | 0.02 | 6/7 | 17 | 1 | 16 | yes |
| Metadata changed on every document | 0.01 | 0/7 | 148 | 0 | 148 | yes |
| Forced full re-ingest (`--force`) | 4.16 | 0/7 | 148 | 148 | 0 | yes |

Editing one chapter costs one embedding instead of the whole re-ingest (0.02 s vs 4.1 s, about
200x), and a metadata-only change (a new owner tag, say) embeds nothing: vectors are reused and
only the payloads that filters read are rewritten. On the 35-document handbook, editing 4 documents
takes 0.07 s (4 of 141 chunks embedded) against 4.2 s for a full rebuild. CI reruns the benchmark
with bge-small on every push and puts the tables in the job summary. The benchmark also renames
every document (new ids, same text), which reuses all 148 vectors and embeds nothing.

## Design decisions

- **RRF as the default fusion.** BM25 scores are unbounded and query dependent; cosine similarities
  sit in a narrow band. Score fusion needs normalisation and per-dataset weights, while RRF uses
  ranks only and has one robust constant (k = 60). Min-max weighted fusion is implemented too so the
  harness can compare them.
- **BM25 written from scratch** with an inverted index, incremental add/remove (documents can be
  re-ingested or deleted), live IDF statistics and deterministic tie-breaking. A property-based test
  checks that incremental indexing equals bulk indexing and that removal fully restores state.
- **Exact top-k pruning for BM25 (MaxScore, term-at-a-time).** Each query term's contribution is
  bounded by its IDF times the largest tf-saturation value in its posting list (cached per term,
  dropped on every write because the average length changes). Terms run rarest first; once the
  k-th best partial score exceeds what the remaining terms could add, unseen documents cannot
  enter the top k, so the long posting lists of common words only top up the candidates already
  found, and candidates that cannot catch up are dropped. Both paths add each document's term
  contributions in the same order, so pruned scores equal exhaustive ones bit for bit. Hypothesis
  tests compare the two on random corpora, filters and k, and across interleaved adds and removes;
  two targeted tests fail if either kind of write stops invalidating the cached bounds.
- **Incremental ingest keyed on content, not timestamps.** A document's fingerprint is a SHA-256
  of its text, title, metadata and the chunker's settings (`markdown(size=160,overlap_sentences=1)`),
  stored per document in the index manifest. A matching fingerprint skips the document without a
  write, so the index generation does not move and search caches stay warm. A changed document is
  re-chunked, and each new chunk whose indexed text (heading path + span) already has a vector
  reuses it. Inserting a section near the top, which shifts every later chunk id, still re-embeds
  only the new section, and a renamed file embeds nothing. Changing the embedder already refuses to load the old index; changing chunk size
  changes every fingerprint. A Hypothesis test checks that any edit sequence leaves the index equal
  to a fresh build and never re-embeds text it already had. Indexes saved before fingerprints
  existed load fine: their first re-ingest re-chunks every document.
- **Vectors are looked up by what they embed, never by chunk id.** Each vector is stored with a hash
  of the embedding model and the exact text (`text_hash`: a Qdrant payload field with a keyword
  index, or an array next to the numpy matrix), and `VectorStore.find_vectors` finds it by that
  hash. A chunk id is only a position (`guide#2`), so another writer, or a crash after Qdrant was
  written but before the index was saved, can leave a different text's vector under it. Looking up
  by id would then attach that wrong vector to the new chunk and nothing would ever notice; a hash
  hit is always the right vector. Vectors stored before hashes existed are kept, but not reused.
- **One commit point per save, checked on load.** A save writes its data files under new names,
  fsyncs them, then atomically replaces `manifest.json`, which names them. Tests kill the save at
  every fsync before that point and the previous snapshot always loads intact. Qdrant is written
  separately, so on load every chunk's stored hash is compared with its text (ids and hashes only,
  no vectors). Damaged documents are logged, counted in `/stats` and never skipped as unchanged on
  re-ingest; `hybrid-rag repair` rewrites them from the stored chunks, embedding only text that
  no stored vector covers. Vectors of documents the index does not know are reported, not deleted,
  since a collection may be shared.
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
- **Permissions are a pre-filter too.** A key's document filter joins the request filter before
  retrieval. Checking permissions on the fused results would return too few hits and, for `/answer`,
  risk hidden text reaching the model. Conditions on the same key stay separate instead of being merged
  (a property test checks that the result is exactly the intersection), and the combined filter is part
  of the cache key, so keys never share cached results they should not. Each hit is checked once more
  against the chunk being returned, because Qdrant may briefly hold a document's old metadata. Only
  readers can be limited: a limited writer could still probe or overwrite hidden ids.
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
  suite runs offline in under ten seconds with fakes, while CI also exercises the real models.

## Testing

```bash
uv run pytest -q                       # 383 tests, offline (3 more need Qdrant or model downloads)
uv run playwright install chromium     # once, for the demo page's browser tests (part of the 383)
uv run ruff check src tests scripts && uv run ruff format --check src tests scripts
uv run mypy                            # strict
RAG_TEST_QDRANT_URL=http://localhost:6333 uv run pytest tests/test_vector_stores.py
RAG_TEST_MODELS=1 uv run pytest tests/test_models.py   # downloads bge-small + MiniLM
```

CI runs lint and strict type checking, the test suite against a Qdrant service container, the
real-model tests and benchmarks (handbook and SciFact), and a Docker Compose smoke test that ingests
the handbook through the API, checks the top section (`doc#anchor`) for three queries and a
metadata-filtered search against Qdrant, the demo page and `GET /documents`,
deletes a document and verifies the index
survives an API restart, then turns API keys on and checks that a scoped key stays in its scope.

## Project layout

```
src/hybrid_rag/
  ingest/        chunking.py (fixed / sentence / markdown), loaders.py (+ front matter)
  retrieval/     bm25.py (+ MaxScore top-k), fusion.py (RRF, weighted), routing.py (adaptive weights), rerank.py, filters.py, hybrid.py (+ search cache)
  store/         memory.py (numpy), qdrant.py, files.py (durable writes)
  generation/    llm.py (Claude, streaming), answer.py (prompt, citation parsing, answer events)
  eval/          metrics.py, dataset.py (BEIR), passages.py (section-level qrels),
                 retrieval.py (+ per-query comparison), latency.py (cache), faithfulness.py
  api/           app.py, auth.py (API keys and their document scope), schemas.py, static/index.html (demo page)
  markdown.py    heading parser + GitHub-style anchors (chunking and passage eval)
  embeddings.py  index.py  service.py  config.py  cli.py
data/handbook/   labeled evaluation set (docs/, corpus.jsonl, queries.jsonl, qrels/)
data/handbook-chapters/   same docs as 7 long chapters, judged per section
scripts/         build_handbook_dataset.py, fetch_beir.sh, smoke_api.py, bench_bm25.py, bench_ingest.py
docs/            screenshots
```
