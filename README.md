# Hybrid RAG Search

[![CI](https://github.com/mananbatraa/hybrid-rag-search/actions/workflows/ci.yml/badge.svg)](https://github.com/mananbatraa/hybrid-rag-search/actions/workflows/ci.yml)

A retrieval-augmented search service built around **retrieval quality and measurement**:
BM25 and dense embeddings fused with **reciprocal rank fusion**, optional **cross-encoder
reranking**, **Qdrant** as the vector store, a **FastAPI** search API, grounded answers from
**Claude** with **verifiable, span-level citations**, and an **evaluation harness** (recall@k,
MRR, nDCG, LLM-judged faithfulness) that produces the tables below.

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
    Q[Query] --> B2[BM25 top-50]
    Q --> V2[Dense top-50]
    B2 --> F[Reciprocal rank fusion]
    V2 --> F
    F --> R[Cross-encoder rerank<br/>top-30, optional]
    R --> H[Hits with per-retriever ranks]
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

# Cited answers from Claude
ant auth login            # or: export ANTHROPIC_API_KEY=...
uv run hybrid-rag ask "Why do retries need jitter?"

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
| `GET` | `/stats` | Document, chunk, vector and vocabulary counts, active models |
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
    {"number": 1, "doc_id": "idempotency-keys", "start": 263, "end": 755, "snippet": "The client generates a unique key, ..."},
    {"number": 2, "doc_id": "exponential-backoff-jitter", "start": 118, "end": 412, "snippet": "Each retry waits longer than the last: ..."}
  ],
  "invalid_citations": [],
  "sources": ["... the retrieved chunks with scores and per-retriever ranks ..."]
}
```

`start`/`end` are character offsets into the original document, so a UI can highlight the exact
supporting passage. Each search hit also reports `ranks: {"bm25": 3, "dense": 1}`, which makes it
easy to see which retriever found it.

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
| `RAG_RERANK_TOP_N` | `30` | candidates rescored by the cross-encoder |
| `RAG_CANDIDATE_K` / `RAG_RRF_K` | `50` / `60` | first-stage depth per retriever; RRF constant |
| `RAG_ANTHROPIC_MODEL` | `claude-opus-5-5` | model for answers and the faithfulness judge |
| `RAG_ANSWER_EFFORT` | `medium` | `low` ... `max` |
| `RAG_INDEX_DIR` / `RAG_PERSIST` | `./var/index` / `true` | where chunks (and in-memory vectors) are saved |

## Evaluation

```bash
uv run hybrid-rag eval --dataset data/handbook --chunking               # offline baseline
uv run hybrid-rag eval --dataset data/handbook --embedder fastembed --rerank --chunking
./scripts/fetch_beir.sh scifact && uv run hybrid-rag eval --dataset data/beir/scifact --embedder fastembed --rerank
uv run hybrid-rag eval --dataset data/handbook --embedder fastembed --faithfulness 30   # needs Claude credentials
```

**Datasets.** Any [BEIR](https://github.com/beir-cellar/beir)-format dataset works.
`data/handbook` is a hand-labeled set bundled with the repo: 35 engineering-handbook documents
(Raft, outbox, idempotency, LSM trees, rate limiting, ...) and 60 queries with graded judgements
(2 = answers the question, 1 = partially relevant). A third of the queries are keyword-style
(`SQLSTATE 40001`, `max.poll.interval.ms`), a third are paraphrases that share few words with
the answer ("two doctors both go off call..."), and a third are mixed. SciFact (BEIR) adds 5,183
scientific abstracts and 300 expert-labeled claims.

**Metrics.** Chunks are collapsed to a document ranking (first occurrence wins) and scored with
recall@k, MRR@10, nDCG@10 (graded gain `2^rel - 1`) and hit@1. Faithfulness is LLM-judged: Claude
splits each answer into atomic claims and checks every claim against the sources the answer was
given; citation precision is the share of cited sources that actually support a claim.

### Results: offline baseline (hashing embedder, no model downloads)

The `hashing` embedder is feature hashing over words, bigrams and character trigrams. It is not
semantic, so "Dense" here measures fuzzy lexical overlap. These numbers come from
`uv run hybrid-rag eval --chunking` and are reproducible on any machine:

| Configuration | recall@5 | recall@10 | mrr@10 | ndcg@10 | hit@1 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.935 | **0.965** | **0.972** | **0.951** | **0.967** |
| Dense (hashing) | 0.894 | 0.953 | 0.898 | 0.895 | 0.850 |
| Hybrid (weighted) | **0.936** | **0.965** | 0.965 | 0.946 | 0.950 |
| Hybrid (RRF) | 0.928 | 0.957 | 0.947 | 0.929 | 0.917 |

With two lexical retrievers, fusion has nothing to add over BM25, which is the expected result and
a useful sanity check on the harness. The real-model results below are where fusion and
reranking earn their keep.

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

What the numbers say:

- **Hybrid beats either retriever alone on SciFact** (nDCG@10 0.729 vs 0.719 dense and 0.647 BM25;
  recall@10 0.856 vs 0.848 and 0.770). The single-retriever baselines line up with published BEIR
  numbers for SciFact (BM25 about 0.665, bge-small about 0.72), which is a check on the harness itself.
- **Weighted fusion edged out RRF on SciFact**, while RRF won recall@10 on the handbook. The gap is
  small either way; RRF stays the default because it needs no per-dataset weight tuning.
- **Reranking is not free and not always a win.** The MS MARCO MiniLM cross-encoder lifts the top of
  the list on the handbook (nDCG@10 0.943 -> 0.956) but slightly hurts on SciFact, whose
  claim-verification queries are out of domain for a web-search reranker, and it costs about 0.7 s
  (handbook) to 1.9 s (long abstracts) per query on CPU. It is therefore off by default
  (`RAG_RERANKER=cross-encoder` to enable) and worth re-testing with a stronger model such as
  `BAAI/bge-reranker-base`.
- **The handbook is near its ceiling for BM25**: its keyword queries favour lexical search and most
  documents fit in one or two chunks, so chunk size barely matters there. SciFact is the more
  informative benchmark; a harder, longer-document handbook split is on the roadmap.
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
- **Citations are validated, not trusted.** The model cites numbered sources; numbers that do not
  correspond to a provided source are removed from the answer and reported in `invalid_citations`.
  An explicit "not found" sentence marks the answer ungrounded instead of letting the model guess.
- **Retrieve-then-rerank.** The cross-encoder rescores only the top 30 fused candidates; everything
  below keeps its fused order. First-stage recall at depth 50 is the ceiling the reranker works under,
  which is why hybrid retrieval comes first.
- **Exact search in memory, HNSW in Qdrant.** Below roughly a million vectors a numpy matrix product
  is fast and exact, and it needs no service; Qdrant is used when the index must be shared or
  persisted outside the API process. Both implement the same `VectorStore` protocol and run the same
  tests (Qdrant locally in `:memory:` mode, and against a real server in CI).
- **Claude call.** Adaptive thinking with an explicit effort level, structured outputs (JSON schema)
  for the faithfulness judge, and server-side refusal fallbacks enabled; a final refusal surfaces as
  HTTP 422 instead of an empty answer.
- **Everything behind protocols** (`Embedder`, `VectorStore`, `Reranker`, `LLM`), so the full test
  suite runs offline in about three seconds with fakes, while CI also exercises the real models.

## Testing

```bash
uv run pytest -q                       # 116 tests, offline
uv run ruff check src tests scripts && uv run ruff format --check src tests scripts
uv run mypy                            # strict
RAG_TEST_QDRANT_URL=http://localhost:6333 uv run pytest tests/test_vector_stores.py
RAG_TEST_MODELS=1 uv run pytest tests/test_models.py   # downloads bge-small + MiniLM
```

CI runs lint and strict type checking, the test suite against a Qdrant service container, the
real-model tests and benchmarks (handbook and SciFact), and a Docker Compose smoke test that ingests
the handbook through the API, checks search results, deletes a document and verifies the index
survives an API restart.

## Project layout

```
src/hybrid_rag/
  ingest/        chunking.py (fixed / sentence / markdown), loaders.py
  retrieval/     bm25.py, fusion.py (RRF, weighted), rerank.py, hybrid.py
  store/         memory.py (numpy), qdrant.py
  generation/    llm.py (Claude), answer.py (prompt, citation parsing)
  eval/          metrics.py, dataset.py (BEIR), retrieval.py, faithfulness.py
  api/           app.py, schemas.py
  embeddings.py  index.py  service.py  config.py  cli.py
data/handbook/   labeled evaluation set (docs/, corpus.jsonl, queries.jsonl, qrels/)
scripts/         build_handbook_dataset.py, fetch_beir.sh, smoke_api.py
```
