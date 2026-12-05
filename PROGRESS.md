# Progress

Handoff notes between build runs (slot Dec 5-6 2026).

## Run 1 - Dec 5, 10:40 AM (Phoenix)

Done:
- Python 3.12 / uv package `hybrid_rag` with a clean layered structure (ingest, retrieval, store,
  generation, eval, api) and protocols for every model-backed component.
- Chunking: fixed window, sentence packing, Markdown heading-aware (heading path as context);
  exact character offsets on every chunk.
- From-scratch BM25 (incremental add/remove), hashing embedder (offline) + fastembed embedder,
  in-memory exact vector store + Qdrant store, RRF and weighted fusion, cross-encoder reranker
  (fastembed), `HybridRetriever` reporting per-retriever ranks.
- Claude answer generation (claude-opus-5-5, adaptive thinking, effort, server-side refusal
  fallbacks) with numbered citations validated and mapped to document spans.
- FastAPI: `/documents` (ingest/replace/delete), `/search`, `/answer`, `/stats`, `/healthz`;
  index persists to `RAG_INDEX_DIR` and reloads on start.
- Evaluation harness: recall@k, MRR, nDCG (graded), hit@1, latency; chunking comparison;
  LLM-judged faithfulness + citation precision (structured outputs); BEIR loader.
- Hand-labeled `data/handbook` dataset (35 docs, 60 queries, 83 graded judgements), rebuilt by
  `scripts/build_handbook_dataset.py` (CI checks it is in sync).
- CLI `hybrid-rag {ingest,search,ask,eval,serve}`, Dockerfile, docker-compose (API + Qdrant 1.20.3),
  `scripts/smoke_api.py`, `scripts/fetch_beir.sh`.
- CI: lint (ruff + mypy strict), test (with Qdrant service), eval (real models, handbook + SciFact,
  artifact + job summary, faithfulness when an ANTHROPIC_API_KEY secret exists), docker smoke.

Test status: 116 passed, 3 skipped locally (Qdrant server test and 2 real-model tests; both run
in CI). Verified locally against a real Qdrant 1.20.3 container: server test passes, API smoke
test passes, index survives an API restart. ruff and mypy --strict clean.

CI (run 47550940172): all 4 jobs green (lint, test incl. Qdrant server, eval incl. real-model tests,
docker compose smoke). Real-model benchmark tables copied into the README from the eval job log
(artifact downloads are blocked by the sandbox proxy; `gh api .../jobs/<id>/logs` works).
SciFact: hybrid weighted nDCG@10 0.729 > dense 0.719 > BM25 0.647; MiniLM reranking does not help
on SciFact and costs ~1.9 s/query on CPU. The SciFact step takes ~30 min (embedding on CPU).

Sandbox notes: Hugging Face and the BEIR download host are blocked here, so real-model tests and
benchmarks only run in CI. The Dockerfile cannot be built in the sandbox (package downloads), CI
builds it.

Next steps (superseded by run 2 below):
- Try `BAAI/bge-reranker-base` and a smaller rerank_top_n; report rerank latency vs gain.
- Harder handbook queries / longer multi-section docs so chunking choices matter more
  (currently most docs fit in one or two chunks and BM25 is near ceiling).
- Query-time metadata filters, streaming `/answer` (SSE), and a retrieval cache.
- Per-query error analysis output (which queries each config wins/loses).

## Run 2 - Dec 5, 4:40 PM (Phoenix)

Done:
- Query-time metadata filters (`retrieval/filters.py`): doc-id allow-list, equality / any-of
  (list-valued fields match any element), numeric ranges; AND across conditions. Applied as
  pre-filters in BM25 (allow predicate), the in-memory store (mask before top-k) and Qdrant (native
  payload filter, metadata stored in the point payload). Exposed on `/search`, `/answer`,
  `/answer/stream` (`filter` body field, 422 on invalid filters) and the CLI (`--filter k=v`,
  `k>=n`, `doc_id=x`). In-memory vector metadata is persisted; indexes saved before this run load
  with metadata backfilled from chunks. A Qdrant collection created before this run needs a
  re-ingest for metadata filters (doc-id filters work either way).
- Markdown front matter (`key: value`, inline lists) becomes document metadata on directory ingest,
  plus `source` and `folder`.
- Streaming answers: `ClaudeLLM.stream` (beta messages stream, adaptive thinking, server-side
  fallbacks), `AnswerGenerator.stream` events (sources, deltas, done with validated citations),
  `POST /answer/stream` as SSE with `error` events, `hybrid-rag ask --stream`.
- Search cache: thread-safe LRU keyed by (index generation, query, k, config, filter); results
  copied in and out; `RAG_CACHE_SIZE` (default 256, 0 disables); hit/miss counts in `/stats`.
- Per-query error analysis: `eval --compare "Hybrid (RRF)" BM25 Dense` (wins/losses/ties and
  largest swings) and `--per-query out.jsonl`; wired into the CI eval job.
- Smoke test also checks a filtered search through the API against Qdrant and `/answer/stream`.

Test status: 190 passed, 3 skipped locally (2 real-model tests need Hugging Face; the Qdrant server
test passed locally against a Qdrant 1.20.3 container, including a payload-filter check). The
property test checks that Qdrant's filter translation selects exactly what the reference predicate
does. `scripts/smoke_api.py` passed against the API backed by a real Qdrant. ruff, ruff format and
mypy --strict clean.

Next steps (four runs left; Dec 6 10:40 PM is the slot's final polish run):
- Try `BAAI/bge-reranker-base` (CI eval) and a smaller `rerank_top_n`; report latency vs gain.
- Harder handbook split with longer multi-section docs and front-matter metadata, so chunking and
  filters show up in the benchmark.
- Cache benchmark (cold vs warm latency with real models), final README polish.
