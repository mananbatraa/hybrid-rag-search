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

Next steps (superseded by run 3 below):
- Try `BAAI/bge-reranker-base` (CI eval) and a smaller `rerank_top_n`; report latency vs gain.
- Harder handbook split with longer multi-section docs and front-matter metadata, so chunking and
  filters show up in the benchmark.
- Cache benchmark (cold vs warm latency with real models), final README polish.

## Run 3 - Dec 5, 10:40 PM (Phoenix)

Done:
- Passage-level relevance (`eval/passages.py`): qrels may name a section as
  `<doc id>#<heading slug>`. Documents are partitioned at the judged heading level (intro unit
  `<doc id>#`), and each retrieved chunk is credited to the single section it overlaps most, so
  big or misaligned chunks are not rewarded for touching many sections. The dataset validates
  unknown sections, ambiguous anchors and mixed document/section qrels.
- `data/handbook-chapters`: the 35 handbook docs merged into 7 long chapters (840-1,250 words),
  same 60 queries judged per section; generated by `scripts/build_handbook_dataset.py` (CI checks
  both splits are in sync). Chunking now matters: offline nDCG@10 markdown 160w 0.938, fixed 160w
  0.894, sentence 160w 0.863, fixed 320w 0.746. A regression test pins that ordering.
- New chunking row `fixed 320w / 64w overlap`; `eval --rerank-top-n`; report headers name the
  reranker, top-n and qrels granularity.
- `eval --cache-latency` (`eval/latency.py`): cold (miss) vs warm (hit) search latency through
  the LRU cache, nearest-rank percentiles; offline p50 0.30 ms -> 0.013 ms.
- CI eval job: chapters benchmark with bge-small + MiniLM (+ chunking, cache latency), and a
  reranker comparison on chapters (`BAAI/bge-reranker-base` top 30, MiniLM top 10).

Test status: 203 passed, 3 skipped locally (2 real-model tests, 1 Qdrant server test; all run in
CI). ruff, ruff format, mypy --strict clean.

CI (run 47614663191 on d4767ec): lint, test, docker and eval all green. Real-model numbers from the
eval job log are in the README: on the chapters, MiniLM top 10 = top 30 quality (nDCG@10 0.957 vs
0.956) at 83 ms vs 295 ms per query; bge-reranker-base is best (nDCG@10 0.961, hit@1 0.967) but
2.4 s/query on CPU; fixed 320w chunks drop to 0.766 vs markdown 0.936. Cache: cold p50 309 ms ->
warm 0.012 ms. Faithfulness step is skipped (no ANTHROPIC_API_KEY repo secret).

Next steps (three runs left; Dec 6 10:40 PM is the final polish run):
- Consider defaulting `rerank_top_n` to 10 (README recommends it); update config docs and tests.
- Section-aware answer citations (cite `doc#section` with heading path in API responses).
- A few chapter-specific queries whose answers span two sections (multi-passage recall).
- Final README polish, architecture diagram check, screenshots of the API docs if useful.

## Run 4 - Dec 6, 10:40 AM (Phoenix)

Done:
- `rerank_top_n` defaults to 10 (settings, `RetrievalConfig`, CLI, eval). CI's reranker comparison
  now runs MiniLM and bge-reranker-base explicitly at top 30 against the top-10 default.
- Section-aware citations: `hybrid_rag/markdown.py` (heading parser, GitHub-style slugs, `-1`/`-2`
  suffixes for repeated headings) is shared by the Markdown chunker and passage-level eval. Chunks
  record `anchor` (innermost heading; "" under the document title) and expose `ref`
  (`doc_id#anchor`) and `section` (heading path below the title). Citations, `/search` hits, SSE
  sources and `ask` output carry `ref`/`anchor`/`section`; answers add `cited_sections` (citation
  numbers grouped per section). Old indexes load with empty anchors until re-ingested.
- 8 multi-passage queries (q61-q68; with q43 that makes 9 queries whose full answer needs two
  documents / sections). `complete@k` metric (every top-grade unit in the top k) and a
  multi-passage table in eval reports and JSON (`multi_passage`).
- Smoke test checks the top hit's `ref` (section) for three queries.

Test status: 220 passed, 3 skipped locally (2 real-model tests, 1 Qdrant server test; all run in
CI). ruff, ruff format, mypy --strict clean. API smoke test passed locally (in-memory store).

CI (run 47681279140 on b9280f1): lint, test, docker, eval all green. README real-model tables
refreshed from that eval log (68 queries): chapters MiniLM top 10 nDCG@10 0.957 = top 30 at 269 vs
738 ms; bge-reranker-base top 30 0.954 at 5.9 s and complete@10 0.889; multi-passage complete@10 on
chapters: Hybrid RRF 1.000, BM25 0.889, dense 0.778. SciFact (23 multi-abstract claims): dense best
(complete@10 0.609 vs RRF 0.522). SciFact rerank top 10: nDCG@10 0.718 at 728 ms.

Next steps (two runs left; Dec 6 10:40 PM is the final polish run):
- Optional: show `cited_sections` in a tiny HTML demo page or the OpenAPI example.
- Maybe a weighted-fusion default for dense-heavy corpora is worth a note (SciFact multi-passage).
- Final pass: README read-through, CI badge, check the docker smoke against Qdrant end to end.

## Run 5 - Dec 6, 4:40 PM (Phoenix)

Done:
- Demo page at `/` (`src/hybrid_rag/api/static/index.html`, package data, no build step, no
  third-party scripts, light/dark): search with mode / fusion / k / rerank / metadata filter
  (`team=platform year>=2024 doc_id=raft`, parsed client-side into the API's filter), hit cards with
  section ref and per-retriever rank badges, Ask streams `/answer/stream` via fetch + an SSE reader,
  `[n]` markers link to the numbered source cards (out-of-range markers flagged while streaming),
  cited sections and dropped citations after `done`, stream errors shown. `/?q=` searches on load.
- `GET /documents` (limit/offset): id, title, chunk count, section refs, metadata
  (`Index.documents()`).
- Playwright (Python, pinned 1.63.0 to match the sandbox Chromium) browser tests against a live
  uvicorn server with a fake streaming LLM: 9 tests. They skip only when no Chromium can launch;
  CI installs Chromium and sets `RAG_REQUIRE_E2E=1` so they cannot skip there.
- Smoke script also checks the demo page and `GET /documents`. README: Demo page section with
  screenshot (`docs/demo-search.png`), endpoint table, diagram now says rerank top-10.

Test status: 232 passed, 3 skipped locally (2 real-model tests, 1 Qdrant server test; all run in
CI). ruff, ruff format, mypy --strict clean. API smoke test passed locally (in-memory store).

Next steps (one run left, Dec 6 10:40 PM, final polish):
- Confirm CI green incl. browser tests; README read-through; final ALL TESTS PASSING line.

## Run 6 - Dec 6, 10:40 PM (Phoenix), final polish

Done:
- Confirmed CI run 47718228026 (run 5's push) green in all jobs, including the browser tests and the
  real-model eval.
- Server-side fusion defaults: `RAG_FUSION` (`rrf` / `weighted`) and `RAG_BM25_WEIGHT` /
  `RAG_DENSE_WEIGHT` feed the default `RetrievalConfig` (both fusions use the weights; `0` drops a
  retriever from the fused list; both `0` is rejected at startup). Motivated by the SciFact
  multi-passage result, where dense alone beats equal-weight RRF. Requests can still override
  `fusion` per call.
- `GET /stats` reports the retrieval defaults (mode, fusion, weights, rrf_k, candidate_k, rerank,
  rerank_top_n), so a deployment's effective config is visible.
- README: config table rows, SciFact note on tilting fusion, endpoint table, test counts.

Test status: 235 passed, 3 skipped locally (2 real-model tests, 1 Qdrant server test; all run in
CI). ruff, ruff format, mypy --strict clean.

Slot finished (Dec 5-6). Ideas if the project is revisited:
- Benchmark dense-tilted weights (e.g. dense 2x) on SciFact and the chapters in the eval job.
- Query-dependent fusion (route identifier-like queries to BM25-heavy weights).
- Set an `ANTHROPIC_API_KEY` repo secret so CI runs the LLM-judged faithfulness step.

## Improvement run - Dec 8, 1:20 PM (Phoenix)

Done:
- Exact MaxScore-style dynamic pruning for BM25 top-k (`BM25Index.search`, term-at-a-time):
  per-term upper bounds (IDF x max tf-saturation factor, cached per term and dropped on every
  add/remove), terms scored rarest first, admission stops once the k-th partial score beats what
  the remaining terms could add, then candidates that cannot catch up are dropped. Exhaustive
  scoring (`scores()`, `search(prune=False)`) uses the same term order, so scores are bit-identical.
- Tests: Hypothesis equivalence on random corpora / filters / k, equivalence across interleaved
  writes, bit-identical scores, pruning skips common-term postings (filter call count), and two
  targeted invalidation tests (add, remove) verified to fail without invalidation.
- `scripts/bench_bm25.py` (synthetic Zipf corpus or any BEIR dir; exits 1 on any difference); CI
  eval job runs it on 100k synthetic docs and SciFact. 100k docs: k=10 13.9x, k=50 10.1x faster; SciFact (5k docs) 2.2x / 1.3x; CI run 48154481783 all green.

Test status: 242 passed, 3 skipped locally (run in CI). ruff, ruff format, mypy --strict clean.

Next ideas: query-dependent fusion weights (identifier-like queries -> BM25-heavy); block-max
bounds or a numpy/CSR scoring path for the exhaustive fallback.

## Improvement run - Dec 14, 3:20 AM (Phoenix)

Done:
- Query-adaptive fusion (`retrieval/routing.py`): each hybrid query is routed from its text alone.
  `lexical` (>= 1/3 of content words identifier-like: letters+digits, 3+ digit codes, snake_case,
  dotted.names, camelCase/PascalCase, ALLCAPS, Header-Names) multiplies the BM25 weight by
  `RAG_ADAPTIVE_BOOST` (2); `semantic` (no identifiers, >= 4 content words) multiplies the dense
  weight; `balanced` leaves weights alone. Works with RRF and weighted fusion; weight 0 stays 0.
- Off by default (`RAG_ADAPTIVE_FUSION`); per-request `adaptive`; `/search` returns `route`
  (route, identifiers, weights); `/stats` reports `adaptive` / `adaptive_boost`; demo page toggle
  shows the route in the results title; `hybrid-rag search --adaptive`; cache key covers it.
- Eval: "Hybrid (weighted, adaptive)" and "Hybrid (RRF, adaptive)" rows plus an nDCG@10 table per
  route in every report (`routes` counts in the JSON).
- Tests: identifier/route examples, Hypothesis property (at most one weight scaled, by exactly the
  boost), adaptive search == search with the routed weights (both fusions), cache separation, API,
  CLI, settings validation, route table, a demo-page browser test.

Results (CI run 49264912820): weighted + adaptive is the best non-reranked config on SciFact
(nDCG@10 0.733 vs 0.729 weighted, 0.719 dense; multi-passage recall@10 0.777 -> 0.799); the lexical
route gains 0.010-0.013 on handbook identifier queries with both fusions; the semantic route hurts
RRF on the handbook (0.929 -> 0.897). Default stays off; README explains when to enable it.

Test status: 300 passed, 3 skipped locally (run in CI). ruff, ruff format, mypy --strict clean.

Next ideas: per-route boosts (lexical-only for RRF); numpy/CSR exhaustive BM25 path.

## Improvement run - Dec 20, 3:20 AM (Phoenix)

Done:
- Incremental ingest (`index.py`): per-document SHA-256 fingerprint of text, title, metadata and
  the chunker's settings (`Chunker.signature`), stored in the manifest (version 2; version 1 still
  loads). Unchanged documents are skipped without a write (generation unchanged, caches stay warm).
  Changed documents re-chunk; chunks whose indexed text matches an old chunk of the same document
  reuse its vector via the new `VectorStore.get_vectors` (numpy row / Qdrant `retrieve`). Chunking,
  vector lookups and embedding run outside the index lock. `force` re-embeds everything.
- `IngestResult` / `POST /documents` report `unchanged`, `embedded`, `reused`; request takes
  `force`. CLI `ingest --force` and `--prune` (deletes indexed documents missing from the source);
  persist is skipped when nothing changed.
- `scripts/bench_ingest.py`: cold build, no-op re-ingest, 10% edited, metadata-only, forced; each
  checked against a from-scratch build (exit 1 on difference). CI test job runs it with the hashing
  embedder; eval job runs it with bge-small and adds the tables to the job summary.
- Tests: fingerprint coverage, skip, edit re-embeds only the changed chunk (memory + Qdrant),
  metadata-only change embeds nothing and filters see the new payload, force, mixed batches,
  delete forgets the fingerprint, manifest v1 -> v2, `get_vectors` on both stores (and on a Qdrant
  server past one retrieve batch), API and CLI (prune), and a Hypothesis property: any edit leaves
  the index equal to a fresh build and never re-embeds known text.

Results (bge-small, CI): an edit to 1 of 7 chapters embeds 1 chunk instead of 148 (0.02 s vs 4.1 s);
metadata change on every document embeds 0 of 148.

Test status: 312 passed, 3 skipped locally (Qdrant server test also passed against a local
Qdrant 1.20.3). ruff, ruff format, mypy --strict clean.

Next ideas: per-route adaptive boosts (lexical-only for RRF); numpy/CSR exhaustive BM25 path;
reuse vectors across documents (renamed files) with a global text-hash map.

## Improvement run - Dec 29, 6:40 AM (Phoenix)

Done:
- Fixed wrong-vector reuse: incremental ingest fetched the vector to reuse by chunk id, so after a
  concurrent write, or a crash between the Qdrant write and the save, a chunk could keep another
  text's vector for good. Vectors now carry a `text_hash` (model + text) and are found by it
  (`VectorStore.find_vectors`); reuse therefore also works across documents (renamed files).
- Fixed repair by re-ingest: load warned "re-ingest to repair", but matching fingerprints made the
  re-ingest skip the document. Load now audits hashes; damaged documents are never skipped.
- `hybrid-rag repair [--check]` rebuilds vectors from stored chunks; `/stats` `damaged_documents`.
- Atomic saves: per-save file names, `manifest.json` (version 3) replaced last, old files cleaned
  up. Versions 1 and 2 still load; the next save upgrades them.
- `bench_ingest.py`: rename scenario. New tests in `tests/test_consistency.py` (race, crash before
  save, crash at each fsync, wiped store, old layouts, CLI).

Test status: 336 passed, 3 skipped locally (Qdrant server test also passed against a local
Qdrant 1.20.3). ruff, ruff format, mypy --strict clean.

Next ideas: per-route adaptive boosts (lexical-only for RRF); numpy/CSR exhaustive BM25 path;
`repair` over HTTP for deployments without shell access.

## Improvement run - Jan 2, 6:40 AM (Phoenix)

Done:
- API keys (`api/auth.py`, `RAG_API_KEYS_FILE`): every data route needs a bearer key once the file is
  set; `writer` keys may ingest and delete, `reader` keys may only read. Only SHA-256 hashes are stored;
  `hybrid-rag create-key` prints a key once. Without a file the API stays open and logs a warning.
- A reader key can carry a document filter, AND-ed with the request filter (`filters.combine`) before
  retrieval. It also limits `GET /documents`, and `/stats` hides whole-index numbers.
- Fixed a stale-metadata leak: a hit is re-checked against the chunk returned, since the vector store
  can still hold a document's old metadata.
- Demo page asks for a key on 401. Compose passes `RAG_API_KEYS_FILE`; CI's docker job repeats the smoke
  test with keys on, including a key limited to one document.

Test status: 383 passed, 3 skipped locally (run in CI). ruff, ruff format, mypy --strict clean.

Next ideas: reload the key file without a restart; per-key rate limits; per-route adaptive boosts
(lexical-only for RRF); `repair` over HTTP.
