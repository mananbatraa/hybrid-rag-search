"""Build the bundled ``data/handbook`` evaluation dataset (BEIR layout).

The corpus is the Markdown files in ``data/handbook/docs``; queries and graded
relevance judgements (2 = answers the question, 1 = partially relevant) are
hand-written below. Roughly a third of the queries are keyword-style (exact
identifiers, error codes, config names), a third are paraphrases that share few
words with the answer, and a third are in between.

Run: ``uv run python scripts/build_handbook_dataset.py``
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "data" / "handbook"

# (query id, text, {doc id: relevance})
QUERIES: list[tuple[str, str, dict[str, int]]] = [
    # keyword-style
    (
        "q01",
        "what does SQLSTATE 40001 serialization_failure mean",
        {"isolation-anomalies": 2, "mvcc-snapshot-isolation": 1},
    ),
    ("q02", "max.poll.interval.ms exceeded consumer kicked out of group", {"kafka-consumer-groups": 2}),
    ("q03", "InstallSnapshot RPC chunked offset", {"raft-snapshots": 2}),
    ("q04", "traceparent header format", {"distributed-tracing": 2}),
    ("q05", "SELECT FOR UPDATE SKIP LOCKED relay", {"transactional-outbox": 2, "isolation-anomalies": 1}),
    ("q06", "XFetch probabilistic early expiration formula", {"cache-stampede": 2}),
    ("q07", "prevLogIndex prevLogTerm consistency check", {"raft-log-replication": 2}),
    ("q08", "PostgreSQL VACUUM table bloat xmin xmax", {"mvcc-snapshot-isolation": 2}),
    ("q09", "ef_search ef_construction M parameters", {"hnsw-vector-index": 2}),
    (
        "q10",
        "429 Too Many Requests Retry-After header",
        {
            "token-bucket-rate-limiting": 2,
            "exponential-backoff-jitter": 1,
            "backpressure": 1,
            "sliding-window-rate-limiting": 1,
        },
    ),
    ("q11", "fsyncgate PostgreSQL fsync error cleared", {"write-ahead-logging": 2}),
    ("q12", "synchronous_commit off risk", {"write-ahead-logging": 2}),
    ("q13", "GCRA theoretical arrival time", {"token-bucket-rate-limiting": 2}),
    ("q14", "Idempotency-Key header 422 different body", {"idempotency-keys": 2}),
    ("q15", "X25519 key share ClientHello", {"tls-handshake": 2}),
    ("q16", "JWKS RS256 exp audience validation", {"oauth-refresh-tokens": 2}),
    ("q17", "k1 and b parameters BM25", {"bm25-ranking": 2}),
    ("q18", "RRF constant k=60 Cormack", {"reciprocal-rank-fusion": 2}),
    ("q19", "G-Counter PN-Counter OR-Set", {"crdts": 2}),
    ("q20", "singleflight Go duplicate suppression", {"cache-stampede": 2}),
    # paraphrase-style
    (
        "q21",
        "how do I stop all my clients from retrying at exactly the same moment after an outage",
        {"exponential-backoff-jitter": 2, "cache-stampede": 1},
    ),
    ("q22", "two doctors both go off call because each saw the other was on call", {"isolation-anomalies": 2}),
    (
        "q23",
        "why can't I just write to the database and then publish to the message broker",
        {"transactional-outbox": 2, "two-phase-commit": 1},
    ),
    (
        "q24",
        "how can a client safely retry a payment request after a timeout without charging twice",
        {"idempotency-keys": 2, "exponential-backoff-jitter": 1},
    ),
    ("q25", "what should happen to a message that keeps crashing my consumer", {"dead-letter-queues": 2}),
    (
        "q26",
        "how does a node that was cut off from the network avoid disrupting the cluster when it comes back",
        {"raft-leader-election": 2},
    ),
    ("q27", "undo the earlier steps when a multi-service business process fails halfway", {"saga-pattern": 2}),
    (
        "q28",
        "what happens when a popular cached item expires and thousands of requests miss together",
        {"cache-stampede": 2, "cache-strategies": 1},
    ),
    (
        "q29",
        "how do I tell whether two updates happened concurrently or one caused the other",
        {"vector-clocks": 2, "crdts": 1},
    ),
    ("q30", "merge edits from offline devices automatically without conflicts", {"crdts": 2, "vector-clocks": 1}),
    ("q31", "page me when we are burning through our reliability target too fast", {"slo-error-budgets": 2}),
    (
        "q32",
        "stop calling a dependency that keeps failing so it can recover",
        {"circuit-breaker": 2, "exponential-backoff-jitter": 1},
    ),
    ("q33", "add or remove a cache server without moving almost every key", {"consistent-hashing": 2}),
    ("q34", "cheaply rule out that a key exists before reading from disk", {"bloom-filters": 2, "lsm-trees": 1}),
    (
        "q35",
        "storage engine that turns random writes into sequential writes",
        {"lsm-trees": 2, "write-ahead-logging": 1},
    ),
    ("q36", "make sure a committed transaction survives a power failure", {"write-ahead-logging": 2}),
    ("q37", "keep readers from blocking writers in a database", {"mvcc-snapshot-isolation": 2}),
    ("q38", "a stolen refresh token gets used again", {"oauth-refresh-tokens": 2}),
    ("q39", "why recorded encrypted traffic stays safe even if the server key leaks later", {"tls-handshake": 2}),
    ("q40", "my queue keeps growing and latency explodes under load", {"backpressure": 2, "circuit-breaker": 1}),
    ("q41", "follow one user request across many microservices", {"distributed-tracing": 2}),
    (
        "q42",
        "a coordinator crashes after participants voted yes and they are stuck holding locks",
        {"two-phase-commit": 2},
    ),
    (
        "q43",
        "search that matches exact error codes and also synonyms",
        {"bm25-ranking": 2, "reciprocal-rank-fusion": 2, "cross-encoder-reranking": 1},
    ),
    (
        "q44",
        "combine results from keyword search and embedding search when scores are on different scales",
        {"reciprocal-rank-fusion": 2, "bm25-ranking": 1},
    ),
    (
        "q45",
        "model that reads the query and passage together to rescore the top results",
        {"cross-encoder-reranking": 2, "reciprocal-rank-fusion": 1},
    ),
    ("q46", "how big should the pieces of my documents be before embedding them", {"chunking-strategies": 2}),
    ("q47", "approximate nearest neighbour search graph structure like a skip list", {"hnsw-vector-index": 2}),
    (
        "q48",
        "too many clients exceeding the limit at the boundary between two minutes",
        {"sliding-window-rate-limiting": 2},
    ),
    ("q49", "allow short bursts but cap the average request rate", {"token-bucket-rate-limiting": 2}),
    (
        "q50",
        "the leader serving reads after it was replaced without knowing it",
        {"raft-log-replication": 2, "raft-leader-election": 1},
    ),
    # mixed
    ("q51", "Raft log grows forever, how is it compacted", {"raft-snapshots": 2}),
    ("q52", "difference between Paxos and Raft", {"paxos-overview": 2, "raft-leader-election": 1}),
    ("q53", "Kafka exactly-once offsets transactions", {"kafka-consumer-groups": 2}),
    ("q54", "replay messages from the DLQ after fixing the bug", {"dead-letter-queues": 2}),
    ("q55", "leveled versus size-tiered compaction", {"lsm-trees": 2}),
    ("q56", "B-tree page split crash recovery", {"b-trees": 2, "write-ahead-logging": 1}),
    ("q57", "cache-aside delete versus update on write", {"cache-strategies": 2}),
    ("q58", "head sampling versus tail sampling of traces", {"distributed-tracing": 2}),
    ("q59", "why does a Raft voter reject a candidate with a shorter log", {"raft-leader-election": 2}),
    ("q60", "add structure and headings as context to chunks", {"chunking-strategies": 2}),
]


def main() -> None:
    docs_dir = ROOT / "docs"
    with (ROOT / "corpus.jsonl").open("w", encoding="utf-8") as fh:
        for path in sorted(docs_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            title = text.splitlines()[0].lstrip("# ").strip()
            fh.write(json.dumps({"_id": path.stem, "title": title, "text": text}, ensure_ascii=False) + "\n")
    doc_ids = {p.stem for p in docs_dir.glob("*.md")}
    with (ROOT / "queries.jsonl").open("w", encoding="utf-8") as fh:
        for qid, text, _ in QUERIES:
            fh.write(json.dumps({"_id": qid, "text": text}) + "\n")
    (ROOT / "qrels").mkdir(exist_ok=True)
    with (ROOT / "qrels" / "test.tsv").open("w", encoding="utf-8") as fh:
        fh.write("query-id\tcorpus-id\tscore\n")
        for qid, _, rels in QUERIES:
            for doc, score in rels.items():
                if doc not in doc_ids:
                    raise SystemExit(f"{qid}: unknown document {doc}")
                fh.write(f"{qid}\t{doc}\t{score}\n")
    print(f"{len(doc_ids)} documents, {len(QUERIES)} queries")


if __name__ == "__main__":
    main()
