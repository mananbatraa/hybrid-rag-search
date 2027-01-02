"""End-to-end smoke test against a running API: ingest the handbook, search, delete.

Usage: ``uv run python scripts/smoke_api.py [base_url]``

Set ``RAG_API_KEY`` to a writer key when the server requires keys, and ``RAG_SCOPED_KEY`` to a
reader key limited to ``doc_id=bloom-filters`` to also check that a scoped key cannot leave its scope.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import httpx

CORPUS = Path(__file__).resolve().parent.parent / "data" / "handbook" / "corpus.jsonl"


def wait_ready(client: httpx.Client, timeout: float = 90.0) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            if client.get("/healthz").status_code == 200:
                return
        except httpx.TransportError:
            pass
        if time.monotonic() > deadline:
            raise SystemExit("API did not become healthy")
        time.sleep(1)


def _bearer(key: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"} if key else {}


def check_scoped_key(base_url: str, key: str) -> None:
    """A key limited to one document: nothing else is searchable, listed or writable."""
    if httpx.get(f"{base_url}/documents").status_code != 401:
        raise SystemExit("the API answered without a key")
    with httpx.Client(base_url=base_url, timeout=60, headers=_bearer(key)) as client:
        body = {"query": "max.poll.interval.ms exceeded", "k": 20}
        for flt in (None, {"doc_ids": ["kafka-consumer-groups"]}):
            r = client.post("/search", json={**body, "filter": flt})
            r.raise_for_status()
            got = {h["doc_id"] for h in r.json()["hits"]}
            if got != (set() if flt else {"bloom-filters"}):
                raise SystemExit(f"scoped key saw {got} with filter {flt}")
        if [d["id"] for d in client.get("/documents").json()["documents"]] != ["bloom-filters"]:
            raise SystemExit("scoped key listed other documents")
        if client.delete("/documents/bloom-filters").status_code != 403:
            raise SystemExit("a reader key could delete a document")
    print("scoped key ok")


def main(base_url: str) -> None:
    with httpx.Client(base_url=base_url, timeout=60, headers=_bearer(os.environ.get("RAG_API_KEY"))) as client:
        wait_ready(client)
        docs = [json.loads(line) for line in CORPUS.read_text().splitlines() if line.strip()]
        payload = {"documents": [{"id": d["_id"], "title": d["title"], "text": d["text"]} for d in docs]}
        r = client.post("/documents", json=payload)
        r.raise_for_status()
        print("ingest:", r.json())

        # query -> expected top section (doc_id#heading-anchor)
        checks = {
            "max.poll.interval.ms exceeded": "kafka-consumer-groups#rebalancing",
            "two doctors both go off call": "isolation-anomalies#common-anomalies",
            "InstallSnapshot RPC": "raft-snapshots#installsnapshot",
        }
        for query, expected in checks.items():
            r = client.post("/search", json={"query": query, "k": 3})
            r.raise_for_status()
            top = r.json()["hits"][0]
            print(f"search {query!r} -> {top['ref']} ranks={top['ranks']}")
            if top["ref"] != expected:
                raise SystemExit(f"expected {expected} for {query!r}, got {top['ref']}")

        # Metadata filter is applied inside both retrievers (Qdrant payload filter for dense).
        allowed = ["bloom-filters", "b-trees"]
        flt = {"doc_ids": allowed}
        r = client.post("/search", json={"query": "max.poll.interval.ms exceeded", "k": 5, "filter": flt})
        r.raise_for_status()
        got = {h["doc_id"] for h in r.json()["hits"]}
        print(f"filtered search -> {sorted(got)}")
        if not got or not got <= set(allowed):
            raise SystemExit(f"filter leaked documents: {got}")

        if scoped := os.environ.get("RAG_SCOPED_KEY"):
            check_scoped_key(base_url, scoped)

        # Streaming answers need ANTHROPIC_API_KEY; without it the endpoint must refuse cleanly.
        r = client.post("/answer/stream", json={"question": "what is a bloom filter?"})
        if r.status_code not in (200, 503):
            raise SystemExit(f"/answer/stream returned {r.status_code}")

        page = client.get("/")
        if page.status_code != 200 or "/answer/stream" not in page.text:
            raise SystemExit(f"demo page missing: {page.status_code}")
        listed = client.get("/documents", params={"limit": 1000}).json()
        if "raft-snapshots" not in {d["id"] for d in listed["documents"]}:
            raise SystemExit("GET /documents does not list an ingested document")
        print(f"demo page ok, {listed['total']} documents listed")

        stats = client.get("/stats").json()
        print("stats:", stats)
        if stats["vectors"] != stats["chunks"] or listed["total"] != stats["documents"]:
            raise SystemExit("vector store and chunk store disagree")
        assert client.delete("/documents/raft-snapshots").status_code == 204
        after = client.get("/stats").json()
        if after["documents"] != stats["documents"] - 1 or after["vectors"] != after["chunks"]:
            raise SystemExit(f"delete did not propagate: {after}")
        print("smoke test passed")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000")
