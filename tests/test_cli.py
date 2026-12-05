from __future__ import annotations

import json
from pathlib import Path

import pytest

from hybrid_rag.cli import main
from tests.conftest import HANDBOOK


@pytest.fixture(autouse=True)
def _env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def test_ingest_directory_then_search(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["ingest", str(HANDBOOK / "docs")]) == 0
    assert "ingested 35 documents" in capsys.readouterr().out
    assert main(["search", "max.poll.interval.ms", "-k", "2", "--mode", "bm25"]) == 0
    out = capsys.readouterr().out
    assert "kafka-consumer-groups.md#" in out and "bm25#1" in out


def test_ingest_jsonl(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["ingest", str(HANDBOOK / "corpus.jsonl")]) == 0
    assert "ingested 35 documents" in capsys.readouterr().out


def test_eval_writes_outputs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "results" / "handbook"
    assert main(["eval", "--dataset", str(HANDBOOK), "--max-queries", "10", "--chunking", "--out", str(out)]) == 0
    md = out.with_suffix(".md").read_text()
    assert "| Hybrid (RRF) |" in md and "chunking strategies" in md
    data = json.loads(out.with_suffix(".json").read_text())
    assert {r["name"] for r in data["retrieval"]} == {"BM25", "Dense", "Hybrid (weighted)", "Hybrid (RRF)"}
    assert len(data["chunking"]) == 5
    assert "recall@10" in capsys.readouterr().out
