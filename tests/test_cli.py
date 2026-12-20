from __future__ import annotations

import json
from pathlib import Path

import pytest

from hybrid_rag.cli import main
from tests.conftest import HANDBOOK

NO_RERANK_CONFIGS = {
    "BM25",
    "Dense",
    "Hybrid (weighted)",
    "Hybrid (RRF)",
    "Hybrid (weighted, adaptive)",
    "Hybrid (RRF, adaptive)",
}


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


def test_reingest_skips_unchanged_and_prunes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "docs"
    src.mkdir()
    (src / "a.md").write_text("# A\n\nAlpha is the first letter.\n")
    (src / "b.md").write_text("# B\n\nBeta is the second letter.\n")
    assert main(["ingest", str(src)]) == 0
    assert "2 documents (0 unchanged, 0 replaced): 2 chunks, 2 embedded" in capsys.readouterr().out
    assert main(["ingest", str(src)]) == 0  # loads the saved index: fingerprints persisted
    assert "2 documents (2 unchanged, 0 replaced): 0 chunks, 0 embedded" in capsys.readouterr().out
    (src / "b.md").unlink()
    (src / "a.md").write_text("# A\n\nAlpha is the first letter.\n\n## More\n\nA new section.\n")
    assert main(["ingest", str(src), "--prune"]) == 0
    out = capsys.readouterr().out
    assert "1 documents (0 unchanged, 1 replaced, 1 removed): 2 chunks, 1 embedded, 1 vectors reused" in out
    assert main(["search", "Beta second letter", "--mode", "bm25"]) == 0
    assert "b.md" not in capsys.readouterr().out
    assert main(["ingest", str(src), "--force"]) == 0
    assert "(0 unchanged, 1 replaced): 2 chunks, 2 embedded, 0 vectors reused" in capsys.readouterr().out


def test_ingest_jsonl(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["ingest", str(HANDBOOK / "corpus.jsonl")]) == 0
    assert "ingested 35 documents" in capsys.readouterr().out


def test_eval_writes_outputs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "results" / "handbook"
    assert main(["eval", "--dataset", str(HANDBOOK), "--max-queries", "10", "--chunking", "--out", str(out)]) == 0
    md = out.with_suffix(".md").read_text()
    assert "| Hybrid (RRF) |" in md and "chunking strategies" in md
    data = json.loads(out.with_suffix(".json").read_text())
    assert {r["name"] for r in data["retrieval"]} == NO_RERANK_CONFIGS
    assert len(data["chunking"]) == 6
    assert "recall@10" in capsys.readouterr().out


def test_search_with_filter(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["ingest", str(HANDBOOK / "docs")]) == 0
    capsys.readouterr()
    assert main(["search", "consumer group rebalancing", "-k", "3", "--filter", "doc_id=b-trees.md"]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line[:3].strip().rstrip(".").isdigit()]
    assert lines and all("b-trees.md#" in line for line in lines)


def test_search_rejects_bad_filter() -> None:
    with pytest.raises(ValueError, match="key=value"):
        main(["search", "x", "--filter", "oops"])


@pytest.mark.parametrize("stream", [True, False])
def test_ask(stream: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import hybrid_rag.service as service_mod
    from hybrid_rag.generation.answer import AnswerGenerator
    from tests.conftest import StreamingFakeLLM

    real = service_mod.build_service

    def fake_build(*args: object, **kwargs: object) -> service_mod.RagService:
        svc = real(with_llm=False)
        svc.generator = AnswerGenerator(StreamingFakeLLM("Rebalancing pauses consumers [1].", piece=6))
        return svc

    assert main(["ingest", str(HANDBOOK / "docs")]) == 0
    monkeypatch.setattr(service_mod, "build_service", fake_build)
    args = ["ask", "what happens during a rebalance?", "--filter", "doc_id=kafka-consumer-groups.md"]
    assert main([*args, "--stream"] if stream else args) == 0
    out = capsys.readouterr().out
    assert "Rebalancing pauses consumers [1]." in out
    assert "[1] kafka-consumer-groups.md" in out


def test_eval_compare_and_per_query(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out, per_query = tmp_path / "r", tmp_path / "pq.jsonl"
    args = ["eval", "--dataset", str(HANDBOOK), "--max-queries", "12", "--out", str(out)]
    assert main([*args, "--compare", "Hybrid (RRF)", "BM25", "Dense", "--per-query", str(per_query)]) == 0
    md = out.with_suffix(".md").read_text()
    assert "per-query error analysis" in md and "**Hybrid (RRF) vs BM25** (ndcg@10)" in md
    comparisons = json.loads(out.with_suffix(".json").read_text())["comparisons"]
    assert [c["baseline"] for c in comparisons] == ["BM25", "Dense"]
    rows = [json.loads(line) for line in per_query.read_text().splitlines()]
    assert len(rows) == 12 and set(rows[0]["configs"]) == NO_RERANK_CONFIGS
    with pytest.raises(SystemExit, match="unknown configuration"):
        main([*args, "--compare", "Nope", "BM25"])


def test_eval_passage_level_with_reranker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from hybrid_rag import cli
    from tests.conftest import ROOT, ReverseReranker

    rerankers: list[ReverseReranker] = []

    def fake_reranker(model_name: str) -> ReverseReranker:
        assert model_name == "BAAI/bge-reranker-base"
        rerankers.append(ReverseReranker())
        return rerankers[-1]

    monkeypatch.setattr(cli, "CrossEncoderReranker", fake_reranker)
    out = tmp_path / "chapters"
    args = ["eval", "--dataset", str(ROOT / "data" / "handbook-chapters"), "--max-queries", "4", "--out", str(out)]
    args += ["--cache-latency"]
    args += ["--rerank", "--reranker-model", "BAAI/bge-reranker-base", "--rerank-top-n", "7"]
    assert main(args) == 0
    md = out.with_suffix(".md").read_text()
    assert "rerank reverse top 7; passage-level qrels" in md
    assert "| Hybrid (RRF) + rerank |" in md
    assert rerankers and all(len(passages) <= 7 for _, passages in rerankers[0].calls)
    assert "search cache, cold vs warm" in md and "4 hits / 4 misses" in md
    assert json.loads(out.with_suffix(".json").read_text())["cache_latency"]["queries"] == 4
    assert "passage-level qrels" in capsys.readouterr().err


def test_eval_reports_multi_passage_queries(tmp_path: Path) -> None:
    out = tmp_path / "full"
    assert main(["eval", "--dataset", str(HANDBOOK), "--out", str(out)]) == 0
    md = out.with_suffix(".md").read_text()
    assert "multi-passage queries (9 needing 2+ passages)" in md
    section = md.split("multi-passage queries")[1]
    assert "| complete@10 |" in section and "p50 ms" not in section.split("###")[0]
    data = json.loads(out.with_suffix(".json").read_text())["multi_passage"]
    assert data["queries"] == ["q43"] + [f"q{n}" for n in range(61, 69)]
    assert {r["name"] for r in data["results"]} == NO_RERANK_CONFIGS
    assert all(0.0 <= r["complete@10"] <= 1.0 for r in data["results"])


def test_eval_without_multi_passage_queries_has_no_section(tmp_path: Path) -> None:
    out = tmp_path / "first10"
    assert main(["eval", "--dataset", str(HANDBOOK), "--max-queries", "10", "--out", str(out)]) == 0
    assert "multi-passage" not in out.with_suffix(".md").read_text()
    assert "multi_passage" not in json.loads(out.with_suffix(".json").read_text())
