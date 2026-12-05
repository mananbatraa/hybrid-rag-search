"""Command line interface: ``hybrid-rag {ingest,search,ask,eval,serve}``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from hybrid_rag.config import Settings
from hybrid_rag.embeddings import make_embedder
from hybrid_rag.eval.dataset import load_beir
from hybrid_rag.eval.retrieval import CHUNKING_CONFIGS, DEFAULT_CONFIGS, evaluate_retrieval, results_table
from hybrid_rag.ingest.loaders import load_directory, load_jsonl
from hybrid_rag.retrieval.hybrid import SearchMode
from hybrid_rag.retrieval.rerank import CrossEncoderReranker, Reranker


def _cmd_ingest(args: argparse.Namespace) -> int:
    from hybrid_rag.service import build_service

    svc = build_service(with_llm=False)
    path = Path(args.path)
    docs = load_jsonl(path) if path.suffix == ".jsonl" else load_directory(path)
    result = svc.index.ingest(docs)
    svc.persist()
    print(f"ingested {result.documents} documents into {result.chunks} chunks ({result.replaced} replaced)")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    from hybrid_rag.service import build_service

    svc = build_service(with_llm=False)
    cfg = svc.retriever.config.with_overrides(mode=SearchMode(args.mode) if args.mode else None)
    for i, hit in enumerate(svc.search(args.query, args.k, cfg), 1):
        ranks = ", ".join(f"{k}#{v}" for k, v in hit.ranks.items())
        print(f"{i:2}. {hit.chunk.id}  score={hit.score:.4f}  [{ranks}]")
        print(f"    {hit.chunk.context}")
        print(f"    {hit.chunk.text[:200].replace(chr(10), ' ')}")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    from hybrid_rag.service import build_service

    svc = build_service(with_llm=True)
    answer = svc.answer(args.question, args.k)
    print(answer.text)
    if answer.citations:
        print()
        for c in answer.citations:
            print(f"[{c.number}] {c.doc_id} ({c.title}) chars {c.start}-{c.end}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    dataset = load_beir(Path(args.dataset), args.split, args.max_queries)
    embedder = make_embedder(args.embedder, args.embedding_model)
    reranker: Reranker | None = CrossEncoderReranker(args.reranker_model) if args.rerank else None
    print(
        f"dataset {dataset.name}: {len(dataset.corpus)} docs, {len(dataset.judged_queries)} judged queries; "
        f"embedder {embedder.name}; reranker {reranker.name if reranker else 'none'}",
        file=sys.stderr,
    )
    sections: dict[str, object] = {}
    md = [f"### {dataset.name} - retrieval ({embedder.name})", ""]
    results = evaluate_retrieval(dataset, embedder, DEFAULT_CONFIGS, reranker, candidate_k=args.candidate_k)
    md.append(results_table(results))
    sections["retrieval"] = [{"name": r.config.name, **r.metrics, "p50_ms": r.latency_ms_p50} for r in results]
    if args.chunking:
        chunk_results = evaluate_retrieval(dataset, embedder, CHUNKING_CONFIGS, None, candidate_k=args.candidate_k)
        md += ["", f"### {dataset.name} - chunking strategies (Hybrid RRF, {embedder.name})", ""]
        md.append(results_table(chunk_results))
        sections["chunking"] = [{"name": r.config.name, **r.metrics} for r in chunk_results]
    if args.faithfulness:
        md += ["", *_faithfulness(args, dataset, embedder, reranker, sections)]
    text = "\n".join(md) + "\n"
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".md").write_text(text)
        out.with_suffix(".json").write_text(json.dumps(sections, indent=2))
    return 0


def _faithfulness(
    args: argparse.Namespace,
    dataset: object,
    embedder: object,
    reranker: Reranker | None,
    sections: dict[str, object],
) -> list[str]:
    from hybrid_rag.eval.dataset import EvalDataset
    from hybrid_rag.eval.faithfulness import evaluate_faithfulness
    from hybrid_rag.generation.answer import AnswerGenerator
    from hybrid_rag.generation.llm import ClaudeLLM
    from hybrid_rag.index import Index
    from hybrid_rag.ingest.chunking import make_chunker
    from hybrid_rag.retrieval.hybrid import HybridRetriever, RetrievalConfig

    assert isinstance(dataset, EvalDataset)
    settings = Settings()
    index = Index(make_chunker("markdown"), embedder)  # type: ignore[arg-type]
    index.ingest(dataset.corpus)
    retriever = HybridRetriever(index, RetrievalConfig(rerank=reranker is not None), reranker)
    llm = ClaudeLLM(model=settings.anthropic_model, effort=settings.answer_effort)
    questions = dict(list(dataset.judged_queries.items())[: args.faithfulness])
    report = evaluate_faithfulness(questions, retriever, AnswerGenerator(llm), llm)
    sections["faithfulness"] = {
        "questions": len(questions),
        "faithfulness": report.faithfulness,
        "citation_precision": report.citation_precision,
        "answer_rate": report.answer_rate,
        "errors": report.errors,
    }
    return [
        f"### {dataset.name} - answer faithfulness (LLM judge, {len(questions)} questions)",
        "",
        "| faithfulness | citation precision | answer rate | errors |",
        "|---:|---:|---:|---:|",
        f"| {report.faithfulness:.3f} | {report.citation_precision:.3f} | {report.answer_rate:.3f} | {report.errors} |",
    ]


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("hybrid_rag.api.app:app", host=args.host, port=args.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hybrid-rag", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("ingest", help="ingest a directory of .md/.txt files or a corpus.jsonl")
    s.add_argument("path")
    s.set_defaults(func=_cmd_ingest)

    s = sub.add_parser("search", help="search the index")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=8)
    s.add_argument("--mode", choices=[m.value for m in SearchMode])
    s.set_defaults(func=_cmd_search)

    s = sub.add_parser("ask", help="answer a question with citations (needs ANTHROPIC_API_KEY)")
    s.add_argument("question")
    s.add_argument("-k", type=int, default=None)
    s.set_defaults(func=_cmd_ask)

    s = sub.add_parser("eval", help="evaluate retrieval (and optionally faithfulness) on a BEIR-style dataset")
    s.add_argument("--dataset", default="data/handbook")
    s.add_argument("--split", default="test")
    s.add_argument("--max-queries", type=int, default=None)
    s.add_argument("--embedder", choices=["hashing", "fastembed"], default="hashing")
    s.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    s.add_argument("--rerank", action="store_true", help="add cross-encoder reranking rows")
    s.add_argument("--reranker-model", default="Xenova/ms-marco-MiniLM-L-6-v2")
    s.add_argument("--candidate-k", type=int, default=50)
    s.add_argument("--chunking", action="store_true", help="also compare chunking strategies")
    s.add_argument("--faithfulness", type=int, default=0, metavar="N", help="judge N answers with Claude")
    s.add_argument("--out", help="write <out>.md and <out>.json")
    s.set_defaults(func=_cmd_eval)

    s = sub.add_parser("serve", help="run the HTTP API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=_cmd_serve)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=Settings().log_level, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
