"""Command line interface: ``hybrid-rag {ingest,repair,search,ask,eval,create-key,serve}``."""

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
from hybrid_rag.eval.retrieval import (
    CHUNKING_CONFIGS,
    DEFAULT_CONFIGS,
    MULTI_PASSAGE_COLUMNS,
    compare_per_query,
    comparison_markdown,
    evaluate_retrieval,
    multi_passage_queries,
    queries_by_route,
    results_table,
    route_table,
    subset_results,
)
from hybrid_rag.ingest.loaders import load_directory, load_jsonl
from hybrid_rag.retrieval.filters import parse_cli_filter
from hybrid_rag.retrieval.hybrid import RetrievalConfig, SearchMode
from hybrid_rag.retrieval.rerank import CrossEncoderReranker, Reranker


def _cmd_ingest(args: argparse.Namespace) -> int:
    from hybrid_rag.service import build_service

    svc = build_service(with_llm=False)
    path = Path(args.path)
    docs = list(load_jsonl(path) if path.suffix == ".jsonl" else load_directory(path))
    result = svc.index.ingest(docs, force=args.force)
    removed = 0
    if args.prune:  # make the index mirror the source: drop documents no longer in it
        present = {d.id for d in docs}
        removed = svc.index.delete([d for d in svc.index.document_ids() if d not in present])
    if result.unchanged < result.documents or removed:
        svc.persist()
    print(
        f"ingested {result.documents} documents ({result.unchanged} unchanged, {result.replaced} replaced"
        + (f", {removed} removed" if args.prune else "")
        + f"): {result.chunks} chunks, {result.embedded} embedded, {result.reused} vectors reused"
    )
    return 0


def _cmd_repair(args: argparse.Namespace) -> int:
    from hybrid_rag.service import build_service

    svc = build_service(with_llm=False)
    if args.check:
        report = svc.index.audit()
        print(f"{len(report.damaged)} of {svc.index.document_count} documents damaged")
        for doc_id in report.damaged:
            print(f"  {doc_id}")
        unknown = report.unknown_vectors
    else:
        result = svc.index.repair()
        if result.documents:
            svc.persist()
        print(
            f"repaired {result.documents} of {svc.index.document_count} documents: "
            f"{result.embedded} chunks embedded, {result.reused} vectors reused"
        )
        unknown = result.unknown_vectors
    if unknown:
        print(f"{unknown} vectors belong to documents not in this index (left alone)")
    return 1 if args.check and report.damaged else 0


def _cmd_search(args: argparse.Namespace) -> int:
    from hybrid_rag.service import build_service

    svc = build_service(with_llm=False)
    cfg = svc.retriever.config.with_overrides(
        mode=SearchMode(args.mode) if args.mode else None, adaptive=True if args.adaptive else None
    )
    flt = parse_cli_filter(args.filter)
    routed = svc.retriever.route(args.query, cfg)
    if routed is not None:
        weights = ", ".join(f"{k} x{v:g}" for k, v in routed.weights.items())
        ids = f" identifiers {list(routed.identifiers)}" if routed.identifiers else ""
        print(f"route: {routed.route.value} ({weights}){ids}")
    for i, hit in enumerate(svc.search(args.query, args.k, cfg, flt), 1):
        ranks = ", ".join(f"{k}#{v}" for k, v in hit.ranks.items())
        print(f"{i:2}. {hit.chunk.id}  score={hit.score:.4f}  [{ranks}]")
        print(f"    {hit.chunk.context}")
        print(f"    {hit.chunk.text[:200].replace(chr(10), ' ')}")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    from hybrid_rag.generation.answer import DeltaEvent, DoneEvent
    from hybrid_rag.service import build_service

    svc = build_service(with_llm=True)
    flt = parse_cli_filter(args.filter)
    if args.stream:
        answer = None
        for event in svc.stream_answer(args.question, args.k, flt=flt):
            if isinstance(event, DeltaEvent):
                print(event.text, end="", flush=True)
            elif isinstance(event, DoneEvent):
                answer = event.answer
        print()
        assert answer is not None
    else:
        answer = svc.answer(args.question, args.k, flt=flt)
        print(answer.text)
    if answer.citations:
        print()
        for c in answer.citations:
            where = f"{c.title} > {c.section}" if c.section else c.title
            print(f"[{c.number}] {c.ref} ({where}) chars {c.start}-{c.end}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    dataset = load_beir(Path(args.dataset), args.split, args.max_queries)
    embedder = make_embedder(args.embedder, args.embedding_model)
    reranker: Reranker | None = CrossEncoderReranker(args.reranker_model) if args.rerank else None
    print(
        f"dataset {dataset.name}: {len(dataset.corpus)} docs, {len(dataset.judged_queries)} judged queries "
        f"({dataset.granularity}-level qrels); "
        f"embedder {embedder.name}; reranker {reranker.name if reranker else 'none'}",
        file=sys.stderr,
    )
    sections: dict[str, object] = {}
    models = embedder.name + (f", rerank {reranker.name} top {args.rerank_top_n}" if reranker else "")
    md = [f"### {dataset.name} - retrieval ({models}; {dataset.granularity}-level qrels)", ""]
    results = evaluate_retrieval(
        dataset,
        embedder,
        DEFAULT_CONFIGS,
        reranker,
        candidate_k=args.candidate_k,
        rerank_top_n=args.rerank_top_n,
    )
    md.append(results_table(results))
    sections["retrieval"] = [{"name": r.config.name, **r.metrics, "p50_ms": r.latency_ms_p50} for r in results]
    groups = queries_by_route(dataset.judged_queries)
    md += ["", f"### {dataset.name} - by query route (adaptive fusion router)", ""]
    md.append(route_table(results, groups))
    sections["routes"] = {g: len(ids) for g, ids in groups.items()}
    multi = multi_passage_queries(dataset.qrels)
    multi = [q for q in multi if q in dataset.judged_queries]
    if multi:
        subset = subset_results(results, multi)
        md += ["", f"### {dataset.name} - multi-passage queries ({len(multi)} needing 2+ passages)", ""]
        md.append(results_table(subset, MULTI_PASSAGE_COLUMNS, latency=False))
        sections["multi_passage"] = {
            "queries": multi,
            "results": [{"name": r.config.name, **{c: r.metrics[c] for c in MULTI_PASSAGE_COLUMNS}} for r in subset],
        }
    by_name = {r.config.name: r for r in results}
    if args.compare:
        candidate, baselines = args.compare[0], args.compare[1:]
        missing = [n for n in args.compare if n not in by_name]
        if missing:
            raise SystemExit(f"--compare: unknown configuration(s) {missing}; choose from {sorted(by_name)}")
        md += ["", f"### {dataset.name} - per-query error analysis", ""]
        comparisons = []
        for base in baselines:
            cmp = compare_per_query(by_name[base], by_name[candidate], args.compare_metric)
            md += [comparison_markdown(cmp, dataset.queries), ""]
            comparisons.append(
                {
                    "baseline": base,
                    "candidate": candidate,
                    "metric": cmp.metric,
                    "wins": [d.query_id for d in cmp.wins],
                    "losses": [d.query_id for d in cmp.losses],
                    "ties": cmp.ties,
                }
            )
        sections["comparisons"] = comparisons
    if args.per_query:
        path = Path(args.per_query)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for qid, text in dataset.judged_queries.items():
                row = {"query_id": qid, "query": text, "relevant": dataset.qrels[qid]}
                row["configs"] = {r.config.name: r.per_query[qid] for r in results if qid in r.per_query}
                fh.write(json.dumps(row) + "\n")
    if args.chunking:
        chunk_results = evaluate_retrieval(dataset, embedder, CHUNKING_CONFIGS, None, candidate_k=args.candidate_k)
        md += ["", f"### {dataset.name} - chunking strategies (Hybrid RRF, {embedder.name})", ""]
        md.append(results_table(chunk_results))
        sections["chunking"] = [{"name": r.config.name, **r.metrics} for r in chunk_results]
    if args.cache_latency:
        from hybrid_rag.eval.latency import cache_latency

        cfg = RetrievalConfig(rerank=reranker is not None, candidate_k=args.candidate_k, rerank_top_n=args.rerank_top_n)
        report = cache_latency(dataset, embedder, reranker, config=cfg)
        md += ["", f"### {dataset.name} - search cache, cold vs warm ({models})", "", report.markdown("Search")]
        sections["cache_latency"] = {
            "queries": report.queries,
            "cold": vars(report.cold),
            "warm": vars(report.warm),
            "speedup_p50": report.speedup_p50,
        }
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


def _cmd_create_key(args: argparse.Namespace) -> int:
    from hybrid_rag.api.auth import Role, create_key

    path = args.file or Settings().api_keys_file
    if path is None:
        print("error: pass --file or set RAG_API_KEYS_FILE", file=sys.stderr)
        return 2
    try:
        scope = parse_cli_filter(args.filter)
        key = create_key(path, args.name, Role(args.role), scope.to_dict() if scope is not None else None)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"added {args.name!r} ({args.role}) to {path}; restart the server to load it", file=sys.stderr)
    print("this key is shown only once:", file=sys.stderr)
    print(key)
    return 0


_FILTER_HELP = "metadata filter, repeatable: team=eng (repeat a key to OR values), year>=2024, doc_id=x"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hybrid-rag", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("ingest", help="ingest a directory of .md/.txt files or a corpus.jsonl")
    s.add_argument("path")
    s.add_argument("--force", action="store_true", help="re-embed every document, even unchanged ones")
    s.add_argument("--prune", action="store_true", help="delete indexed documents that are not in PATH")
    s.set_defaults(func=_cmd_ingest)

    s = sub.add_parser("repair", help="rebuild missing or out-of-date vectors from the stored chunks")
    s.add_argument("--check", action="store_true", help="only list damaged documents; exit 1 if there are any")
    s.set_defaults(func=_cmd_repair)

    s = sub.add_parser("search", help="search the index")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=8)
    s.add_argument("--mode", choices=[m.value for m in SearchMode])
    s.add_argument("--adaptive", action="store_true", help="tilt fusion weights per query (see README)")
    s.add_argument("--filter", action="append", default=[], metavar="COND", help=_FILTER_HELP)
    s.set_defaults(func=_cmd_search)

    s = sub.add_parser("ask", help="answer a question with citations (needs ANTHROPIC_API_KEY)")
    s.add_argument("question")
    s.add_argument("-k", type=int, default=None)
    s.add_argument("--filter", action="append", default=[], metavar="COND", help=_FILTER_HELP)
    s.add_argument("--stream", action="store_true", help="print the answer as it is generated")
    s.set_defaults(func=_cmd_ask)

    s = sub.add_parser("eval", help="evaluate retrieval (and optionally faithfulness) on a BEIR-style dataset")
    s.add_argument("--dataset", default="data/handbook")
    s.add_argument("--split", default="test")
    s.add_argument("--max-queries", type=int, default=None)
    s.add_argument("--embedder", choices=["hashing", "fastembed"], default="hashing")
    s.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    s.add_argument("--rerank", action="store_true", help="add cross-encoder reranking rows")
    s.add_argument("--reranker-model", default="Xenova/ms-marco-MiniLM-L-6-v2")
    s.add_argument("--rerank-top-n", type=int, default=10, help="fused candidates the cross-encoder rescores")
    s.add_argument("--candidate-k", type=int, default=50)
    s.add_argument("--chunking", action="store_true", help="also compare chunking strategies")
    s.add_argument(
        "--compare",
        nargs="+",
        metavar="CONFIG",
        help='per-query wins/losses of the first configuration against each other one, e.g. "Hybrid (RRF)" BM25',
    )
    s.add_argument("--compare-metric", default="ndcg@10")
    s.add_argument("--per-query", metavar="PATH", help="write per-query metrics for every configuration as JSONL")
    s.add_argument("--cache-latency", action="store_true", help="measure cold vs warm (cached) search latency")
    s.add_argument("--faithfulness", type=int, default=0, metavar="N", help="judge N answers with Claude")
    s.add_argument("--out", help="write <out>.md and <out>.json")
    s.set_defaults(func=_cmd_eval)

    s = sub.add_parser("create-key", help="create an HTTP API key and print it once")
    s.add_argument("name", help="who the key is for (shown in logs)")
    s.add_argument("--role", choices=["reader", "writer"], default="reader")
    s.add_argument(
        "--filter", action="append", default=[], metavar="COND", help="documents a reader key may see; " + _FILTER_HELP
    )
    s.add_argument("--file", type=Path, help="key file (default: RAG_API_KEYS_FILE)")
    s.set_defaults(func=_cmd_create_key)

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
