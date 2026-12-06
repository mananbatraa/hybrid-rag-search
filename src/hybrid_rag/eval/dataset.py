"""Evaluation datasets in BEIR layout.

```
<dir>/corpus.jsonl    {"_id": ..., "title": ..., "text": ...}
<dir>/queries.jsonl   {"_id": ..., "text": ...}
<dir>/qrels/<split>.tsv   query-id <TAB> corpus-id <TAB> score   (with header row)
```

The bundled ``data/handbook`` dataset and BEIR datasets such as SciFact load the
same way. A corpus-id may also name a section, ``<doc id>#<heading slug>``, for
passage-level judgements over long Markdown documents (``data/handbook-chapters``);
see :mod:`hybrid_rag.eval.passages`.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

from hybrid_rag.eval.passages import PassageMap, is_passage_id, judged_units
from hybrid_rag.ingest.loaders import load_jsonl
from hybrid_rag.models import Document


@dataclass(frozen=True)
class EvalDataset:
    name: str
    corpus: list[Document]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]
    """query id -> {doc id or ``doc#section``: graded relevance > 0}"""
    passages: PassageMap = field(init=False, repr=False, compare=False)
    """Maps retrieved chunks to judged units; a no-op for document-level qrels."""

    def __post_init__(self) -> None:
        doc_ids = {d.id for d in self.corpus}
        missing_q = set(self.qrels) - set(self.queries)
        if missing_q:
            raise ValueError(f"qrels reference unknown queries: {sorted(missing_q)[:5]}")
        units = judged_units(self.qrels)
        passage_units = {u for u in units if is_passage_id(u)}
        if passage_units and passage_units != units:
            raise ValueError("qrels mix document ids and section ids; judge one granularity per dataset")
        missing_d = units - doc_ids - passage_units
        if missing_d:
            raise ValueError(f"qrels reference unknown documents: {sorted(missing_d)[:5]}")
        object.__setattr__(self, "passages", PassageMap(self.corpus, passage_units))

    @property
    def granularity(self) -> str:
        return "passage" if self.passages.enabled else "document"

    @property
    def judged_queries(self) -> dict[str, str]:
        """Queries that have at least one relevant document."""
        return {q: t for q, t in self.queries.items() if self.qrels.get(q)}


def load_beir(directory: Path, split: str = "test", max_queries: int | None = None) -> EvalDataset:
    corpus = list(load_jsonl(directory / "corpus.jsonl"))
    queries: dict[str, str] = {}
    with (directory / "queries.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                queries[str(row.get("_id", row.get("id")))] = str(row["text"])
    qrels: dict[str, dict[str, int]] = {}
    with (directory / "qrels" / f"{split}.tsv").open(encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        for i, row in enumerate(reader):
            if not row or (i == 0 and not row[-1].strip().lstrip("-").isdigit()):
                continue  # header
            qid, did, score = row[0], row[1], int(row[2])
            if score > 0:
                qrels.setdefault(qid, {})[did] = score
    if max_queries is not None:
        keep = sorted(qrels)[:max_queries]
        qrels = {q: qrels[q] for q in keep}
    queries = {q: t for q, t in queries.items() if q in qrels}
    return EvalDataset(directory.name, corpus, queries, qrels)
