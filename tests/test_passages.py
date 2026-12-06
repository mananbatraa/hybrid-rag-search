from __future__ import annotations

import itertools

import pytest
from hypothesis import given
from hypothesis import strategies as st

from hybrid_rag.embeddings import HashingEmbedder
from hybrid_rag.eval.dataset import EvalDataset, load_beir
from hybrid_rag.eval.passages import PassageMap, markdown_headings, sections, slugify
from hybrid_rag.eval.retrieval import CHUNKING_CONFIGS, EvalConfig, evaluate_retrieval, multi_passage_queries
from hybrid_rag.models import Chunk, Document
from tests.conftest import ROOT

CHAPTERS = ROOT / "data" / "handbook-chapters"

GUIDE = (
    "# Guide\n\nIntro text.\n\n"
    "## Raft elections\n\nCandidates request votes.\n\n### Details\n\nRandomized timeouts.\n\n"
    "## Bloom filters\n\nFalse positives only.\n\n"
    "```\n## not a heading\n```\n"
)


def _chunk(doc: str, start: int, end: int) -> Chunk:
    return Chunk(f"{doc}#{start}", doc, "x", 0, start, end)


def test_slugify() -> None:
    assert slugify("Write-ahead logging and fsync") == "write-ahead-logging-and-fsync"
    assert slugify("  The TLS 1.3 handshake! ") == "the-tls-1-3-handshake"
    assert slugify("SLOs, error budgets & burn-rate alerts") == "slos-error-budgets-burn-rate-alerts"


def test_headings_skip_fenced_code() -> None:
    assert [h for _, _, h in markdown_headings(GUIDE)] == ["Guide", "Raft elections", "Details", "Bloom filters"]


def test_sections_partition_at_level() -> None:
    doc = Document("g", GUIDE)
    parts = sections(doc, 2)
    assert [s.unit for s in parts] == ["g#guide", "g#raft-elections", "g#bloom-filters"]
    assert parts[0].start == 0 and parts[-1].end == len(GUIDE)
    assert all(a.end == b.start for a, b in itertools.pairwise(parts))
    assert [s.unit for s in sections(doc, 3)][2] == "g#details"
    # Text before the first heading becomes the intro unit.
    assert sections(Document("p", "preamble\n\n## A\n\nbody"), 2)[0].unit == "p#"
    assert [s.unit for s in sections(Document("n", "no headings"), 2)] == ["n#"]


@given(st.lists(st.sampled_from(["word ", "\n", "## H1\n", "### H2\n", "# Top\n", "```\n"]), max_size=40))
def test_sections_always_cover_the_document(parts: list[str]) -> None:
    text = "".join(parts)
    secs = sections(Document("d", text), 2)
    if text:
        assert secs[0].start == 0 and secs[-1].end == len(text)
        assert all(a.end == b.start for a, b in itertools.pairwise(secs))
        assert all(s.start < s.end for s in secs)
    else:
        assert secs == []


def test_unit_is_section_with_largest_overlap() -> None:
    doc = Document("g", GUIDE)
    pm = PassageMap([doc, Document("other", "plain")], {"g#raft-elections"})
    assert pm.enabled and pm.level == 2
    raft = next(s for s in pm.sections_of("g") if s.unit == "g#raft-elections")
    bloom = GUIDE.index("## Bloom")
    assert pm.unit(_chunk("g", raft.start + 5, raft.start + 20)) == "g#raft-elections"
    # Straddling chunk: mostly in the Bloom section -> credited to Bloom only.
    assert pm.unit(_chunk("g", bloom - 3, bloom + 30)) == "g#bloom-filters"
    assert pm.unit(_chunk("g", bloom - 30, bloom + 3)) == "g#raft-elections"
    assert pm.unit(_chunk("other", 0, 5)) == "other#"  # unjudged docs are partitioned too
    assert pm.unit(_chunk("missing", 0, 5)) == "missing"


def test_judged_level_uses_shallowest_heading_with_that_slug() -> None:
    text = "# T\n\n## Clocks\n\na\n\n## Sets\n\n### Clocks\n\nb\n"
    pm = PassageMap([Document("d", text)], {"d#clocks"})
    assert pm.level == 2
    assert [s.unit for s in pm.sections_of("d")] == ["d#t", "d#clocks", "d#sets"]


def test_document_level_map_is_noop() -> None:
    pm = PassageMap([Document("g", GUIDE)], {"g"})
    assert not pm.enabled
    assert pm.unit(_chunk("g", 0, 5)) == "g"


def test_passage_qrels_are_validated() -> None:
    docs = [Document("g", GUIDE)]
    with pytest.raises(ValueError, match="unknown sections"):
        EvalDataset("x", docs, {"q": "?"}, {"q": {"g#nope": 1}})
    with pytest.raises(ValueError, match="unknown documents"):
        EvalDataset("x", docs, {"q": "?"}, {"q": {"zzz#raft-elections": 1}})
    with pytest.raises(ValueError, match="mix document ids and section ids"):
        EvalDataset("x", docs, {"q": "?", "r": "?"}, {"q": {"g#raft-elections": 1}, "r": {"g": 1}})
    dupes = Document("d", "# T\n\n## Same\n\na\n\n## Same\n\nb\n")
    with pytest.raises(ValueError, match="ambiguous"):
        EvalDataset("x", [dupes], {"q": "?"}, {"q": {"d#same": 1}})
    ok = EvalDataset("x", docs, {"q": "?"}, {"q": {"g#bloom-filters": 2}})
    assert ok.granularity == "passage"


def test_passage_level_eval_rewards_the_right_section() -> None:
    sec = "## {t}\n\n{b}\n\n"
    text = "# Handbook\n\n" + "".join(
        sec.format(t=t, b=b)
        for t, b in [
            ("Elections", "Leader election uses randomized timeouts and majority votes."),
            ("Bloom", "Bloom filters answer set membership with false positives."),
            ("Offsets", "Consumer groups commit offsets per partition."),
        ]
    )
    ds = EvalDataset(
        "one-doc",
        [Document("hb", text)],
        {"q1": "leader election timeouts", "q2": "false positives membership", "q3": "partition offsets"},
        {"q1": {"hb#elections": 2}, "q2": {"hb#bloom": 2}, "q3": {"hb#offsets": 2}},
    )
    small = EvalConfig("markdown", chunker="markdown", chunk_size=40)
    huge = EvalConfig("fixed huge", chunker="fixed", chunk_size=500, chunk_overlap=0)
    res = {r.config.name: r for r in evaluate_retrieval(ds, HashingEmbedder(128), [small, huge], ks=(1, 3))}
    # Section-sized chunks find each section first; one chunk for the whole document can only
    # ever be credited to a single section.
    assert res["markdown"].metrics["hit@1"] == 1.0
    assert res["fixed huge"].metrics["recall@3"] == pytest.approx(1 / 3)


def test_bundled_chapters_dataset_loads() -> None:
    ds = load_beir(CHAPTERS)
    assert ds.granularity == "passage" and ds.passages.level == 2
    assert len(ds.corpus) == 7 and len(ds.judged_queries) == 68
    assert len(multi_passage_queries(ds.qrels)) == 9
    assert all(len(d.text.split()) > 800 for d in ds.corpus)
    handbook = load_beir(ROOT / "data" / "handbook")
    assert sum(len(r) for r in ds.qrels.values()) == sum(len(r) for r in handbook.qrels.values())


def test_chapters_chunking_regression_guard() -> None:
    """Heading-aware chunks must beat sentence packing and big fixed windows on long documents."""
    ds = load_beir(CHAPTERS)
    configs = [c for c in CHUNKING_CONFIGS if c.name in {"markdown 160w", "sentence 160w", "fixed 320w / 64w overlap"}]
    res = {r.config.name: r.metrics["ndcg@10"] for r in evaluate_retrieval(ds, HashingEmbedder(512), configs)}
    assert res["markdown 160w"] >= 0.9
    assert res["markdown 160w"] > res["sentence 160w"] > res["fixed 320w / 64w overlap"]
