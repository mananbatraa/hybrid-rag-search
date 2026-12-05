"""LLM-judged answer faithfulness.

For each question the pipeline retrieves, answers with citations, and a judge model
splits the answer into atomic claims and marks each as supported or not by the
sources the answer was given. Reported metrics:

* ``faithfulness`` - supported claims / all claims (mean over answered questions)
* ``citation_precision`` - cited sources the judge found relevant to a claim / all cited
* ``answer_rate`` - share of questions answered rather than declined
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from hybrid_rag.generation.answer import AnswerGenerator, format_sources
from hybrid_rag.generation.llm import LLM, LLMError
from hybrid_rag.retrieval.hybrid import HybridRetriever

JUDGE_SYSTEM = """You grade whether an answer is supported by the sources it was given.

Split the answer into atomic factual claims (ignore filler and the citation markers themselves).
For each claim decide whether the sources, read literally, support it. A claim that needs outside
knowledge is not supported, even if it is true. List the source numbers that support each claim."""

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "supported": {"type": "boolean"},
                    "supporting_sources": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["claim", "supported", "supporting_sources"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["claims"],
    "additionalProperties": False,
}


@dataclass
class FaithfulnessResult:
    question_id: str
    answered: bool
    claims: int = 0
    supported: int = 0
    cited: int = 0
    cited_and_used: int = 0
    error: str | None = None


@dataclass
class FaithfulnessReport:
    results: list[FaithfulnessResult] = field(default_factory=list)

    @property
    def faithfulness(self) -> float:
        scores = [r.supported / r.claims for r in self.results if r.answered and r.claims]
        return statistics.fmean(scores) if scores else 0.0

    @property
    def citation_precision(self) -> float:
        cited = sum(r.cited for r in self.results)
        return sum(r.cited_and_used for r in self.results) / cited if cited else 0.0

    @property
    def answer_rate(self) -> float:
        ok = [r for r in self.results if r.error is None]
        return sum(r.answered for r in ok) / len(ok) if ok else 0.0

    @property
    def errors(self) -> int:
        return sum(1 for r in self.results if r.error is not None)


def judge_prompt(question: str, answer: str, sources: str) -> str:
    return f"<sources>\n{sources}\n</sources>\n\n<question>{question}</question>\n\n<answer>\n{answer}\n</answer>"


def evaluate_faithfulness(
    questions: Mapping[str, str],
    retriever: HybridRetriever,
    generator: AnswerGenerator,
    judge: LLM,
    k: int = 6,
) -> FaithfulnessReport:
    report = FaithfulnessReport()
    for qid, question in questions.items():
        try:
            hits = retriever.search(question, k)
            answer = generator.answer(question, hits)
            if not answer.grounded:
                report.results.append(FaithfulnessResult(qid, answered=False))
                continue
            verdict = judge.complete_json(
                JUDGE_SYSTEM, judge_prompt(question, answer.text, format_sources(hits)), JUDGE_SCHEMA
            )
        except LLMError as exc:
            report.results.append(FaithfulnessResult(qid, answered=False, error=str(exc)))
            continue
        claims = verdict.get("claims") or []
        used = {int(n) for c in claims if c.get("supported") for n in c.get("supporting_sources", [])}
        cited = {c.number for c in answer.citations}
        report.results.append(
            FaithfulnessResult(
                qid,
                answered=True,
                claims=len(claims),
                supported=sum(1 for c in claims if c.get("supported")),
                cited=len(cited),
                cited_and_used=len(cited & used),
            )
        )
    return report
