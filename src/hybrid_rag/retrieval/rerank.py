"""Second-stage rerankers: score (query, passage) pairs jointly."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable


@runtime_checkable
class Reranker(Protocol):
    @property
    def name(self) -> str: ...

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Relevance score per passage; higher is better. Scale is model specific."""
        ...


class CrossEncoderReranker:
    """Cross-encoder via fastembed, e.g. ``Xenova/ms-marco-MiniLM-L-6-v2`` or ``BAAI/bge-reranker-base``."""

    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2", batch_size: int = 32) -> None:
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError("CrossEncoderReranker needs the 'models' extra: uv sync --extra models") from exc
        self._model = TextCrossEncoder(model_name=model_name)
        self._name = model_name
        self._batch_size = batch_size

    @property
    def name(self) -> str:
        return self._name

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self._model.rerank(query, list(passages), batch_size=self._batch_size)]
