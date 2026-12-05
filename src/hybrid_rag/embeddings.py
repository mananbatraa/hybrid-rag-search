"""Embedding models behind one small protocol.

* :class:`HashingEmbedder` - deterministic feature-hashing vectors (word unigrams and
  bigrams plus character trigrams). No model download, so tests and the offline
  evaluation run anywhere; it captures surface overlap and morphology, not meaning.
* :class:`FastEmbedEmbedder` - real sentence embeddings via ONNX (``fastembed``),
  e.g. ``BAAI/bge-small-en-v1.5``. Installed with the ``models`` extra.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from itertools import pairwise
from typing import Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from hybrid_rag.text import raw_tokens, stem

Vector = npt.NDArray[np.float32]
Matrix = npt.NDArray[np.float32]


@runtime_checkable
class Embedder(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        """Return an ``(n, dim)`` float32 matrix of L2-normalised vectors."""
        ...

    def embed_query(self, text: str) -> Vector:
        """Return a ``(dim,)`` float32 L2-normalised vector."""
        ...


def l2_normalize(m: npt.NDArray[Any]) -> Matrix:
    m = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    out: Matrix = (m / norms).astype(np.float32)
    return out


class HashingEmbedder:
    """Signed feature hashing into ``dim`` buckets, L2-normalised."""

    def __init__(self, dim: int = 512) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim

    @property
    def name(self) -> str:
        return f"hashing-{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def _features(self, text: str) -> list[tuple[str, float]]:
        words = [stem(t) for t in raw_tokens(text)]
        feats: list[tuple[str, float]] = [(f"w:{w}", 1.0) for w in words]
        feats += [(f"b:{a}_{b}", 0.5) for a, b in pairwise(words)]
        for w in words:
            padded = f"<{w}>"
            feats += [(f"c:{padded[i : i + 3]}", 0.25) for i in range(max(len(padded) - 2, 0))]
        return feats

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
        return h % self._dim, (1.0 if (h >> 63) & 1 else -1.0)

    def _embed(self, text: str) -> Vector:
        v = np.zeros(self._dim, dtype=np.float32)
        for feat, weight in self._features(text):
            idx, sign = self._bucket(feat)
            v[idx] += sign * weight
        # Sub-linear scaling damps very frequent features.
        v = np.sign(v) * np.sqrt(np.abs(v))
        vec: Vector = l2_normalize(v[None, :])[0]
        return vec

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.stack([self._embed(t) for t in texts])

    def embed_query(self, text: str) -> Vector:
        return self._embed(text)


class FastEmbedEmbedder:
    """Sentence embeddings via fastembed (ONNX runtime, CPU friendly)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: str | None = None) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError("FastEmbedEmbedder needs the 'models' extra: uv sync --extra models") from exc
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        self._name = model_name
        self._dim = len(next(iter(self._model.query_embed("dimension probe"))))

    @property
    def name(self) -> str:
        return self._name

    @property
    def dim(self) -> int:
        return self._dim

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return l2_normalize(np.stack(list(self._model.passage_embed(list(texts)))))

    def embed_query(self, text: str) -> Vector:
        vec: Vector = l2_normalize(np.stack(list(self._model.query_embed(text))))[0]
        return vec


def make_embedder(kind: str, model_name: str = "BAAI/bge-small-en-v1.5", dim: int = 512) -> Embedder:
    match kind:
        case "hashing":
            return HashingEmbedder(dim)
        case "fastembed":
            return FastEmbedEmbedder(model_name)
    raise ValueError(f"unknown embedder: {kind!r} (hashing, fastembed)")
