"""Settings from environment variables (prefix ``RAG_``) or a ``.env`` file."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from hybrid_rag.generation.llm import DEFAULT_MODEL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    index_dir: Path = Path("./var/index")
    """Where chunks (and in-memory vectors) are persisted."""
    persist: bool = True
    """Load the index from ``index_dir`` at startup and save it after every write."""

    chunker: Literal["fixed", "sentence", "markdown"] = "markdown"
    chunk_size: int = Field(default=160, gt=0, description="words per chunk")
    chunk_overlap: int = Field(default=1, ge=0, description="words (fixed) or sentences (sentence/markdown)")

    embedder: Literal["hashing", "fastembed"] = "hashing"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    hashing_dim: int = Field(default=512, gt=0)

    vector_store: Literal["memory", "qdrant"] = "memory"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "chunks"

    reranker: Literal["none", "cross-encoder"] = "none"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_top_n: int = Field(default=10, gt=0)

    fusion: Literal["rrf", "weighted"] = "rrf"
    """Default fusion when a request does not choose one."""
    bm25_weight: float = Field(default=1.0, ge=0)
    dense_weight: float = Field(default=1.0, ge=0)
    """Per-retriever fusion weights (RRF and weighted fusion both use them). Raise
    ``dense_weight`` on corpora where lexical matches are mostly noise (see the SciFact
    multi-passage results in the README)."""
    adaptive_fusion: bool = False
    """Tilt fusion weights per query: identifier-heavy queries toward BM25, natural-language
    queries toward dense (``hybrid_rag.retrieval.routing``). Requests can override it."""
    adaptive_boost: float = Field(default=2.0, ge=1.0)
    """Weight multiplier for the retriever a routed query favours."""
    rrf_k: int = Field(default=60, ge=0)
    candidate_k: int = Field(default=50, gt=0)
    default_k: int = Field(default=8, gt=0, le=100)
    cache_size: int = Field(default=256, ge=0, description="LRU entries of search results; 0 disables")

    anthropic_model: str = DEFAULT_MODEL
    answer_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    answer_context_chunks: int = Field(default=6, gt=0, le=50)
    answer_max_tokens: int = Field(default=4096, gt=0)

    api_keys_file: Path | None = None
    """JSON file of API keys (``hybrid_rag.api.auth``). Unset: the HTTP API is open to anyone
    who can reach it."""

    log_level: str = "INFO"

    @field_validator("api_keys_file", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        return None if value == "" else value  # docker compose passes unset variables as ""

    @model_validator(mode="after")
    def _some_weight(self) -> Settings:
        if self.bm25_weight == 0 and self.dense_weight == 0:
            raise ValueError("RAG_BM25_WEIGHT and RAG_DENSE_WEIGHT cannot both be 0")
        return self
