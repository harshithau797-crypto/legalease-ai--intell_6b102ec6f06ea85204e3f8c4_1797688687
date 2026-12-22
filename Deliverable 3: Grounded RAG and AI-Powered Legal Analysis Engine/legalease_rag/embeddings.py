"""Configurable semantic embedding providers for LegalEase AI."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Optional

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from legalease_rag.config import RAGConfig

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class GeminiEmbeddingFunction(EmbeddingFunction[Documents]):
    """Semantic embeddings powered by the official `google-genai` SDK.

    Uses `client.models.embed_content(model=..., contents=...)` with
    `gemini-embedding-001` by default. Supports injecting a mock `client`
    for automated testing without live API calls.
    """

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: str = "gemini-embedding-001",
        enterprise: bool = False,
        project: Optional[str] = None,
        location: str = "global",
        client: Optional[Any] = None,
    ) -> None:
        self.model = model
        self._enterprise = enterprise
        if client is not None:
            self._client = client
        else:
            from google import genai

            if enterprise:
                if not project:
                    raise ValueError("GOOGLE_CLOUD_PROJECT is required for Vertex AI embeddings.")
                self._client = genai.Client(enterprise=True, project=project, location=location)
            else:
                if not api_key:
                    raise ValueError("GEMINI_API_KEY is required for Gemini embeddings.")
                self._client = genai.Client(api_key=api_key)

    @staticmethod
    def name() -> str:
        return "legalease_gemini_embedding"

    def get_config(self) -> dict[str, Any]:
        return {"model": self.model, "enterprise": self._enterprise}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "GeminiEmbeddingFunction":
        return GeminiEmbeddingFunction(
            model=str(config.get("model", "gemini-embedding-001")),
            enterprise=bool(config.get("enterprise", False)),
        )

    def __call__(self, input: Documents) -> Embeddings:
        if not input:
            return []
        response = self._client.models.embed_content(
            model=self.model,
            contents=list(input),
        )
        embeddings = getattr(response, "embeddings", None) or []
        return [list(item.values) for item in embeddings]


class LocalOfflineEmbeddingFunction(EmbeddingFunction[Documents]):
    """Deterministic offline embedding function for tests and offline fallback.

    Uses signed feature hashing over lowercase alphanumeric tokens with L2
    normalization. Requires no network access, API keys, or model downloads.
    """

    def __init__(self, dimension: int = 128) -> None:
        if dimension < 8:
            raise ValueError("dimension must be >= 8.")
        self.dimension = dimension

    @staticmethod
    def name() -> str:
        return "legalease_local_offline_embedding"

    def get_config(self) -> dict[str, Any]:
        return {"dimension": self.dimension}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "LocalOfflineEmbeddingFunction":
        return LocalOfflineEmbeddingFunction(dimension=int(config.get("dimension", 128)))

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def __call__(self, input: Documents) -> Embeddings:
        return [self._embed_one(text) for text in input]


def get_embedding_function(config: RAGConfig) -> EmbeddingFunction[Documents]:
    """Select an embedding provider from `RAGConfig`.

    - `offline`: always return `LocalOfflineEmbeddingFunction`.
    - `gemini`: require Gemini/Vertex credentials and return `GeminiEmbeddingFunction`.
    - `auto`: prefer `GeminiEmbeddingFunction` when credentials are present,
      otherwise fall back to `LocalOfflineEmbeddingFunction`.
    """
    choice = config.embedding_provider.strip().lower()
    if choice == "offline":
        return LocalOfflineEmbeddingFunction()
    if choice == "gemini":
        if config.provider == "vertex" and config.vertex_project:
            return GeminiEmbeddingFunction(
                enterprise=True,
                project=config.vertex_project,
                location=config.vertex_location,
                model=config.embedding_model,
            )
        return GeminiEmbeddingFunction(
            api_key=config.gemini_api_key,
            model=config.embedding_model,
        )
    if choice == "auto":
        if config.provider == "vertex" and config.vertex_project:
            return GeminiEmbeddingFunction(
                enterprise=True,
                project=config.vertex_project,
                location=config.vertex_location,
                model=config.embedding_model,
            )
        if config.gemini_api_key:
            return GeminiEmbeddingFunction(
                api_key=config.gemini_api_key,
                model=config.embedding_model,
            )
        return LocalOfflineEmbeddingFunction()
    raise ValueError(
        f"Unsupported EMBEDDING_PROVIDER={config.embedding_provider!r}. "
        "Choose one of: auto, gemini, offline."
    )
