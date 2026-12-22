"""Provider factory that switches between Gemini API and Vertex AI via config."""

from __future__ import annotations

from legalease_rag.config import RAGConfig
from legalease_rag.providers.base import BaseLLMProvider, ConfigurationError
from legalease_rag.providers.gemini_provider import GeminiProvider
from legalease_rag.providers.vertex_provider import VertexAIProvider


def get_provider(config: RAGConfig) -> BaseLLMProvider:
    """Instantiate the configured LLM provider (`gemini` or `vertex`)."""
    if config.provider == "gemini":
        return GeminiProvider(config)
    if config.provider == "vertex":
        return VertexAIProvider(config)
    raise ConfigurationError(
        f"Unsupported LLM provider {config.provider!r}. Expected 'gemini' or 'vertex'."
    )
