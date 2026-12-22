"""LLM provider adapters for LegalEase AI."""

from legalease_rag.providers.base import (
    AuthenticationError,
    BaseLLMProvider,
    ConfigurationError,
    LLMProviderError,
    RateLimitError,
)
from legalease_rag.providers.factory import get_provider
from legalease_rag.providers.gemini_provider import GeminiProvider
from legalease_rag.providers.vertex_provider import VertexAIProvider

__all__ = [
    "AuthenticationError",
    "BaseLLMProvider",
    "ConfigurationError",
    "GeminiProvider",
    "LLMProviderError",
    "RateLimitError",
    "VertexAIProvider",
    "get_provider",
]
