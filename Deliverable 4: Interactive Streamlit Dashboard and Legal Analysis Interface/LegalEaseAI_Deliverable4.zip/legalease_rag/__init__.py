"""LegalEase AI — Grounded RAG + Gemini + Vertex AI Integration Module."""

from legalease_rag.config import RAGConfig
from legalease_rag.embeddings import (
    GeminiEmbeddingFunction,
    LocalOfflineEmbeddingFunction,
    get_embedding_function,
)
from legalease_rag.engine import MISSING_RISK_CATEGORIES_WARNING, GroundedRAGEngine
from legalease_rag.prompts import NOT_FOUND_MESSAGE, get_system_prompt
from legalease_rag.providers import (
    AuthenticationError,
    BaseLLMProvider,
    ConfigurationError,
    GeminiProvider,
    LLMProviderError,
    RateLimitError,
    VertexAIProvider,
    get_provider,
)
from legalease_rag.ingestion import (
    SUPPORTED_EXTENSIONS,
    DocumentIngestor,
    IngestionResult,
)
from legalease_rag.retriever import ChromaRetriever
from legalease_rag.schemas import (
    DEFAULT_LEGAL_RISK_CATEGORIES,
    ChatMessage,
    Citation,
    DeadlineItem,
    DocumentChunk,
    LegalAnalysisResponse,
    ObligationItem,
    RAGRequest,
    RAGResponse,
    RAGTask,
    RiskAttentionItem,
)

__all__ = [
    "AuthenticationError",
    "BaseLLMProvider",
    "DEFAULT_LEGAL_RISK_CATEGORIES",
    "ChatMessage",
    "ChromaRetriever",
    "Citation",
    "ConfigurationError",
    "DeadlineItem",
    "DocumentChunk",
    "DocumentIngestor",
    "IngestionResult",
    "SUPPORTED_EXTENSIONS",
    "GeminiEmbeddingFunction",
    "GeminiProvider",
    "LocalOfflineEmbeddingFunction",
    "GroundedRAGEngine",
    "LLMProviderError",
    "LegalAnalysisResponse",
    "MISSING_RISK_CATEGORIES_WARNING",
    "NOT_FOUND_MESSAGE",
    "ObligationItem",
    "RAGConfig",
    "RAGRequest",
    "RAGResponse",
    "RAGTask",
    "RateLimitError",
    "RiskAttentionItem",
    "VertexAIProvider",
    "get_embedding_function",
    "get_provider",
    "get_system_prompt",
]
