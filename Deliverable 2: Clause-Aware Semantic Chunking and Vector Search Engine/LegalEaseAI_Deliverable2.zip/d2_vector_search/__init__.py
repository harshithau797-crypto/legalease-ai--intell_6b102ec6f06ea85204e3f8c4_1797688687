"""LegalEase AI — Deliverable 2: Clause-Aware Semantic Chunking & Vector Search Engine."""

from d2_vector_search.chunker import (
    ClauseAwareChunker,
    LegalChunk,
    compute_content_hash,
    normalize_text,
)
from d2_vector_search.embeddings import (
    DEFAULT_MODEL_NAME,
    EXPECTED_EMBEDDING_DIM,
    SentenceTransformerEmbeddingFunction,
)
from d2_vector_search.store import (
    DEFAULT_D2_COLLECTION_NAME,
    DEFAULT_D2_PERSIST_DIR,
    LegalVectorStore,
    SearchHit,
)

__all__ = [
    "ClauseAwareChunker",
    "DEFAULT_D2_COLLECTION_NAME",
    "DEFAULT_D2_PERSIST_DIR",
    "DEFAULT_MODEL_NAME",
    "EXPECTED_EMBEDDING_DIM",
    "LegalChunk",
    "LegalVectorStore",
    "SearchHit",
    "SentenceTransformerEmbeddingFunction",
    "compute_content_hash",
    "normalize_text",
]
