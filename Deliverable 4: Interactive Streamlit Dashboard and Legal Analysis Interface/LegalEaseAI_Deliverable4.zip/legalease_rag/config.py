"""Configuration loader for the LegalEase AI Grounded RAG module."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
DEFAULT_VERTEX_MODEL = "gemini-4-hydrogen"
DEFAULT_VERTEX_LOCATION = "global"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_CHROMA_PERSIST_DIR = "./chroma_db"
DEFAULT_CHROMA_COLLECTION_NAME = "legalease_documents"

SUPPORTED_PROVIDERS = ("gemini", "vertex")
SUPPORTED_EMBEDDING_PROVIDERS = ("auto", "gemini", "offline")


def _parse_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc


def _parse_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}.") from exc


@dataclass(frozen=True)
class RAGConfig:
    """Immutable configuration for LLM provider, embeddings, storage, and RAG."""

    provider: str = "gemini"
    gemini_api_key: Optional[str] = None
    gemini_model: str = DEFAULT_GEMINI_MODEL
    vertex_project: Optional[str] = None
    vertex_location: str = DEFAULT_VERTEX_LOCATION
    vertex_model: str = DEFAULT_VERTEX_MODEL
    embedding_provider: str = "auto"
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    chroma_persist_dir: str = DEFAULT_CHROMA_PERSIST_DIR
    chroma_collection_name: str = DEFAULT_CHROMA_COLLECTION_NAME
    temperature: float = 0.0
    max_output_tokens: int = 4096
    timeout_seconds: float = 60.0
    max_retries: int = 3
    retry_backoff_seconds: float = 1.0
    min_context_chars: int = 20

    @classmethod
    def from_env(cls, env_path: Optional[str | Path] = None) -> "RAGConfig":
        if env_path is not None:
            load_dotenv(dotenv_path=Path(env_path), override=False)
        else:
            load_dotenv(override=False)

        provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
        if provider not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Unsupported LLM_PROVIDER={provider!r}. "
                f"Choose one of: {', '.join(SUPPORTED_PROVIDERS)}."
            )

        emb_provider = os.getenv("EMBEDDING_PROVIDER", "auto").strip().lower()
        if emb_provider not in SUPPORTED_EMBEDDING_PROVIDERS:
            raise ValueError(
                f"Unsupported EMBEDDING_PROVIDER={emb_provider!r}. "
                f"Choose one of: {', '.join(SUPPORTED_EMBEDDING_PROVIDERS)}."
            )

        gemini_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None
        vertex_project = os.getenv("GOOGLE_CLOUD_PROJECT") or os.getenv("VERTEX_PROJECT_ID") or None
        vertex_location = os.getenv("GOOGLE_CLOUD_LOCATION") or DEFAULT_VERTEX_LOCATION

        return cls(
            provider=provider,
            gemini_api_key=gemini_api_key,
            gemini_model=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip(),
            vertex_project=vertex_project,
            vertex_location=vertex_location.strip(),
            vertex_model=os.getenv("VERTEX_MODEL", DEFAULT_VERTEX_MODEL).strip(),
            embedding_provider=emb_provider,
            embedding_model=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip(),
            chroma_persist_dir=os.getenv("CHROMA_PERSIST_DIR", DEFAULT_CHROMA_PERSIST_DIR).strip(),
            chroma_collection_name=os.getenv(
                "CHROMA_COLLECTION_NAME", DEFAULT_CHROMA_COLLECTION_NAME
            ).strip(),
            temperature=_parse_float("RAG_TEMPERATURE", 0.0),
            max_output_tokens=_parse_int("RAG_MAX_OUTPUT_TOKENS", 4096),
            timeout_seconds=_parse_float("RAG_TIMEOUT_SECONDS", 60.0),
            max_retries=_parse_int("RAG_MAX_RETRIES", 3),
            retry_backoff_seconds=_parse_float("RAG_RETRY_BACKOFF_SECONDS", 1.0),
            min_context_chars=_parse_int("RAG_MIN_CONTEXT_CHARS", 20),
        )

    @property
    def active_model(self) -> str:
        return self.vertex_model if self.provider == "vertex" else self.gemini_model

    def safe_summary(self) -> dict[str, object]:
        return {
            "provider": self.provider,
            "model": self.active_model,
            "gemini_api_key_set": bool(self.gemini_api_key),
            "vertex_project_set": bool(self.vertex_project),
            "vertex_location": self.vertex_location,
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "chroma_persist_dir": self.chroma_persist_dir,
            "chroma_collection_name": self.chroma_collection_name,
            "temperature": self.temperature,
            "max_retries": self.max_retries,
        }
