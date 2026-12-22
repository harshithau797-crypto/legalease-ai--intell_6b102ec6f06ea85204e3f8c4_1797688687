"""Abstract base interface and shared exceptions for LLM providers."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Optional, TypeVar

T = TypeVar("T")


class LLMProviderError(Exception):
    """Base exception for all LLM provider failures."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ConfigurationError(LLMProviderError):
    """Raised when required provider credentials or settings are missing."""


class AuthenticationError(LLMProviderError):
    """Raised when API key or Google Cloud credentials are invalid/unauthorized."""


class RateLimitError(LLMProviderError):
    """Raised when the provider returns HTTP 429 / quota exhausted."""


class BaseLLMProvider(ABC):
    """Minimal provider contract used by `GroundedRAGEngine`."""

    provider_name: str = "base"
    model_name: str = "unknown"

    @abstractmethod
    def generate(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
    ) -> str:
        """Send a grounded prompt to the LLM and return the raw text response."""


def _extract_status_code(exc: Exception) -> Optional[int]:
    """Best-effort extraction of HTTP status code from SDK exceptions."""
    for attr in ("code", "status_code", "http_status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    return None


def _classify_error(exc: Exception, provider_name: str) -> LLMProviderError:
    """Convert raw SDK/network exceptions into clear LegalEase exceptions."""
    if isinstance(exc, LLMProviderError):
        return exc

    status_code = _extract_status_code(exc)
    msg = str(exc) or exc.__class__.__name__
    lower = msg.lower()

    if status_code == 429 or "rate limit" in lower or "resource_exhausted" in lower or "quota" in lower:
        return RateLimitError(
            f"[{provider_name}] Rate limit or quota exceeded (HTTP 429). Please retry shortly. Details: {msg}",
            status_code=429,
        )
    if status_code in (401, 403) or "api key not valid" in lower or "permission denied" in lower or "unauthenticated" in lower:
        return AuthenticationError(
            f"[{provider_name}] Authentication failed (HTTP {status_code or 'auth'}). Check your credentials in .env.",
            status_code=status_code,
        )
    return LLMProviderError(f"[{provider_name}] API call failed: {msg}", status_code=status_code)


def _is_retryable(exc: Exception) -> bool:
    """Return True for rate limits (429) and transient server/timeout errors."""
    status_code = _extract_status_code(exc)
    if status_code in (408, 429, 500, 502, 503, 504):
        return True
    lower = str(exc).lower()
    return any(
        token in lower
        for token in (
            "rate limit",
            "resource_exhausted",
            "temporarily unavailable",
            "deadline exceeded",
            "timed out",
            "timeout",
            "connection reset",
        )
    )


def call_with_retries(
    func: Callable[[], T],
    *,
    provider_name: str,
    max_retries: int = 3,
    backoff_seconds: float = 1.0,
    sleep_fn: Callable[[float], Any] = time.sleep,
) -> T:
    """Execute an API call with exponential backoff on retryable errors."""
    attempts = max(1, max_retries + 1)
    last_exc: Optional[Exception] = None

    for attempt in range(1, attempts + 1):
        try:
            return func()
        except Exception as exc:
            last_exc = exc
            if isinstance(exc, (ConfigurationError, AuthenticationError)):
                raise
            if not _is_retryable(exc) or attempt == attempts:
                raise _classify_error(exc, provider_name) from exc
            delay = backoff_seconds * (2 ** (attempt - 1))
            sleep_fn(delay)

    assert last_exc is not None
    raise _classify_error(last_exc, provider_name) from last_exc
