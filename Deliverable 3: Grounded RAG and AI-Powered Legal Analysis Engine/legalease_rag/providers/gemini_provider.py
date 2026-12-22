"""Gemini Developer API provider using the official `google-genai` SDK."""

from __future__ import annotations

from typing import Any, Callable, Optional

from google import genai

from legalease_rag.config import RAGConfig
from legalease_rag.providers.base import (
    BaseLLMProvider,
    ConfigurationError,
    call_with_retries,
)


class GeminiProvider(BaseLLMProvider):
    """Calls Gemini Developer API via `google.genai.Client(api_key=...)`."""

    provider_name = "gemini"

    def __init__(
        self,
        config: RAGConfig,
        *,
        client: Optional[Any] = None,
        sleep_fn: Optional[Callable[[float], Any]] = None,
    ) -> None:
        self.config = config
        self.model_name = config.gemini_model
        self._sleep_fn = sleep_fn

        if client is not None:
            self._client = client
        else:
            if not config.gemini_api_key:
                raise ConfigurationError(
                    "GEMINI_API_KEY is not set. Add GEMINI_API_KEY to your .env file "
                    "or switch LLM_PROVIDER=vertex."
                )
            self._client = genai.Client(
                api_key=config.gemini_api_key,
                http_options={"timeout": int(config.timeout_seconds * 1000), "retry_options": {"attempts": max(1, config.max_retries + 1)}},
            )

    def generate(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
    ) -> str:
        def _invoke() -> str:
            interaction = self._client.interactions.create(
                model=self.model_name,
                input=user_prompt,
                system_instruction=system_instruction,
                store=False,  # Keep legal document excerpts stateless / unstored.
                timeout=self.config.timeout_seconds,
                generation_config={
                    "temperature": temperature,
                    "max_output_tokens": max_output_tokens,
                },
            )
            return interaction.output_text or ""

        kwargs: dict[str, Any] = {
            "provider_name": self.provider_name,
            "max_retries": self.config.max_retries,
            "backoff_seconds": self.config.retry_backoff_seconds,
        }
        if self._sleep_fn is not None:
            kwargs["sleep_fn"] = self._sleep_fn
        return call_with_retries(_invoke, **kwargs)
