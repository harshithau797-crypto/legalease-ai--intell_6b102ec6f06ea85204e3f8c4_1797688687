"""Google Cloud Vertex AI provider using the official `google-genai` SDK.

Uses Gemini Enterprise Agent Platform (`enterprise=True`, the current SDK flag
for Vertex AI endpoints) with Application Default Credentials (ADC).
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from google import genai

from legalease_rag.config import RAGConfig
from legalease_rag.providers.base import (
    BaseLLMProvider,
    ConfigurationError,
    call_with_retries,
)


class VertexAIProvider(BaseLLMProvider):
    """Calls Google Cloud Vertex AI via `google.genai.Client(enterprise=True, ...)`."""

    provider_name = "vertex"

    def __init__(
        self,
        config: RAGConfig,
        *,
        client: Optional[Any] = None,
        sleep_fn: Optional[Callable[[float], Any]] = None,
    ) -> None:
        self.config = config
        self.model_name = config.vertex_model
        self._sleep_fn = sleep_fn

        if client is not None:
            self._client = client
        else:
            if not config.vertex_project:
                raise ConfigurationError(
                    "GOOGLE_CLOUD_PROJECT is not set. Set GOOGLE_CLOUD_PROJECT and "
                    "GOOGLE_CLOUD_LOCATION in .env when using LLM_PROVIDER=vertex."
                )
            self._client = genai.Client(
                enterprise=True,
                project=config.vertex_project,
                location=config.vertex_location,
                http_options={"timeout": int(config.timeout_seconds * 1000)},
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
