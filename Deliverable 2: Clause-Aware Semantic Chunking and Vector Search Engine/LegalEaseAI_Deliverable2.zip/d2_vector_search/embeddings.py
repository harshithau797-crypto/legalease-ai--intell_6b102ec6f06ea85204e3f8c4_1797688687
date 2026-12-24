"""384-dimensional dense embeddings using Sentence-Transformers all-MiniLM-L6-v2."""

from __future__ import annotations

from typing import Any, Optional

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EXPECTED_EMBEDDING_DIM = 384


class SentenceTransformerEmbeddingFunction(EmbeddingFunction[Documents]):
    """ChromaDB-compatible 384-dim dense embedding function (all-MiniLM-L6-v2).

    Loads the model lazily on first call and supports injecting a custom
    encoder object for fast offline unit tests.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        *,
        normalize_embeddings: bool = True,
        model: Optional[Any] = None,
    ) -> None:
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        self._model = model

    @staticmethod
    def name() -> str:
        return "legalease_d2_sentence_transformer"

    def get_config(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "normalize_embeddings": self.normalize_embeddings,
        }

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "SentenceTransformerEmbeddingFunction":
        return SentenceTransformerEmbeddingFunction(
            model_name=str(config.get("model_name", DEFAULT_MODEL_NAME)),
            normalize_embeddings=bool(config.get("normalize_embeddings", True)),
        )

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def __call__(self, input: Documents) -> Embeddings:
        if not input:
            return []
        model = self._get_model()
        vectors = model.encode(
            list(input),
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        result = [[float(x) for x in row] for row in vectors]
        if result and len(result[0]) != EXPECTED_EMBEDDING_DIM and self.model_name == DEFAULT_MODEL_NAME:
            raise ValueError(
                f"Expected {EXPECTED_EMBEDDING_DIM}-dim embeddings from {self.model_name}, "
                f"got {len(result[0])}."
            )
        return result
