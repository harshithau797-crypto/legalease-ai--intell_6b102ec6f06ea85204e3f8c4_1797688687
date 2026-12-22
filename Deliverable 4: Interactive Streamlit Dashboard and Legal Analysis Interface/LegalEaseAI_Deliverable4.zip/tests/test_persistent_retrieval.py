"""Tests for configurable embeddings and persistent ChromaDB storage (no live API calls)."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from legalease_rag import (
    BaseLLMProvider,
    ChromaRetriever,
    DocumentChunk,
    GeminiEmbeddingFunction,
    GroundedRAGEngine,
    LocalOfflineEmbeddingFunction,
    RAGConfig,
    get_embedding_function,
)


class MockProvider(BaseLLMProvider):
    provider_name = "mock"
    model_name = "mock-gemini"

    def __init__(self, response_text: str) -> None:
        self.response_text = response_text

    def generate(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
    ) -> str:
        return self.response_text


def test_gemini_embedding_function_uses_embed_content() -> None:
    calls: list[dict[str, object]] = []

    class FakeModels:
        def embed_content(self, *, model: str, contents: list[str]):
            calls.append({"model": model, "contents": contents})
            return SimpleNamespace(
                embeddings=[
                    SimpleNamespace(values=[0.1, 0.2, 0.3]),
                    SimpleNamespace(values=[0.4, 0.5, 0.6]),
                ]
            )

    ef = GeminiEmbeddingFunction(
        model="gemini-embedding-001",
        client=SimpleNamespace(models=FakeModels()),
    )
    vectors = ef(["termination notice", "payment terms"])

    assert calls == [{"model": "gemini-embedding-001", "contents": ["termination notice", "payment terms"]}]
    assert [[round(float(x), 4) for x in v] for v in vectors] == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]


def test_embedding_provider_selection_from_config() -> None:
    offline_cfg = RAGConfig(embedding_provider="offline", gemini_api_key="test-key")
    assert isinstance(get_embedding_function(offline_cfg), LocalOfflineEmbeddingFunction)

    auto_no_key = RAGConfig(embedding_provider="auto", gemini_api_key=None, vertex_project=None)
    assert isinstance(get_embedding_function(auto_no_key), LocalOfflineEmbeddingFunction)

    auto_with_key = RAGConfig(embedding_provider="auto", gemini_api_key="dummy-key")
    assert isinstance(get_embedding_function(auto_with_key), GeminiEmbeddingFunction)

    gemini_missing_key = RAGConfig(embedding_provider="gemini", gemini_api_key=None)
    with pytest.raises(ValueError):
        get_embedding_function(gemini_missing_key)


def test_persistent_chromadb_survives_restart_and_preserves_citations(tmp_path: Path) -> None:
    persist_dir = tmp_path / "chroma_store"
    collection_name = "legalease_persist_test"
    ef = LocalOfflineEmbeddingFunction(dimension=128)

    chunks = [
        DocumentChunk(
            chunk_id="msa_p2_c3",
            text="Payment Terms: Customer shall pay all invoices within fifteen (15) days of receipt.",
            document_name="MSA_2026.pdf",
            page_number=2,
            clause_id="3.1",
            metadata={"category": "payment", "nested": {"ignored": True}},
        ),
        DocumentChunk(
            chunk_id="msa_p5_c7",
            text="Termination Notice: Either party may terminate this Agreement upon thirty (30) days written notice.",
            document_name="MSA_2026.pdf",
            page_number=5,
            clause_id="7.2",
        ),
        DocumentChunk(
            chunk_id="msa_p9_c11",
            text="Confidentiality: Receiving Party shall protect confidential data for three (3) years.",
            document_name="MSA_2026.pdf",
            page_number=9,
            clause_id="11.1",
        ),
    ]

    # Session 1: Create persistent store, ingest chunks, verify count, then close/drop handle.
    writer = ChromaRetriever.from_persistent_path(
        persist_dir,
        collection_name,
        embedding_function=ef,
    )
    inserted = writer.add_chunks(chunks)
    assert inserted == 3
    assert writer.count() == 3
    del writer
    gc.collect()

    # Session 2: Re-open from disk (simulates process restart).
    reader = ChromaRetriever.from_persistent_path(
        persist_dir,
        collection_name,
        embedding_function=ef,
        create_if_missing=False,
    )
    assert reader.count() == 3

    retrieved = reader.retrieve("termination written notice", n_results=1)
    assert len(retrieved) == 1
    top = retrieved[0]
    assert top.chunk_id == "msa_p5_c7"
    assert top.document_name == "MSA_2026.pdf"
    assert top.page_number == 5
    assert top.clause_id == "7.2"
    assert "thirty (30) days written notice" in top.text

    # Pass through GroundedRAGEngine with mocked LLM to verify end-to-end citation accuracy.
    payload = {
        "answer": "Either party may terminate with 30 days written notice.",
        "insufficient_context": False,
        "confidence": "high",
        "citations": [{"chunk_id": "msa_p5_c7", "quote": "thirty (30) days written notice"}],
    }
    engine = GroundedRAGEngine(
        config=RAGConfig(provider="gemini", gemini_api_key="test"),
        provider=MockProvider(json.dumps(payload)),
        retriever=reader,
    )
    res = engine.answer_from_retriever("termination written notice", n_results=1)
    assert res.is_grounded is True
    assert len(res.citations) == 1
    assert res.citations[0].document_name == "MSA_2026.pdf"
    assert res.citations[0].page_number == 5
    assert res.citations[0].clause_id == "7.2"
    assert res.citations[0].verified is True
