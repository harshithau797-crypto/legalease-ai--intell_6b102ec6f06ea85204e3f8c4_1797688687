"""Real local ChromaDB integration + 7-category risk analysis tests (no live LLM calls)."""

from __future__ import annotations

import json
import uuid

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from legalease_rag import (
    DEFAULT_LEGAL_RISK_CATEGORIES,
    BaseLLMProvider,
    ChromaRetriever,
    DocumentChunk,
    GroundedRAGEngine,
    RAGConfig,
)


class MockProvider(BaseLLMProvider):
    provider_name = "mock"
    model_name = "mock-gemini"

    def __init__(self, response_text: str) -> None:
        self.response_text = response_text
        self.calls: list[dict[str, object]] = []

    def generate(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
    ) -> str:
        self.calls.append({"system_instruction": system_instruction, "user_prompt": user_prompt})
        return self.response_text


class LocalKeywordEmbedding(EmbeddingFunction[Documents]):
    """Deterministic offline embedding function (avoids external model downloads)."""

    VOCAB = (
        "payment", "invoice", "fee", "rent",
        "terminate", "termination", "notice", "cancel",
        "liability", "indemnify", "indemnification", "damages",
        "confidential", "data", "privacy", "disclosure",
    )

    def __call__(self, input: Documents) -> Embeddings:
        vectors: Embeddings = []
        for text in input:
            lower = text.lower()
            vec = [float(lower.count(word)) for word in self.VOCAB]
            if not any(vec):
                vec[0] = 0.01
            vectors.append(vec)
        return vectors


def test_real_chromadb_insert_retrieve_citations_and_cleanup() -> None:
    client = chromadb.EphemeralClient()
    collection_name = f"legalease_test_{uuid.uuid4().hex[:8]}"
    collection = client.create_collection(
        name=collection_name,
        embedding_function=LocalKeywordEmbedding(),
    )

    try:
        collection.add(
            ids=["clause_pay_1", "clause_term_2", "clause_liab_3"],
            documents=[
                "Payment Clause: Client shall pay each invoice fee within 15 days of receipt.",
                "Termination Clause: Either party may terminate with 30 days written notice.",
                "Liability Clause: Vendor liability and indemnification for damages is capped at fees paid.",
            ],
            metadatas=[
                {"document_name": "MSA_2026.pdf", "page_number": 2, "clause_id": "3.1"},
                {"document_name": "MSA_2026.pdf", "page_number": 5, "clause_id": "7.2"},
                {"document_name": "MSA_2026.pdf", "page_number": 8, "clause_id": "10.4"},
            ],
        )

        retriever = ChromaRetriever(collection)
        results = retriever.retrieve("What is the termination notice period?", n_results=1)

        assert len(results) == 1
        top = results[0]
        assert top.chunk_id == "clause_term_2"
        assert "30 days written notice" in top.text
        assert top.document_name == "MSA_2026.pdf"
        assert top.page_number == 5
        assert top.clause_id == "7.2"

        payload = {
            "answer": "Either party may terminate with 30 days written notice.",
            "insufficient_context": False,
            "confidence": "high",
            "citations": [{"chunk_id": "clause_term_2", "quote": "30 days written notice"}],
        }
        engine = GroundedRAGEngine(
            config=RAGConfig(provider="gemini", gemini_api_key="test"),
            provider=MockProvider(json.dumps(payload)),
            retriever=retriever,
        )
        res = engine.answer_from_retriever("What is the termination notice period?", n_results=1)
        assert res.is_grounded is True
        assert res.citations[0].document_name == "MSA_2026.pdf"
        assert res.citations[0].page_number == 5
        assert res.citations[0].clause_id == "7.2"
        assert res.citations[0].verified is True
    finally:
        client.delete_collection(name=collection_name)

    remaining = [c.name for c in client.list_collections()]
    assert collection_name not in remaining


def test_default_seven_risk_categories_full_schema() -> None:
    assert len(DEFAULT_LEGAL_RISK_CATEGORIES) == 7
    chunk = DocumentChunk(
        chunk_id="msa_p8_c10",
        text="Vendor shall have unlimited liability for all indirect damages.",
        document_name="MSA_2026.pdf",
        page_number=8,
        clause_id="10.4",
    )
    payload = {
        "insufficient_context": False,
        "attention_points": [
            {
                "category": "Liability and Indemnification Risk",
                "severity": "high",
                "clause_text": "Vendor shall have unlimited liability for all indirect damages.",
                "simple_explanation": "The vendor could owe an uncapped amount for indirect losses.",
                "reason": "No liability cap is specified in the clause.",
                "suggested_action": "Request a liability cap tied to fees paid.",
                "citations": [{"chunk_id": "msa_p8_c10", "quote": "unlimited liability"}],
            }
        ],
    }
    mock = MockProvider(json.dumps(payload))
    engine = GroundedRAGEngine(config=RAGConfig(provider="gemini", gemini_api_key="test"), provider=mock)

    res = engine.classify_attention_points([chunk])
    assert res.insufficient_context is False
    assert res.is_grounded is True
    assert len(res.attention_points) == 1
    item = res.attention_points[0]
    assert item.category == "Liability and Indemnification Risk"
    assert item.severity == "High"
    assert item.clause_text == "Vendor shall have unlimited liability for all indirect damages."
    assert item.simple_explanation != ""
    assert item.reason != ""
    assert item.suggested_action != ""
    assert item.verified is True
    assert item.citations[0].document_name == "MSA_2026.pdf"
    assert item.citations[0].page_number == 8
    assert item.citations[0].clause_id == "10.4"
    # Verify all 7 default categories were passed in the prompt
    prompt_text = str(mock.calls[0]["user_prompt"])
    for cat in DEFAULT_LEGAL_RISK_CATEGORIES:
        assert cat in prompt_text
