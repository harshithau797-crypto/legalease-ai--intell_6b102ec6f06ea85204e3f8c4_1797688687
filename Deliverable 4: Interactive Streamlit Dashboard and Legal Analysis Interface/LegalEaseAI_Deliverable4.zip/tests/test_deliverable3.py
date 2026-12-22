"""Focused mocked unit tests for Deliverable 3 features (no live API calls)."""

from __future__ import annotations

import json

import pytest

from legalease_rag import (
    MISSING_RISK_CATEGORIES_WARNING,
    BaseLLMProvider,
    ChatMessage,
    ChromaRetriever,
    DocumentChunk,
    GroundedRAGEngine,
    RAGConfig,
    RAGTask,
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


class FakeCollection:
    def __init__(self) -> None:
        self.last_kwargs: dict[str, object] = {}

    def query(self, **kwargs):
        self.last_kwargs = kwargs
        return {
            "ids": [["c1", "c2"]],
            "documents": [[
                "Tenant shall pay rent by 2026-05-01.",
                "Landlord shall return the deposit within 30 days after lease end.",
            ]],
            "metadatas": [[
                {"document_name": "Lease.pdf", "page_number": 2, "clause_id": "3.1"},
                {"source": "Lease.pdf", "page": "5"},
            ]],
            "distances": [[0.25, 0.5]],
        }


@pytest.fixture
def sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id="c1",
            text="Tenant shall pay monthly rent on 2026-05-01 and maintain renter insurance.",
            document_name="Lease.pdf",
            page_number=2,
            clause_id="3.1",
        ),
        DocumentChunk(
            chunk_id="c2",
            text="Landlord shall return the security deposit by 2026-04-15 or within 30 days of move-out.",
            document_name="Lease.pdf",
            page_number=5,
            clause_id="9.2",
        ),
    ]


def test_chromadb_retriever_and_rag_integration() -> None:
    col = FakeCollection()
    retriever = ChromaRetriever(col)
    payload = {
        "answer": "Rent is due on 2026-05-01.",
        "insufficient_context": False,
        "confidence": "high",
        "citations": [{"chunk_id": "c1", "quote": "pay rent by 2026-05-01"}],
    }
    engine = GroundedRAGEngine(
        config=RAGConfig(provider="gemini", gemini_api_key="test"),
        provider=MockProvider(json.dumps(payload)),
        retriever=retriever,
    )

    res = engine.answer_from_retriever("When is rent due?", n_results=2, where={"document_name": "Lease.pdf"})
    assert col.last_kwargs["n_results"] == 2
    assert col.last_kwargs["where"] == {"document_name": "Lease.pdf"}
    assert res.is_grounded is True
    assert res.citations[0].chunk_id == "c1"
    assert res.citations[0].document_name == "Lease.pdf"
    assert res.citations[0].page_number == 2
    assert res.citations[0].clause_id == "3.1"


def test_conversational_qa_includes_history_and_citations(sample_chunks: list[DocumentChunk]) -> None:
    payload = {
        "answer": "It must be returned by 2026-04-15 or within 30 days of move-out.",
        "insufficient_context": False,
        "confidence": "high",
        "citations": [{"chunk_id": "c2", "quote": "return the security deposit"}],
    }
    mock = MockProvider(json.dumps(payload))
    engine = GroundedRAGEngine(config=RAGConfig(provider="gemini", gemini_api_key="test"), provider=mock)
    history = [
        ChatMessage(role="user", content="Who holds the security deposit?"),
        ChatMessage(role="assistant", content="The Landlord holds it."),
    ]

    res = engine.chat("When must it be returned?", sample_chunks, history)
    assert res.is_grounded is True
    assert res.citations[0].chunk_id == "c2"
    assert "<conversation_history>" in str(mock.calls[0]["user_prompt"])
    assert "Who holds the security deposit?" in str(mock.calls[0]["user_prompt"])


def test_extract_obligations_grouped_by_party(sample_chunks: list[DocumentChunk]) -> None:
    payload = {
        "insufficient_context": False,
        "obligations": [
            {
                "party": "Tenant",
                "description": "Pay monthly rent and maintain renter insurance.",
                "citations": [{"chunk_id": "c1", "quote": "pay monthly rent"}],
            },
            {
                "party": "Landlord",
                "description": "Return the security deposit.",
                "citations": [
                    {"chunk_id": "c2", "quote": "return the security deposit"},
                    {"chunk_id": "fake_99", "quote": "invented"},
                ],
            },
        ],
    }
    engine = GroundedRAGEngine(
        config=RAGConfig(provider="gemini", gemini_api_key="test"),
        provider=MockProvider(json.dumps(payload)),
    )

    res = engine.extract_obligations(sample_chunks)
    assert res.task == RAGTask.EXTRACT_OBLIGATIONS
    assert set(res.obligations_by_party.keys()) == {"Tenant", "Landlord"}
    assert res.obligations_by_party["Tenant"][0].verified is True
    assert len(res.obligations_by_party["Landlord"][0].citations) == 1
    assert len(res.obligations_by_party["Landlord"][0].unverified_citations) == 1


def test_extract_deadlines_sorted_chronologically(sample_chunks: list[DocumentChunk]) -> None:
    payload = {
        "insufficient_context": False,
        "deadlines": [
            {
                "event": "Rent payment due",
                "date_text": "2026-05-01",
                "iso_date": "2026-05-01",
                "citations": [{"chunk_id": "c1", "quote": "2026-05-01"}],
            },
            {
                "event": "Deposit return timeframe",
                "date_text": "within 30 days of move-out",
                "iso_date": None,
                "citations": [{"chunk_id": "c2", "quote": "within 30 days"}],
            },
            {
                "event": "Deposit return date",
                "date_text": "2026-04-15",
                "iso_date": "2026-04-15",
                "citations": [{"chunk_id": "c2", "quote": "2026-04-15"}],
            },
        ],
    }
    engine = GroundedRAGEngine(
        config=RAGConfig(provider="gemini", gemini_api_key="test"),
        provider=MockProvider(json.dumps(payload)),
    )

    res = engine.extract_deadlines(sample_chunks)
    assert [d.iso_date for d in res.deadlines] == ["2026-04-15", "2026-05-01", None]
    assert all(d.verified for d in res.deadlines)


def test_classify_attention_points_reports_missing_categories_gap(sample_chunks: list[DocumentChunk]) -> None:
    mock = MockProvider(response_text="should not be called")
    engine = GroundedRAGEngine(config=RAGConfig(provider="gemini", gemini_api_key="test"), provider=mock)

    res = engine.classify_attention_points(sample_chunks, categories=[])
    assert mock.calls == []
    assert res.insufficient_context is True
    assert res.attention_points == []
    assert MISSING_RISK_CATEGORIES_WARNING in res.warnings


def test_classify_attention_points_filters_unrecognized_categories(sample_chunks: list[DocumentChunk]) -> None:
    payload = {
        "insufficient_context": False,
        "attention_points": [
            {
                "category": "Payment Obligations",
                "summary": "Monthly rent deadline applies.",
                "severity": "medium",
                "citations": [{"chunk_id": "c1", "quote": "2026-05-01"}],
            },
            {
                "category": "Invented Category",
                "summary": "Should be ignored.",
                "severity": "high",
                "citations": [{"chunk_id": "c1", "quote": "rent"}],
            },
        ],
    }
    engine = GroundedRAGEngine(
        config=RAGConfig(provider="gemini", gemini_api_key="test"),
        provider=MockProvider(json.dumps(payload)),
    )

    res = engine.classify_attention_points(sample_chunks, categories=["Payment Obligations", "Termination"])
    assert len(res.attention_points) == 1
    assert res.attention_points[0].category == "Payment Obligations"
    assert res.attention_points[0].verified is True
    assert any("Invented Category" in w for w in res.warnings)
