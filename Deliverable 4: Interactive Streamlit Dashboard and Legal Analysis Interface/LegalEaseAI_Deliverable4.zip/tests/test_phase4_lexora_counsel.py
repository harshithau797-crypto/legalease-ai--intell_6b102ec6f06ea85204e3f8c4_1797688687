"""Phase 4 mocked tests for Counsel Clarification Questions and Lexora AI flow."""

from __future__ import annotations

import json

from d4_analysis import generate_counsel_questions
from legalease_rag import (
    BaseLLMProvider,
    DocumentChunk,
    GroundedRAGEngine,
    LegalAnalysisResponse,
    RAGConfig,
    RAGTask,
    RateLimitError,
    RiskAttentionItem,
)


class MockProvider(BaseLLMProvider):
    provider_name = "mock"
    model_name = "mock-gemini"

    def __init__(self, responses: list[str] | None = None, exc: Exception | None = None) -> None:
        self.responses = list(responses or [])
        self.exc = exc
        self.calls = 0

    def generate(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
    ) -> str:
        self.calls += 1
        if self.exc is not None:
            raise self.exc
        idx = min(self.calls - 1, len(self.responses) - 1)
        return self.responses[idx]


def _chunk() -> DocumentChunk:
    return DocumentChunk(
        chunk_id="nda_p2_c9",
        text="Section 9.1 Data Protection. Personal data processing shall comply with Schedule C (DPA).",
        document_name="MSA.pdf",
        page_number=2,
        clause_id="9.1",
    )


def test_generate_counsel_questions_grounded_and_strips_fake_citations() -> None:
    payload = json.dumps({
        "insufficient_context": False,
        "questions": [
            {
                "question": "Where is Schedule C (DPA)?",
                "rationale": "Section 9.1 references Schedule C, which is not provided in the excerpt.",
                "priority": "blocking",
                "clause_ref": "§ 9.1",
                "citations": [
                    {"chunk_id": "nda_p2_c9", "quote": "comply with Schedule C (DPA)"},
                    {"chunk_id": "fake_id_999", "quote": "invented"},
                ],
            }
        ],
    })
    provider = MockProvider([payload])
    engine = GroundedRAGEngine(config=RAGConfig(provider="gemini", gemini_api_key="test"), provider=provider)
    risks = LegalAnalysisResponse(
        task=RAGTask.CLASSIFY_RISKS,
        attention_points=[
            RiskAttentionItem(category="Confidentiality and Data Privacy Risk", severity="High", reason="Missing DPA")
        ],
    )

    res = generate_counsel_questions(engine, [_chunk()], existing_risks=risks)
    assert res.error is None
    assert res.is_grounded is True
    assert res.insufficient_context is False
    assert len(res.questions) == 1
    q = res.questions[0]
    assert q.question_id == "Q-01"
    assert q.priority == "Blocking"
    assert q.verified is True
    assert len(q.citations) == 1
    assert q.citations[0].document_name == "MSA.pdf"
    assert q.citations[0].page_number == 2
    assert len(q.unverified_citations) == 1


def test_generate_counsel_questions_empty_chunks_short_circuits() -> None:
    provider = MockProvider(["should not run"])
    engine = GroundedRAGEngine(config=RAGConfig(provider="gemini", gemini_api_key="test"), provider=provider)
    res = generate_counsel_questions(engine, [])
    assert provider.calls == 0
    assert res.insufficient_context is True
    assert res.questions == []


def test_generate_counsel_questions_handles_api_error_gracefully() -> None:
    provider = MockProvider(exc=RateLimitError("Rate limit (429)", status_code=429))
    engine = GroundedRAGEngine(config=RAGConfig(provider="gemini", gemini_api_key="test"), provider=provider)
    res = generate_counsel_questions(engine, [_chunk()])
    assert res.error is not None
    assert "temporarily unavailable" in res.error.lower()
    assert res.questions == []


def test_generate_counsel_questions_retries_truncated_json() -> None:
    truncated = '{"insufficient_context": false, "questions": [{"question":'
    valid = json.dumps({
        "insufficient_context": False,
        "questions": [
            {
                "question": "Clarify DPA schedule attachment?",
                "rationale": "Referenced in § 9.1.",
                "priority": "high",
                "clause_ref": "9.1",
                "citations": [{"chunk_id": "nda_p2_c9", "quote": "Schedule C (DPA)"}],
            }
        ],
    })
    provider = MockProvider([truncated, valid])
    engine = GroundedRAGEngine(config=RAGConfig(provider="gemini", gemini_api_key="test"), provider=provider)
    res = generate_counsel_questions(engine, [_chunk()])
    assert provider.calls == 2
    assert res.error is None
    assert res.questions[0].priority == "High Priority"
