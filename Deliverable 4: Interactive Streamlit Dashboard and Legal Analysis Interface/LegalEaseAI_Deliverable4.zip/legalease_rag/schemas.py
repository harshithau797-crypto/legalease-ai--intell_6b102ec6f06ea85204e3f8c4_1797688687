"""Shared input/output schemas for LegalEase AI Grounded RAG."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

DEFAULT_LEGAL_RISK_CATEGORIES: tuple[str, ...] = (
    "Payment and Financial Risk",
    "Termination and Cancellation Risk",
    "Liability and Indemnification Risk",
    "Intellectual Property Risk",
    "Confidentiality and Data Privacy Risk",
    "Compliance and Regulatory Risk",
    "Dispute Resolution and Jurisdiction Risk",
)


class RAGTask(str, Enum):
    QA = "qa"
    EXPLAIN_CLAUSE = "explain_clause"
    SUMMARIZE = "summarize"
    EXTRACT_OBLIGATIONS = "extract_obligations"
    EXTRACT_DEADLINES = "extract_deadlines"
    CLASSIFY_RISKS = "classify_risks"


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"] = Field(..., description="Speaker role.")
    content: str = Field(..., min_length=1, description="Message text.")


class DocumentChunk(BaseModel):
    chunk_id: str = Field(..., min_length=1)
    text: str = Field(...)
    document_name: Optional[str] = Field(default=None)
    page_number: Optional[int] = Field(default=None, ge=1)
    clause_id: Optional[str] = Field(default=None)
    score: Optional[float] = Field(default=None)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def display_document_name(self) -> str:
        return self.document_name.strip() if self.document_name else "Unknown document"

    @property
    def display_page_number(self) -> str:
        return str(self.page_number) if self.page_number is not None else "N/A"

    @property
    def display_clause_id(self) -> str:
        return self.clause_id.strip() if self.clause_id else "N/A"


class Citation(BaseModel):
    chunk_id: str = Field(...)
    document_name: str = Field(default="Unknown document")
    page_number: Optional[int] = Field(default=None)
    clause_id: Optional[str] = Field(default=None)
    quote: Optional[str] = Field(default=None)
    verified: bool = Field(default=False)

    def format_short(self) -> str:
        page = f"p. {self.page_number}" if self.page_number is not None else "p. N/A"
        clause = f"Clause {self.clause_id}" if self.clause_id else "Clause N/A"
        return f"[{self.document_name} | {page} | {clause} | {self.chunk_id}]"


class RAGRequest(BaseModel):
    question: str = Field(..., min_length=1)
    chunks: list[DocumentChunk] = Field(default_factory=list)
    task: RAGTask = Field(default=RAGTask.QA)
    conversation_history: list[ChatMessage] = Field(default_factory=list)
    extra_instructions: Optional[str] = Field(default=None)


class RAGResponse(BaseModel):
    answer: str = Field(...)
    task: RAGTask = Field(default=RAGTask.QA)
    citations: list[Citation] = Field(default_factory=list)
    unverified_citations: list[Citation] = Field(default_factory=list)
    is_grounded: bool = Field(default=False)
    insufficient_context: bool = Field(default=False)
    confidence: str = Field(default="low")
    provider: str = Field(default="unknown")
    model: str = Field(default="unknown")
    warnings: list[str] = Field(default_factory=list)
    error: Optional[str] = Field(default=None)


class ObligationItem(BaseModel):
    party: str
    description: str
    citations: list[Citation] = Field(default_factory=list)
    unverified_citations: list[Citation] = Field(default_factory=list)
    verified: bool = Field(default=False)


class DeadlineItem(BaseModel):
    event: str
    date_text: str
    iso_date: Optional[str] = Field(default=None)
    citations: list[Citation] = Field(default_factory=list)
    unverified_citations: list[Citation] = Field(default_factory=list)
    verified: bool = Field(default=False)


class RiskAttentionItem(BaseModel):
    category: str
    severity: Literal["Low", "Medium", "High"] = Field(default="Medium")
    clause_text: str = Field(default="")
    simple_explanation: str = Field(default="")
    reason: str = Field(default="")
    suggested_action: str = Field(default="")
    summary: str = Field(default="")
    citations: list[Citation] = Field(default_factory=list)
    unverified_citations: list[Citation] = Field(default_factory=list)
    verified: bool = Field(default=False)


class LegalAnalysisResponse(BaseModel):
    task: RAGTask
    obligations_by_party: dict[str, list[ObligationItem]] = Field(default_factory=dict)
    deadlines: list[DeadlineItem] = Field(default_factory=list)
    attention_points: list[RiskAttentionItem] = Field(default_factory=list)
    insufficient_context: bool = Field(default=False)
    is_grounded: bool = Field(default=False)
    provider: str = Field(default="unknown")
    model: str = Field(default="unknown")
    warnings: list[str] = Field(default_factory=list)
    error: Optional[str] = Field(default=None)
