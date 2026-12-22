"""Grounded RAG Engine for LegalEase AI."""

from __future__ import annotations

from datetime import date
from typing import Any, Optional

from legalease_rag.config import RAGConfig
from legalease_rag.prompts import (
    NOT_FOUND_MESSAGE,
    build_grounded_user_prompt,
    get_system_prompt,
)
from legalease_rag.providers.base import BaseLLMProvider, LLMProviderError
from legalease_rag.providers.factory import get_provider
from legalease_rag.retriever import ChromaRetriever
from legalease_rag.schemas import (
    DEFAULT_LEGAL_RISK_CATEGORIES,
    ChatMessage,
    DeadlineItem,
    DocumentChunk,
    LegalAnalysisResponse,
    ObligationItem,
    RAGRequest,
    RAGResponse,
    RAGTask,
    RiskAttentionItem,
)
from legalease_rag.validators import (
    has_sufficient_context,
    parse_llm_json,
    validate_citations,
)

MISSING_RISK_CATEGORIES_WARNING = (
    "Official seven legal risk categories are not defined in this repository. "
    "Pass an explicit `categories` list to classify attention points."
)


def _deadline_sort_key(item: DeadlineItem, index: int) -> tuple[int, str, int]:
    if item.iso_date:
        try:
            return (0, date.fromisoformat(item.iso_date.strip()).isoformat(), index)
        except ValueError:
            pass
    return (1, "9999-12-31", index)


class GroundedRAGEngine:
    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        provider: Optional[BaseLLMProvider] = None,
        retriever: Optional[ChromaRetriever] = None,
    ) -> None:
        self.config = config or RAGConfig.from_env()
        self.provider = provider or get_provider(self.config)
        self.retriever = retriever

    def run(self, request: RAGRequest) -> RAGResponse:
        provider_name = self.provider.provider_name
        model_name = self.provider.model_name

        if not has_sufficient_context(request.chunks, self.config.min_context_chars):
            return RAGResponse(
                answer=NOT_FOUND_MESSAGE,
                task=request.task,
                is_grounded=True,
                insufficient_context=True,
                confidence="low",
                provider=provider_name,
                model=model_name,
                warnings=["Insufficient context provided; skipped LLM generation."],
            )

        try:
            raw_output = self.provider.generate(
                system_instruction=get_system_prompt(request.task),
                user_prompt=build_grounded_user_prompt(
                    question=request.question,
                    chunks=request.chunks,
                    task=request.task,
                    extra_instructions=request.extra_instructions,
                    conversation_history=request.conversation_history,
                ),
                temperature=self.config.temperature,
                max_output_tokens=self.config.max_output_tokens,
            )
        except LLMProviderError as exc:
            return RAGResponse(
                answer="Unable to generate an answer right now due to an LLM service error.",
                task=request.task,
                is_grounded=False,
                insufficient_context=False,
                confidence="low",
                provider=provider_name,
                model=model_name,
                error=str(exc),
            )

        try:
            payload = parse_llm_json(raw_output)
        except ValueError as exc:
            return RAGResponse(
                answer="The model returned an invalid response format and could not be safely verified.",
                task=request.task,
                is_grounded=False,
                insufficient_context=False,
                confidence="low",
                provider=provider_name,
                model=model_name,
                warnings=[str(exc)],
                error="The model response could not be verified safely. Please try again.",
            )

        answer = str(payload.get("answer") or "").strip()
        insufficient = bool(payload.get("insufficient_context", False))
        confidence = str(payload.get("confidence") or "low").strip().lower()
        if confidence not in ("high", "medium", "low"):
            confidence = "low"

        verified_citations, unverified_citations, warnings = validate_citations(
            payload.get("citations"), request.chunks
        )

        if insufficient or not answer:
            if not answer and not insufficient:
                warnings.append("Model returned an empty answer; treated as insufficient context.")
            return RAGResponse(
                answer=answer or NOT_FOUND_MESSAGE,
                task=request.task,
                citations=[],
                unverified_citations=unverified_citations,
                is_grounded=True,
                insufficient_context=True,
                confidence="low",
                provider=provider_name,
                model=model_name,
                warnings=warnings,
            )

        is_grounded = len(verified_citations) > 0
        if not is_grounded:
            warnings.append("No valid citations matched the supplied chunks; answer marked ungrounded.")
            confidence = "low"

        return RAGResponse(
            answer=answer,
            task=request.task,
            citations=verified_citations,
            unverified_citations=unverified_citations,
            is_grounded=is_grounded,
            insufficient_context=False,
            confidence=confidence,
            provider=provider_name,
            model=model_name,
            warnings=warnings,
        )

    def _run_extraction(
        self, task: RAGTask, question: str, chunks: list[DocumentChunk]
    ) -> tuple[Optional[dict[str, Any]], Optional[LegalAnalysisResponse]]:
        p, m = self.provider.provider_name, self.provider.model_name
        if not has_sufficient_context(chunks, self.config.min_context_chars):
            return None, LegalAnalysisResponse(
                task=task,
                insufficient_context=True,
                is_grounded=True,
                provider=p,
                model=m,
                warnings=["Insufficient context provided; skipped LLM generation."],
            )
        max_tokens = max(self.config.max_output_tokens, 4096)
        base_prompt = build_grounded_user_prompt(question=question, chunks=chunks, task=task)
        last_parse_msg = ""
        for attempt in range(2):  # 1 bounded retry for malformed/truncated JSON
            prompt = base_prompt
            if attempt > 0:
                prompt += (
                    "\n\nIMPORTANT: Your previous response was incomplete or invalid JSON. "
                    "Return ONLY one complete, valid JSON object with concise values."
                )
            try:
                raw = self.provider.generate(
                    system_instruction=get_system_prompt(task),
                    user_prompt=prompt,
                    temperature=self.config.temperature,
                    max_output_tokens=max_tokens,
                )
            except LLMProviderError:
                return None, LegalAnalysisResponse(
                    task=task,
                    is_grounded=False,
                    provider=p,
                    model=m,
                    error="The AI service is temporarily unavailable. Please try again shortly.",
                )
            try:
                return parse_llm_json(raw), None
            except ValueError as exc:
                last_parse_msg = str(exc)
        return None, LegalAnalysisResponse(
            task=task,
            is_grounded=False,
            provider=p,
            model=m,
            warnings=[last_parse_msg] if last_parse_msg else [],
            error="Could not produce a complete analysis response. Please try again with fewer chunks or a single document.",
        )

    def answer_question(
        self,
        question: str,
        chunks: list[DocumentChunk],
        *,
        conversation_history: Optional[list[ChatMessage]] = None,
        extra_instructions: Optional[str] = None,
    ) -> RAGResponse:
        return self.run(
            RAGRequest(
                question=question,
                chunks=chunks,
                task=RAGTask.QA,
                conversation_history=conversation_history or [],
                extra_instructions=extra_instructions,
            )
        )

    def chat(
        self,
        question: str,
        chunks: list[DocumentChunk],
        conversation_history: list[ChatMessage],
        *,
        extra_instructions: Optional[str] = None,
    ) -> RAGResponse:
        return self.answer_question(
            question, chunks, conversation_history=conversation_history, extra_instructions=extra_instructions
        )

    def answer_from_retriever(
        self,
        question: str,
        *,
        n_results: int = 5,
        where: Optional[dict[str, Any]] = None,
        conversation_history: Optional[list[ChatMessage]] = None,
        extra_instructions: Optional[str] = None,
    ) -> RAGResponse:
        if self.retriever is None:
            return RAGResponse(
                answer="No ChromaDB retriever is configured on this engine.",
                task=RAGTask.QA,
                provider=self.provider.provider_name,
                model=self.provider.model_name,
                error="ChromaRetriever is not configured.",
            )
        chunks = self.retriever.retrieve(question, n_results=n_results, where=where)
        return self.answer_question(
            question, chunks, conversation_history=conversation_history, extra_instructions=extra_instructions
        )

    def explain_clause(
        self, clause_query: str, chunks: list[DocumentChunk], *, extra_instructions: Optional[str] = None
    ) -> RAGResponse:
        return self.run(
            RAGRequest(question=clause_query, chunks=chunks, task=RAGTask.EXPLAIN_CLAUSE, extra_instructions=extra_instructions)
        )

    def summarize_document(
        self,
        chunks: list[DocumentChunk],
        *,
        focus: str = "Provide a concise summary of the key terms and obligations.",
        extra_instructions: Optional[str] = None,
    ) -> RAGResponse:
        return self.run(
            RAGRequest(question=focus, chunks=chunks, task=RAGTask.SUMMARIZE, extra_instructions=extra_instructions)
        )

    def extract_obligations(self, chunks: list[DocumentChunk]) -> LegalAnalysisResponse:
        payload, early = self._run_extraction(
            RAGTask.EXTRACT_OBLIGATIONS, "Extract all contractual obligations grouped by responsible party.", chunks
        )
        if early is not None:
            return early
        assert payload is not None
        grouped: dict[str, list[ObligationItem]] = {}
        warnings: list[str] = []
        raw_items = payload.get("obligations")
        if isinstance(raw_items, list):
            for entry in raw_items:
                if not isinstance(entry, dict):
                    continue
                party = str(entry.get("party") or "Unspecified party").strip()
                desc = str(entry.get("description") or "").strip()
                if not desc:
                    continue
                v, u, w = validate_citations(entry.get("citations"), chunks)
                warnings.extend(w)
                grouped.setdefault(party, []).append(
                    ObligationItem(party=party, description=desc, citations=v, unverified_citations=u, verified=bool(v))
                )
        insufficient = bool(payload.get("insufficient_context", False)) or not grouped
        return LegalAnalysisResponse(
            task=RAGTask.EXTRACT_OBLIGATIONS,
            obligations_by_party=grouped,
            insufficient_context=insufficient,
            is_grounded=any(i.verified for items in grouped.values() for i in items) or insufficient,
            provider=self.provider.provider_name,
            model=self.provider.model_name,
            warnings=warnings,
        )

    def extract_deadlines(self, chunks: list[DocumentChunk]) -> LegalAnalysisResponse:
        payload, early = self._run_extraction(
            RAGTask.EXTRACT_DEADLINES, "Extract all explicitly stated deadlines, notice periods, and dates.", chunks
        )
        if early is not None:
            return early
        assert payload is not None
        items: list[DeadlineItem] = []
        warnings: list[str] = []
        raw_items = payload.get("deadlines")
        if isinstance(raw_items, list):
            for entry in raw_items:
                if not isinstance(entry, dict):
                    continue
                event = str(entry.get("event") or "").strip()
                date_text = str(entry.get("date_text") or "").strip()
                if not event or not date_text:
                    continue
                iso_date: Optional[str] = None
                iso_raw = entry.get("iso_date")
                if isinstance(iso_raw, str) and iso_raw.strip():
                    try:
                        date.fromisoformat(iso_raw.strip())
                        iso_date = iso_raw.strip()
                    except ValueError:
                        warnings.append(f"Ignored invalid iso_date={iso_raw.strip()!r}.")
                v, u, w = validate_citations(entry.get("citations"), chunks)
                warnings.extend(w)
                items.append(
                    DeadlineItem(event=event, date_text=date_text, iso_date=iso_date, citations=v, unverified_citations=u, verified=bool(v))
                )
        sorted_items = [pair[1] for pair in sorted(enumerate(items), key=lambda p: _deadline_sort_key(p[1], p[0]))]
        insufficient = bool(payload.get("insufficient_context", False)) or not sorted_items
        return LegalAnalysisResponse(
            task=RAGTask.EXTRACT_DEADLINES,
            deadlines=sorted_items,
            insufficient_context=insufficient,
            is_grounded=any(i.verified for i in sorted_items) or insufficient,
            provider=self.provider.provider_name,
            model=self.provider.model_name,
            warnings=warnings,
        )

    def classify_attention_points(
        self, chunks: list[DocumentChunk], *, categories: Optional[list[str]] = None
    ) -> LegalAnalysisResponse:
        source_cats = list(DEFAULT_LEGAL_RISK_CATEGORIES) if categories is None else categories
        cleaned = [c.strip() for c in source_cats if c and c.strip()]
        if not cleaned:
            return LegalAnalysisResponse(
                task=RAGTask.CLASSIFY_RISKS,
                insufficient_context=True,
                is_grounded=True,
                provider=self.provider.provider_name,
                model=self.provider.model_name,
                warnings=[MISSING_RISK_CATEGORIES_WARNING],
            )
        allowed = {c.lower(): c for c in cleaned}
        sev_map = {"low": "Low", "medium": "Medium", "high": "High"}
        q = "Classify risks using ONLY these categories:\n" + "\n".join(f"- {c}" for c in cleaned)
        payload, early = self._run_extraction(RAGTask.CLASSIFY_RISKS, q, chunks)
        if early is not None:
            return early
        assert payload is not None
        points: list[RiskAttentionItem] = []
        warnings: list[str] = []
        raw_items = payload.get("attention_points")
        if isinstance(raw_items, list):
            for entry in raw_items:
                if not isinstance(entry, dict):
                    continue
                cat = allowed.get(str(entry.get("category") or "").strip().lower())
                if not cat:
                    warnings.append(f"Skipped unrecognized category={entry.get('category')!r}.")
                    continue
                clause_text = str(entry.get("clause_text") or "").strip()
                explanation = str(entry.get("simple_explanation") or "").strip()
                reason = str(entry.get("reason") or "").strip()
                action = str(entry.get("suggested_action") or "").strip()
                summary = str(entry.get("summary") or explanation or reason).strip()
                if not (summary or clause_text or explanation or reason):
                    continue
                sev = sev_map.get(str(entry.get("severity") or "medium").strip().lower(), "Medium")
                v, u, w = validate_citations(entry.get("citations"), chunks)
                warnings.extend(w)
                points.append(
                    RiskAttentionItem(
                        category=cat,
                        severity=sev,  # type: ignore[arg-type]
                        clause_text=clause_text,
                        simple_explanation=explanation,
                        reason=reason,
                        suggested_action=action,
                        summary=summary,
                        citations=v,
                        unverified_citations=u,
                        verified=bool(v),
                    )
                )
        insufficient = bool(payload.get("insufficient_context", False)) or not points
        return LegalAnalysisResponse(
            task=RAGTask.CLASSIFY_RISKS,
            attention_points=points,
            insufficient_context=insufficient,
            is_grounded=any(p.verified for p in points) or insufficient,
            provider=self.provider.provider_name,
            model=self.provider.model_name,
            warnings=warnings,
        )
