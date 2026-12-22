"""Hallucination prevention and citation validation utilities."""

from __future__ import annotations

import json
import re
from typing import Any

from legalease_rag.schemas import Citation, DocumentChunk

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)
_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")


class JSONTruncatedError(ValueError):
    """Raised when the model response appears cut off before closing its JSON object."""


def has_sufficient_context(chunks: list[DocumentChunk], min_context_chars: int = 20) -> bool:
    """Return True if retrieved chunks contain enough non-empty text to answer."""
    if not chunks:
        return False
    total_chars = sum(len(chunk.text.strip()) for chunk in chunks if chunk.text)
    return total_chars >= min_context_chars


def _looks_truncated(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.startswith("{") and not stripped.endswith("}"):
        return True
    if stripped.count("{") > stripped.count("}") or stripped.count("[") > stripped.count("]"):
        return True
    return False


def parse_llm_json(raw_text: str) -> dict[str, Any]:
    """Parse structured JSON returned by the LLM with safe cleanup and truncation detection."""
    cleaned = raw_text.strip()
    if not cleaned:
        raise ValueError("Model returned an empty response.")

    cleaned = _JSON_FENCE_RE.sub("", cleaned).strip()

    if _looks_truncated(cleaned):
        raise JSONTruncatedError("Model response was truncated before completing the JSON object.")

    candidates = [cleaned]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start : end + 1])

    last_error: Exception | None = None
    for candidate in candidates:
        for attempt in (candidate, _TRAILING_COMMA_RE.sub(r"\1", candidate)):
            try:
                data = json.loads(attempt)
                if not isinstance(data, dict):
                    raise ValueError("Model JSON response must be an object.")
                return data
            except json.JSONDecodeError as exc:
                last_error = exc

    if _looks_truncated(cleaned):
        raise JSONTruncatedError("Model response was truncated before completing the JSON object.")
    raise ValueError("Model returned malformed JSON that could not be validated.") from last_error


def validate_citations(
    raw_citations: Any,
    chunks: list[DocumentChunk],
) -> tuple[list[Citation], list[Citation], list[str]]:
    """Verify every model-generated citation against the supplied retrieved chunks."""
    chunk_map: dict[str, DocumentChunk] = {c.chunk_id: c for c in chunks}
    verified: list[Citation] = []
    unverified: list[Citation] = []
    warnings: list[str] = []
    seen_chunk_ids: set[str] = set()

    if not isinstance(raw_citations, list):
        if raw_citations is not None:
            warnings.append("Model returned malformed citations field; ignored.")
        return verified, unverified, warnings

    for item in raw_citations:
        if not isinstance(item, dict):
            warnings.append("Skipped non-object citation entry from model output.")
            continue

        chunk_id = str(item.get("chunk_id") or "").strip()
        quote_raw = item.get("quote")
        quote = str(quote_raw).strip() if quote_raw else None

        if not chunk_id or chunk_id not in chunk_map:
            unverified.append(
                Citation(
                    chunk_id=chunk_id or "UNKNOWN",
                    document_name=str(item.get("document_name") or "Unknown document"),
                    page_number=item.get("page_number")
                    if isinstance(item.get("page_number"), int)
                    else None,
                    clause_id=str(item.get("clause_id")) if item.get("clause_id") else None,
                    quote=quote,
                    verified=False,
                )
            )
            warnings.append(
                f"Removed unverified citation referencing unknown chunk_id={chunk_id!r}."
            )
            continue

        source_chunk = chunk_map[chunk_id]
        if chunk_id in seen_chunk_ids:
            continue
        seen_chunk_ids.add(chunk_id)

        if source_chunk.document_name is None:
            warnings.append(f"Chunk {chunk_id!r} is missing document_name metadata.")
        if source_chunk.page_number is None:
            warnings.append(f"Chunk {chunk_id!r} is missing page_number metadata.")
        if source_chunk.clause_id is None:
            warnings.append(f"Chunk {chunk_id!r} is missing clause_id metadata.")

        verified.append(
            Citation(
                chunk_id=source_chunk.chunk_id,
                document_name=source_chunk.display_document_name,
                page_number=source_chunk.page_number,
                clause_id=source_chunk.clause_id,
                quote=quote,
                verified=True,
            )
        )

    return verified, unverified, warnings
