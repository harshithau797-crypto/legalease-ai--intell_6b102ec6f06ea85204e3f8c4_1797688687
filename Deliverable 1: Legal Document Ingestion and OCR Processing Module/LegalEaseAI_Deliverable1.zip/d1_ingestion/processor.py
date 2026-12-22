"""High-level Legal Document Processor for Deliverable 1.

Orchestrates validation -> PyMuPDF/DOCX/TXT extraction -> selective Tesseract OCR
-> normalized cross-format SHA-256 content hashing -> `DocumentChunk` conversion.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field

from d1_ingestion.extractors import (
    ProcessedPage,
    extract_docx_pages,
    extract_pdf_pages_pymupdf,
    extract_txt_pages,
)
from d1_ingestion.validator import (
    DEFAULT_MAX_FILE_SIZE_BYTES,
    ValidationError,
    validate_document_bytes,
)

_WHITESPACE_RE = re.compile(r"\s+")
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
_CLAUSE_SPLIT_RE = re.compile(
    r"(?m)(?=^(?:(?:Section|Clause|Article)\s+\d+(?:\.\d+)*|\d+\.\d+\s+[A-Z]))"
)
_CLAUSE_ID_RE = re.compile(
    r"^(?:(?:Section|Clause|Article)\s+(\d+(?:\.\d+)*)|(\d+\.\d+)\b)",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Normalize extracted text for cross-format duplicate detection.

    Matches `legalease_rag.ingestion.normalize_text` so hashes stay identical
    across Deliverables 1 and 3.
    """
    cleaned = _INVISIBLE_CHARS_RE.sub("", text)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    return cleaned.strip().lower()


def _safe_stem(filename: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(filename).stem).strip("_")
    return cleaned or "doc"


def _split_oversized(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts: list[str] = []
    start = 0
    step = max(1, max_chars - overlap_chars)
    while start < len(text):
        end = min(len(text), start + max_chars)
        piece = text[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= len(text):
            break
        start += step
    return parts


class ProcessedDocument(BaseModel):
    """Structured extraction output produced by `LegalDocumentProcessor`."""

    document_name: str
    file_type: str
    raw_hash: str
    content_hash: str = ""
    total_pages: int = 0
    ocr_pages: list[int] = Field(default_factory=list)
    pages: list[ProcessedPage] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip())

    def to_document_chunks(
        self,
        *,
        max_chunk_chars: int = 1200,
        overlap_chars: int = 150,
    ) -> list[Any]:
        """Convert extracted pages into `legalease_rag.DocumentChunk` objects.

        Preserves exact schema compatibility with Deliverables 3 & 4 without
        modifying any file inside `legalease_rag/`.
        """
        from legalease_rag.schemas import DocumentChunk

        stem = _safe_stem(self.document_name)
        short_hash = (self.content_hash or self.raw_hash)[:8]
        source_type = self.file_type.lstrip(".")
        chunks: list[DocumentChunk] = []

        for page in self.pages:
            if not page.text.strip():
                continue
            sections = [s.strip() for s in _CLAUSE_SPLIT_RE.split(page.text) if s.strip()]
            if not sections:
                sections = [page.text.strip()]
            page_tag = f"p{page.page_number}" if page.page_number is not None else "p0"
            for sec_idx, sec_text in enumerate(sections, start=1):
                m = _CLAUSE_ID_RE.match(sec_text)
                clause_id = (m.group(1) or m.group(2)) if m else None
                parts = _split_oversized(sec_text, max_chunk_chars, overlap_chars)
                for sub_idx, part_text in enumerate(parts, start=1):
                    clause_tag = f"c{clause_id}" if clause_id else f"s{sec_idx}"
                    suffix = f"_{sub_idx}" if len(parts) > 1 else ""
                    chunk_id = f"{stem}_{short_hash}_{page_tag}_{clause_tag}{suffix}"
                    chunks.append(
                        DocumentChunk(
                            chunk_id=chunk_id,
                            text=part_text,
                            document_name=self.document_name,
                            page_number=page.page_number,
                            clause_id=clause_id,
                            metadata={
                                "doc_hash": self.content_hash,
                                "raw_hash": self.raw_hash,
                                "source_type": source_type,
                                "extraction_method": page.extraction_method,
                                "ocr_applied": page.ocr_applied,
                            },
                        )
                    )
        return chunks


class LegalDocumentProcessor:
    """Standalone Deliverable 1 ingestion and selective OCR processor."""

    def __init__(
        self,
        *,
        enable_ocr: bool = True,
        min_chars_per_page: int = 40,
        ocr_dpi: int = 200,
        ocr_lang: str = "eng",
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
        tesseract_cmd: Optional[str] = None,
        ocr_fn: Optional[Callable[[Any, str], str]] = None,
    ) -> None:
        self.enable_ocr = enable_ocr
        self.min_chars_per_page = min_chars_per_page
        self.ocr_dpi = ocr_dpi
        self.ocr_lang = ocr_lang
        self.max_file_size_bytes = max_file_size_bytes
        self.tesseract_cmd = tesseract_cmd
        self.ocr_fn = ocr_fn

    def process_bytes(self, data: bytes, filename: str) -> ProcessedDocument:
        """Validate, extract text, run selective OCR on scanned pages, and hash content."""
        doc_name = Path(filename).name
        raw_hash = hashlib.sha256(data).hexdigest() if data else ""

        try:
            ext = validate_document_bytes(
                data,
                doc_name,
                max_file_size_bytes=self.max_file_size_bytes,
            )
        except ValidationError as exc:
            return ProcessedDocument(
                document_name=doc_name,
                file_type=Path(doc_name).suffix.lower(),
                raw_hash=raw_hash,
                error=str(exc),
            )

        try:
            if ext == ".pdf":
                pages, warnings = extract_pdf_pages_pymupdf(
                    data,
                    enable_ocr=self.enable_ocr,
                    min_chars_per_page=self.min_chars_per_page,
                    ocr_dpi=self.ocr_dpi,
                    ocr_lang=self.ocr_lang,
                    tesseract_cmd=self.tesseract_cmd,
                    ocr_fn=self.ocr_fn,
                )
            elif ext == ".docx":
                pages, warnings = extract_docx_pages(data)
            else:
                pages, warnings = extract_txt_pages(data)
        except ValueError as exc:
            return ProcessedDocument(
                document_name=doc_name,
                file_type=ext,
                raw_hash=raw_hash,
                error=str(exc),
            )

        non_empty_text = " ".join(p.text for p in pages if p.text.strip())
        content_hash = (
            hashlib.sha256(normalize_text(non_empty_text).encode("utf-8")).hexdigest()
            if non_empty_text
            else ""
        )
        ocr_pages = [p.page_number for p in pages if p.ocr_applied and p.page_number is not None]
        error = None if non_empty_text else "No extractable text found in document."

        return ProcessedDocument(
            document_name=doc_name,
            file_type=ext,
            raw_hash=raw_hash,
            content_hash=content_hash,
            total_pages=len(pages),
            ocr_pages=ocr_pages,
            pages=pages,
            warnings=warnings,
            error=error,
        )

    def process_file(self, path: str | Path) -> ProcessedDocument:
        """Process a local PDF, DOCX, or TXT file from disk."""
        file_path = Path(path)
        if not file_path.is_file():
            return ProcessedDocument(
                document_name=file_path.name,
                file_type=file_path.suffix.lower(),
                raw_hash="",
                error=f"File not found: {file_path}",
            )
        return self.process_bytes(file_path.read_bytes(), file_path.name)
