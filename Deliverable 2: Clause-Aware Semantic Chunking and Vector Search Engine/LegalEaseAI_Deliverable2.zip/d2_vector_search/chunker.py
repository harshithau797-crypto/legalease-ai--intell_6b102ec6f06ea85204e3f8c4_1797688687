"""Clause-aware legal document chunker for Deliverable 2.

Segments legal agreements using:
- Article headers (`ARTICLE I`, `ARTICLE IV`, `Article 2`)
- Section / Clause headers (`Section 4.1`, `Clause 7.2`, `4.2 Title`)
- ALL-CAPS legal section headings (`CONFIDENTIALITY`, `LIMITATION OF LIABILITY`)
- Sub-clauses (`(a)`, `(b)`, `(i)`, `(ii)`) when splitting oversized sections

Preserves `document_name`, `page_number`, `article_id`, `section_heading`,
`clause_id`, `chunk_index`, and deterministic `chunk_id` + normalized SHA-256
`content_hash` compatible with Deliverables 1 & 3.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

_WHITESPACE_RE = re.compile(r"\s+")
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")

_ARTICLE_RE = re.compile(
    r"^\s*(ARTICLE\s+(?:[IVXLCDM]+|\d+))\b[:.\s\-]*(.*)$",
    re.IGNORECASE,
)
_SECTION_CLAUSE_RE = re.compile(
    r"^\s*(?:(?:Section|Clause)\s+(\d+(?:\.\d+)*)|(\d+(?:\.\d+)+))\b[:.\s\-]*(.*)$",
    re.IGNORECASE,
)
_ALL_CAPS_HEADING_RE = re.compile(
    r"^\s*([A-Z][A-Z0-9\s,&/\-]{3,60})\s*$"
)
_SUBCLAUSE_SPLIT_RE = re.compile(
    r"(?m)(?=^\s*(?:\([a-z]\)|\([ivx]+\))\s+)",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Normalize text for deterministic cross-format duplicate hashing."""
    cleaned = _INVISIBLE_CHARS_RE.sub("", text)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    return cleaned.strip().lower()


def compute_content_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def _safe_stem(filename: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(filename).stem).strip("_")
    return cleaned or "doc"


class LegalChunk(BaseModel):
    """Structured clause-aware chunk produced by `ClauseAwareChunker`."""

    chunk_id: str
    text: str
    document_name: str
    page_number: Optional[int] = Field(default=None, ge=1)
    article_id: Optional[str] = None
    section_heading: Optional[str] = None
    clause_id: Optional[str] = None
    chunk_index: int = 0
    doc_hash: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_chroma_metadata(self) -> dict[str, str | int | float | bool]:
        meta: dict[str, str | int | float | bool] = {
            "document_name": self.document_name,
            "chunk_index": int(self.chunk_index),
            "doc_hash": self.doc_hash,
        }
        if self.page_number is not None:
            meta["page_number"] = int(self.page_number)
        if self.article_id:
            meta["article_id"] = self.article_id
        if self.section_heading:
            meta["section_heading"] = self.section_heading
        if self.clause_id:
            meta["clause_id"] = self.clause_id
        for k, v in self.metadata.items():
            if isinstance(v, (str, int, float, bool)):
                meta[str(k)] = v
        return meta

    def to_document_chunk(self) -> Any:
        """Convert to `legalease_rag.DocumentChunk` without modifying D3."""
        from legalease_rag.schemas import DocumentChunk

        return DocumentChunk(
            chunk_id=self.chunk_id,
            text=self.text,
            document_name=self.document_name,
            page_number=self.page_number,
            clause_id=self.clause_id,
            metadata=self.to_chroma_metadata(),
        )


def _split_with_overlap(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    subclauses = [s.strip() for s in _SUBCLAUSE_SPLIT_RE.split(text) if s.strip()]
    if len(subclauses) > 1:
        grouped: list[str] = []
        buf = ""
        for part in subclauses:
            if not buf:
                buf = part
            elif len(buf) + 1 + len(part) <= max_chars:
                buf = f"{buf}\n{part}"
            else:
                grouped.append(buf)
                buf = part
        if buf:
            grouped.append(buf)
        final: list[str] = []
        for g in grouped:
            if len(g) <= max_chars:
                final.append(g)
            else:
                final.extend(_sliding_window(g, max_chars, overlap_chars))
        return final
    return _sliding_window(text, max_chars, overlap_chars)


def _sliding_window(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    parts: list[str] = []
    start = 0
    step = max(1, max_chars - overlap_chars)
    while start < len(text):
        end = min(len(text), start + max_chars)
        slice_txt = text[start:end].strip()
        if slice_txt:
            parts.append(slice_txt)
        if end >= len(text):
            break
        start += step
    return parts


class ClauseAwareChunker:
    """Segments legal text along article, section, heading, and sub-clause boundaries."""

    def __init__(self, *, max_chunk_chars: int = 1000, overlap_chars: int = 150) -> None:
        if max_chunk_chars < 100:
            raise ValueError("max_chunk_chars must be >= 100.")
        self.max_chunk_chars = max_chunk_chars
        self.overlap_chars = min(overlap_chars, max_chunk_chars // 2)

    def chunk_pages(
        self,
        pages: list[tuple[Optional[int], str]],
        document_name: str,
        *,
        doc_hash: Optional[str] = None,
    ) -> list[LegalChunk]:
        full_text = " ".join(t for _, t in pages if t)
        resolved_hash = doc_hash or compute_content_hash(full_text)
        short_hash = resolved_hash[:8]
        stem = _safe_stem(document_name)

        chunks: list[LegalChunk] = []
        current_article: Optional[str] = None
        current_heading: Optional[str] = None
        global_index = 0

        for page_num, page_text in pages:
            lines = [ln.rstrip() for ln in page_text.splitlines()]
            blocks: list[tuple[Optional[str], Optional[str], Optional[str], list[str]]] = []
            cur_clause: Optional[str] = None
            cur_lines: list[str] = []

            def _flush() -> None:
                if cur_lines:
                    body = "\n".join(cur_lines).strip()
                    if body:
                        blocks.append((current_article, current_heading, cur_clause, [body]))

            for line in lines:
                stripped = line.strip()
                if not stripped:
                    continue

                m_art = _ARTICLE_RE.match(stripped)
                if m_art:
                    _flush()
                    cur_lines = []
                    cur_clause = None
                    current_article = m_art.group(1).strip().upper()
                    current_heading = m_art.group(2).strip() or current_article
                    cur_lines.append(stripped)
                    continue

                m_sec = _SECTION_CLAUSE_RE.match(stripped)
                if m_sec:
                    _flush()
                    cur_lines = []
                    cur_clause = (m_sec.group(1) or m_sec.group(2)).strip()
                    tail = m_sec.group(3).strip()
                    if tail and len(tail) <= 80:
                        current_heading = tail.split(".")[0].strip() or current_heading
                    cur_lines.append(stripped)
                    continue

                m_caps = _ALL_CAPS_HEADING_RE.match(stripped)
                if m_caps and len(stripped.split()) <= 7 and not stripped.endswith("."):
                    _flush()
                    cur_lines = []
                    cur_clause = None
                    current_heading = stripped.title()
                    cur_lines.append(stripped)
                    continue

                cur_lines.append(stripped)

            _flush()

            page_tag = f"p{page_num}" if page_num is not None else "p0"
            for art_id, sec_head, cl_id, body_list in blocks:
                raw_block = "\n".join(body_list).strip()
                # Skip lone article/heading-only lines with no body if followed by nothing meaningful
                pieces = _split_with_overlap(raw_block, self.max_chunk_chars, self.overlap_chars)
                for sub_idx, piece in enumerate(pieces, start=1):
                    global_index += 1
                    c_tag = f"c{cl_id}" if cl_id else f"k{global_index}"
                    suffix = f"_{sub_idx}" if len(pieces) > 1 else ""
                    chunk_id = f"{stem}_{short_hash}_{page_tag}_{c_tag}{suffix}"
                    chunks.append(
                        LegalChunk(
                            chunk_id=chunk_id,
                            text=piece,
                            document_name=document_name,
                            page_number=page_num,
                            article_id=art_id,
                            section_heading=sec_head,
                            clause_id=cl_id,
                            chunk_index=global_index,
                            doc_hash=resolved_hash,
                        )
                    )
        return chunks

    def chunk_text(
        self,
        text: str,
        document_name: str,
        *,
        page_number: Optional[int] = None,
    ) -> list[LegalChunk]:
        return self.chunk_pages([(page_number, text)], document_name)
