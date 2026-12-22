"""Reusable PDF, DOCX, and TXT document ingestion module for LegalEase AI.

Parses uploaded legal documents, normalizes extracted text to detect duplicate
content across PDF/DOCX/TXT formats before running embedding calls, splits text
into clause-aware chunks preserving document name, page number, clause ID, and
chunk IDs, and persists embeddings into ChromaDB via `ChromaRetriever`.
"""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from legalease_rag.config import RAGConfig
from legalease_rag.embeddings import get_embedding_function
from legalease_rag.retriever import ChromaRetriever
from legalease_rag.schemas import DocumentChunk

SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt")

# Matches common legal clause starts: "Section 4.1", "Clause 7.2", "Article 3", "4.2 Title"
_CLAUSE_SPLIT_RE = re.compile(
    r"(?m)(?=^(?:(?:Section|Clause|Article)\s+\d+(?:\.\d+)*|\d+\.\d+\s+[A-Z]))"
)
_CLAUSE_ID_RE = re.compile(
    r"^(?:(?:Section|Clause|Article)\s+(\d+(?:\.\d+)*)|(\d+\.\d+)\b)",
    re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"\s+")
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")


class IngestionResult(BaseModel):
    """Structured outcome returned after ingesting a single document."""

    document_name: str
    doc_hash: str = ""
    chunks_created: int = 0
    chunks_ingested: int = 0
    duplicate_skipped: bool = False
    warnings: list[str] = Field(default_factory=list)
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None


def normalize_text(text: str) -> str:
    """Normalize extracted document text for cross-format duplicate detection.

    Collapses line-break/page-break/whitespace differences between PDF, DOCX,
    and TXT while preserving wording, numbers, and punctuation so any actual
    content edit produces a different hash.
    """
    cleaned = _INVISIBLE_CHARS_RE.sub("", text)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    return cleaned.strip().lower()


def _compute_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _compute_content_hash(pages: list[tuple[Optional[int], str]]) -> str:
    joined = " ".join(text for _, text in pages if text)
    normalized = normalize_text(joined)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _safe_stem(filename: str) -> str:
    stem = Path(filename).stem
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return cleaned or "doc"


def parse_pdf_bytes(data: bytes) -> list[tuple[Optional[int], str]]:
    """Extract (page_number, text) pairs from PDF bytes using `pypdf`."""
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        pages: list[tuple[Optional[int], str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((idx, text))
        return pages
    except Exception as exc:
        raise ValueError(f"Invalid or unreadable PDF file: {exc}") from exc


def parse_docx_bytes(data: bytes) -> list[tuple[Optional[int], str]]:
    """Extract text blocks from DOCX bytes using `python-docx`."""
    from docx import Document

    try:
        doc = Document(io.BytesIO(data))
        lines: list[str] = []
        for para in doc.paragraphs:
            t = para.text.strip()
            if t:
                lines.append(t)
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    lines.append(row_text)
        full_text = "\n".join(lines).strip()
        return [(None, full_text)] if full_text else []
    except Exception as exc:
        raise ValueError(f"Invalid or unreadable DOCX file: {exc}") from exc


def parse_txt_bytes(data: bytes) -> list[tuple[Optional[int], str]]:
    """Decode plain text bytes (UTF-8 with latin-1 fallback)."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1", errors="replace")
    cleaned = text.strip()
    return [(None, cleaned)] if cleaned else []


def extract_document_pages(data: bytes, filename: str) -> list[tuple[Optional[int], str]]:
    """Dispatch document byte parsing based on file extension."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type {ext!r}. Supported: {', '.join(SUPPORTED_EXTENSIONS)}."
        )
    if ext == ".pdf":
        return parse_pdf_bytes(data)
    if ext == ".docx":
        return parse_docx_bytes(data)
    return parse_txt_bytes(data)


def _split_oversized(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts: list[str] = []
    start = 0
    step = max(1, max_chars - overlap_chars)
    while start < len(text):
        end = min(len(text), start + max_chars)
        slice_text = text[start:end].strip()
        if slice_text:
            parts.append(slice_text)
        if end >= len(text):
            break
        start += step
    return parts


def chunk_pages(
    pages: list[tuple[Optional[int], str]],
    document_name: str,
    doc_hash: str,
    *,
    raw_hash: Optional[str] = None,
    max_chunk_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[DocumentChunk]:
    """Split extracted pages into clause-aware `DocumentChunk` records."""
    stem = _safe_stem(document_name)
    short_hash = doc_hash[:8]
    ext = Path(document_name).suffix.lower().lstrip(".") or "txt"
    chunks: list[DocumentChunk] = []

    for page_num, page_text in pages:
        raw_sections = [s.strip() for s in _CLAUSE_SPLIT_RE.split(page_text) if s.strip()]
        if not raw_sections:
            raw_sections = [page_text.strip()]

        page_tag = f"p{page_num}" if page_num is not None else "p0"
        for sec_idx, sec_text in enumerate(raw_sections, start=1):
            m = _CLAUSE_ID_RE.match(sec_text)
            clause_id = (m.group(1) or m.group(2)) if m else None
            sub_parts = _split_oversized(sec_text, max_chunk_chars, overlap_chars)
            for sub_idx, part_text in enumerate(sub_parts, start=1):
                clause_tag = f"c{clause_id}" if clause_id else f"s{sec_idx}"
                suffix = f"_{sub_idx}" if len(sub_parts) > 1 else ""
                chunk_id = f"{stem}_{short_hash}_{page_tag}_{clause_tag}{suffix}"
                meta: dict[str, Any] = {"doc_hash": doc_hash, "source_type": ext}
                if raw_hash:
                    meta["raw_hash"] = raw_hash
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        text=part_text,
                        document_name=document_name,
                        page_number=page_num,
                        clause_id=clause_id,
                        metadata=meta,
                    )
                )
    return chunks


class DocumentIngestor:
    """High-level ingestion pipeline connecting parsing, chunking, and ChromaDB."""

    def __init__(
        self,
        retriever: ChromaRetriever,
        *,
        max_chunk_chars: int = 1200,
        overlap_chars: int = 150,
    ) -> None:
        self.retriever = retriever
        self.max_chunk_chars = max_chunk_chars
        self.overlap_chars = overlap_chars

    @classmethod
    def from_config(
        cls,
        config: Optional[RAGConfig] = None,
        *,
        embedding_function: Optional[Any] = None,
    ) -> "DocumentIngestor":
        """Build an ingestor backed by persistent ChromaDB and configured embeddings."""
        cfg = config or RAGConfig.from_env()
        ef = embedding_function or get_embedding_function(cfg)
        retriever = ChromaRetriever.from_persistent_path(
            cfg.chroma_persist_dir,
            cfg.chroma_collection_name,
            embedding_function=ef,
            create_if_missing=True,
        )
        return cls(retriever=retriever)

    def _has_metadata_hash(self, key: str, value: str) -> bool:
        collection = self.retriever.collection
        if not hasattr(collection, "get"):
            return False
        existing = collection.get(where={key: value}, limit=1)
        ids = existing.get("ids") if isinstance(existing, dict) else None
        return bool(ids)

    def _has_matching_normalized_document(self, content_hash: str) -> bool:
        """Fallback check for legacy chunks indexed before normalized content hashing."""
        collection = self.retriever.collection
        if not hasattr(collection, "get"):
            return False
        try:
            existing = collection.get(include=["documents", "metadatas"])
        except Exception:
            return False
        docs = existing.get("documents") or []
        metas = existing.get("metadatas") or []
        ids = existing.get("ids") or []
        by_doc: dict[str, list[tuple[int, str, str]]] = {}
        for idx, meta in enumerate(metas):
            if not isinstance(meta, dict):
                continue
            doc_key = str(meta.get("doc_hash") or meta.get("document_name") or "")
            if not doc_key:
                continue
            page = meta.get("page_number")
            order = int(page) if isinstance(page, int) else 0
            cid = str(ids[idx]) if idx < len(ids) else str(idx)
            text = str(docs[idx] or "") if idx < len(docs) else ""
            by_doc.setdefault(doc_key, []).append((order, cid, text))

        for items in by_doc.values():
            items.sort(key=lambda t: (t[0], t[1]))
            joined = " ".join(t[2] for t in items if t[2])
            if hashlib.sha256(normalize_text(joined).encode("utf-8")).hexdigest() == content_hash:
                return True
        return False

    def ingest_bytes(self, data: bytes, filename: str) -> IngestionResult:
        """Ingest an uploaded PDF, DOCX, or TXT file from raw bytes."""
        doc_name = Path(filename).name
        if not data:
            return IngestionResult(document_name=doc_name, error="Document is empty.")

        ext = Path(doc_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            return IngestionResult(
                document_name=doc_name,
                error=f"Unsupported file type {ext!r}. Supported: {', '.join(SUPPORTED_EXTENSIONS)}.",
            )

        raw_hash = _compute_hash(data)
        if self._has_metadata_hash("raw_hash", raw_hash) or self._has_metadata_hash("doc_hash", raw_hash):
            return IngestionResult(
                document_name=doc_name,
                doc_hash=raw_hash,
                duplicate_skipped=True,
                warnings=["Document already indexed."],
            )

        try:
            pages = extract_document_pages(data, doc_name)
        except ValueError as exc:
            return IngestionResult(document_name=doc_name, doc_hash=raw_hash, error=str(exc))

        if not pages:
            return IngestionResult(
                document_name=doc_name,
                doc_hash=raw_hash,
                error="No extractable text found in document.",
            )

        content_hash = _compute_content_hash(pages)
        if self._has_metadata_hash("doc_hash", content_hash) or self._has_matching_normalized_document(content_hash):
            return IngestionResult(
                document_name=doc_name,
                doc_hash=content_hash,
                duplicate_skipped=True,
                warnings=["Document already indexed."],
            )

        chunks = chunk_pages(
            pages,
            doc_name,
            content_hash,
            raw_hash=raw_hash,
            max_chunk_chars=self.max_chunk_chars,
            overlap_chars=self.overlap_chars,
        )
        if not chunks:
            return IngestionResult(
                document_name=doc_name,
                doc_hash=content_hash,
                error="Document produced zero text chunks.",
            )

        ingested = self.retriever.add_chunks(chunks)
        return IngestionResult(
            document_name=doc_name,
            doc_hash=content_hash,
            chunks_created=len(chunks),
            chunks_ingested=ingested,
        )

    def ingest_file(self, path: str | Path) -> IngestionResult:
        """Ingest a local PDF, DOCX, or TXT file from disk."""
        file_path = Path(path)
        if not file_path.is_file():
            return IngestionResult(
                document_name=file_path.name,
                error=f"File not found: {file_path}",
            )
        return self.ingest_bytes(file_path.read_bytes(), file_path.name)
