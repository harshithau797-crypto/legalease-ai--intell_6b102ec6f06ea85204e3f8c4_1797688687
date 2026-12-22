"""LegalEase AI — Deliverable 1: Legal Document Ingestion and OCR Processing Module."""

from d1_ingestion.extractors import ProcessedPage
from d1_ingestion.ocr import find_tesseract_binary, is_scanned_page, is_tesseract_available
from d1_ingestion.processor import LegalDocumentProcessor, ProcessedDocument, normalize_text
from d1_ingestion.validator import (
    DEFAULT_MAX_FILE_SIZE_BYTES,
    SUPPORTED_EXTENSIONS,
    ValidationError,
    validate_document_bytes,
)

__all__ = [
    "DEFAULT_MAX_FILE_SIZE_BYTES",
    "LegalDocumentProcessor",
    "ProcessedDocument",
    "ProcessedPage",
    "SUPPORTED_EXTENSIONS",
    "ValidationError",
    "find_tesseract_binary",
    "is_scanned_page",
    "is_tesseract_available",
    "normalize_text",
    "validate_document_bytes",
]
