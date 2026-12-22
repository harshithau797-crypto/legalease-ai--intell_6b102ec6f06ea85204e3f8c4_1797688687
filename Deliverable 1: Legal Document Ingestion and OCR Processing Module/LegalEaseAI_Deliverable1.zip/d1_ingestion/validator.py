"""File validation for LegalEase AI Deliverable 1 (Ingestion & OCR)."""

from __future__ import annotations

from pathlib import Path

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".docx", ".txt")
DEFAULT_MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB safety limit


class ValidationError(ValueError):
    """Raised when an uploaded legal document fails pre-extraction validation."""


def validate_document_bytes(
    data: bytes,
    filename: str,
    *,
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
) -> str:
    """Validate uploaded bytes and return the normalized lowercase extension.

    Checks:
    - Non-empty payload
    - File size limit
    - Supported extension (`.pdf`, `.docx`, `.txt`)
    - Magic header bytes for PDF (`%PDF-`) and DOCX (`PK\\x03\\x04` ZIP archive)
    """
    doc_name = Path(filename).name
    if not doc_name:
        raise ValidationError("Document filename is missing.")

    ext = Path(doc_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValidationError(
            f"Unsupported file type {ext!r} for {doc_name!r}. "
            f"Supported formats: {', '.join(SUPPORTED_EXTENSIONS)}."
        )

    if not data:
        raise ValidationError(f"Document {doc_name!r} is empty (0 bytes).")

    if len(data) > max_file_size_bytes:
        limit_mb = max_file_size_bytes / (1024 * 1024)
        raise ValidationError(
            f"Document {doc_name!r} exceeds the maximum allowed size ({limit_mb:.1f} MB)."
        )

    if ext == ".pdf" and not data.lstrip().startswith(b"%PDF-"):
        raise ValidationError(f"File {doc_name!r} does not have a valid PDF header (%PDF-).")

    if ext == ".docx" and not data.startswith(b"PK\x03\x04"):
        raise ValidationError(
            f"File {doc_name!r} is not a valid DOCX (ZIP) archive."
        )

    return ext
