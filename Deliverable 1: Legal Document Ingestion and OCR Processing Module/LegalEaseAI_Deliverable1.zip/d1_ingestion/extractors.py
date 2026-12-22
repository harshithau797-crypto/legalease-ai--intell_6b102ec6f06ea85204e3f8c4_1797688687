"""PyMuPDF, python-docx, and TXT extractors for Deliverable 1."""

from __future__ import annotations

import io
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, Field

from d1_ingestion.ocr import (
    find_tesseract_binary,
    is_scanned_page,
    ocr_image_with_tesseract,
)

ExtractionMethod = Literal["digital", "ocr", "empty"]


class ProcessedPage(BaseModel):
    """Single extracted page (1-based `page_number` for PDFs, `None` for DOCX/TXT)."""

    page_number: Optional[int] = Field(default=None, ge=1)
    text: str = ""
    extraction_method: ExtractionMethod = "digital"
    ocr_applied: bool = False
    warning: Optional[str] = None


def extract_pdf_pages_pymupdf(
    data: bytes,
    *,
    enable_ocr: bool = True,
    min_chars_per_page: int = 40,
    ocr_dpi: int = 200,
    ocr_lang: str = "eng",
    tesseract_cmd: Optional[str] = None,
    ocr_fn: Optional[Callable[[Any, str], str]] = None,
) -> tuple[list[ProcessedPage], list[str]]:
    """Extract PDF pages with PyMuPDF (`fitz`), running OCR ONLY on scanned pages.

    Supports mixed PDFs containing both digital text pages and scanned image pages,
    preserving original 1-based page numbers for every page.
    """
    import pymupdf
    from PIL import Image

    warnings: list[str] = []
    pages: list[ProcessedPage] = []
    tesseract_available = (ocr_fn is not None) or bool(tesseract_cmd or find_tesseract_binary())

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Unreadable or corrupt PDF document: {exc}") from exc

    try:
        for idx in range(len(doc)):
            page = doc[idx]
            page_num = idx + 1
            digital_text = (page.get_text("text") or "").strip()
            has_images = bool(page.get_images(full=False))

            if not is_scanned_page(
                digital_text,
                has_images=has_images,
                min_chars_per_page=min_chars_per_page,
            ):
                pages.append(
                    ProcessedPage(
                        page_number=page_num,
                        text=digital_text,
                        extraction_method="digital",
                        ocr_applied=False,
                    )
                )
                continue

            # Scanned page detected
            if not enable_ocr:
                warn = f"Page {page_num} appears scanned, but OCR is disabled."
                warnings.append(warn)
                pages.append(
                    ProcessedPage(
                        page_number=page_num,
                        text=digital_text,
                        extraction_method="digital" if digital_text else "empty",
                        ocr_applied=False,
                        warning=warn,
                    )
                )
                continue

            if not tesseract_available:
                warn = (
                    f"Page {page_num} appears scanned, but Tesseract OCR is not installed "
                    "(install Tesseract or set TESSERACT_CMD)."
                )
                warnings.append(warn)
                pages.append(
                    ProcessedPage(
                        page_number=page_num,
                        text=digital_text,
                        extraction_method="digital" if digital_text else "empty",
                        ocr_applied=False,
                        warning=warn,
                    )
                )
                continue

            try:
                pix = page.get_pixmap(dpi=ocr_dpi)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                ocr_text = ocr_image_with_tesseract(
                    img,
                    lang=ocr_lang,
                    tesseract_cmd=tesseract_cmd,
                    ocr_fn=ocr_fn,
                )
                final_text = ocr_text or digital_text
                method: ExtractionMethod = "ocr" if ocr_text else ("digital" if digital_text else "empty")
                pages.append(
                    ProcessedPage(
                        page_number=page_num,
                        text=final_text,
                        extraction_method=method,
                        ocr_applied=bool(ocr_text),
                    )
                )
            except Exception as exc:
                warn = f"OCR failed on page {page_num}: {exc}"
                warnings.append(warn)
                pages.append(
                    ProcessedPage(
                        page_number=page_num,
                        text=digital_text,
                        extraction_method="digital" if digital_text else "empty",
                        ocr_applied=False,
                        warning=warn,
                    )
                )
    finally:
        doc.close()

    return pages, warnings


def extract_docx_pages(data: bytes) -> tuple[list[ProcessedPage], list[str]]:
    """Extract paragraphs and table rows from DOCX bytes using `python-docx`."""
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
        if not full_text:
            return [], ["DOCX document contains no extractable text."]
        return [ProcessedPage(page_number=None, text=full_text, extraction_method="digital")], []
    except Exception as exc:
        raise ValueError(f"Unreadable or corrupt DOCX document: {exc}") from exc


def extract_txt_pages(data: bytes) -> tuple[list[ProcessedPage], list[str]]:
    """Decode plain text bytes handling UTF-8-BOM, UTF-8, UTF-16, and latin-1."""
    warnings: list[str] = []
    text: Optional[str] = None
    for enc in ("utf-8-sig", "utf-8"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None and data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            text = data.decode("utf-16")
        except UnicodeDecodeError:
            pass
    if text is None:
        text = data.decode("latin-1", errors="replace")
        warnings.append("Decoded TXT using latin-1 fallback encoding.")

    cleaned = text.strip()
    if not cleaned:
        return [], warnings + ["TXT document contains no text."]
    return [ProcessedPage(page_number=None, text=cleaned, extraction_method="digital")], warnings
