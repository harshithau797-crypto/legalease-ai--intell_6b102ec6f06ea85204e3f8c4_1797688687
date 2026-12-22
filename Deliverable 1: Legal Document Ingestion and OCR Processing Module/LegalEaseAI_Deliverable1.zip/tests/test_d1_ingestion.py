"""Automated tests for Deliverable 1 (d1_ingestion: PyMuPDF, validation, selective OCR).

Mocked OCR tests run offline everywhere. The real Tesseract OCR test runs only
when a system-level Tesseract binary is installed (`skipif` otherwise).
"""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf
import pytest
from docx import Document
from PIL import Image, ImageDraw

from d1_ingestion import (
    LegalDocumentProcessor,
    ValidationError,
    is_scanned_page,
    is_tesseract_available,
    validate_document_bytes,
)
from legalease_rag import DocumentChunk
from legalease_rag.ingestion import normalize_text as d3_normalize_text


def _make_digital_pdf(page_texts: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        page.insert_text((50, 72), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def _make_image_png_bytes(label: str) -> bytes:
    img = Image.new("RGB", (500, 120), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 45), label, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_mixed_pdf(digital_page_text: str, scanned_label: str) -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((50, 72), digital_page_text, fontsize=11)

    p2 = doc.new_page()
    img_bytes = _make_image_png_bytes(scanned_label)
    p2.insert_image(pymupdf.Rect(50, 50, 550, 170), stream=img_bytes)
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_validation_rejects_bad_files() -> None:
    with pytest.raises(ValidationError):
        validate_document_bytes(b"", "empty.pdf")
    with pytest.raises(ValidationError):
        validate_document_bytes(b"a,b\n1,2", "data.csv")
    with pytest.raises(ValidationError):
        validate_document_bytes(b"not a pdf", "fake.pdf")
    with pytest.raises(ValidationError):
        validate_document_bytes(b"not a docx", "fake.docx")
    with pytest.raises(ValidationError):
        validate_document_bytes(b"hello world", "big.txt", max_file_size_bytes=5)


def test_pymupdf_digital_pdf_preserves_page_numbers() -> None:
    pdf = _make_digital_pdf([
        "Section 1.1 Scope. This master agreement governs all consulting services provided.",
        "Section 7.2 Termination. Either party may terminate upon thirty (30) days written notice.",
    ])
    doc = LegalDocumentProcessor(enable_ocr=False).process_bytes(pdf, "Agreement.pdf")
    assert doc.ok is True
    assert doc.total_pages == 2
    assert doc.ocr_pages == []
    assert doc.pages[0].page_number == 1 and doc.pages[0].extraction_method == "digital"
    assert doc.pages[1].page_number == 2 and doc.pages[1].extraction_method == "digital"
    assert "thirty (30) days written notice" in doc.pages[1].text


def test_mixed_pdf_runs_mocked_ocr_only_on_scanned_page() -> None:
    pdf = _make_mixed_pdf(
        "Section 1.1 Digital Page. This page contains embedded digital text long enough to skip OCR.",
        "Section 9.1 Scanned Page. Keep data confidential.",
    )
    ocr_calls: list[str] = []

    def fake_ocr(image, lang: str) -> str:
        ocr_calls.append(lang)
        return "Section 9.1 Scanned Page. Keep data confidential for three years."

    doc = LegalDocumentProcessor(ocr_fn=fake_ocr).process_bytes(pdf, "Mixed.pdf")
    assert doc.ok is True
    assert doc.total_pages == 2
    assert ocr_calls == ["eng"]  # OCR ran ONLY once (page 2, NOT digital page 1!)
    assert doc.ocr_pages == [2]
    assert doc.pages[0].page_number == 1 and doc.pages[0].extraction_method == "digital"
    assert doc.pages[1].page_number == 2 and doc.pages[1].extraction_method == "ocr"
    assert "three years" in doc.pages[1].text


def test_scanned_page_without_tesseract_warns_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("d1_ingestion.extractors.find_tesseract_binary", lambda: None)
    doc_bytes = _make_mixed_pdf(
        "Section 1.1 Digital Page. This page has plenty of embedded digital text for extraction.",
        "Scanned content",
    )
    doc = LegalDocumentProcessor(enable_ocr=True).process_bytes(doc_bytes, "NoTesseract.pdf")
    assert doc.ok is True  # Page 1 succeeded
    assert doc.pages[0].extraction_method == "digital"
    assert doc.pages[1].extraction_method == "empty"
    assert any("Tesseract OCR is not installed" in w for w in doc.warnings)


def test_docx_and_txt_extraction_with_encodings() -> None:
    docx_bytes = _make_docx_bytes(
        ["Clause 2.1 Payment. Net 30 terms apply."],
        table_rows=[["Milestone", "Due Date"], ["Initial Deposit", "2026-05-01"]],
    )
    d = LegalDocumentProcessor().process_bytes(docx_bytes, "Terms.docx")
    assert d.ok is True
    assert d.pages[0].page_number is None
    assert "Net 30 terms" in d.full_text
    assert "Initial Deposit" in d.full_text

    bom_txt = "\ufeffSection 1.1 Notice. Caf\u00e9 lease terms apply.".encode("utf-8")
    t1 = LegalDocumentProcessor().process_bytes(bom_txt, "Bom.txt")
    assert t1.ok is True and "Caf\u00e9" in t1.full_text

    latin_txt = "Section 1.1 Notice. Caf\xe9 lease terms apply.".encode("latin-1")
    t2 = LegalDocumentProcessor().process_bytes(latin_txt, "Latin.txt")
    assert t2.ok is True and "Caf\u00e9" in t2.full_text
    assert any("latin-1" in w for w in t2.warnings)


def test_cross_format_duplicate_hash_and_d3_chunk_schema() -> None:
    raw = "Section 7.2 Termination. Either party may terminate upon 30 days written notice."
    pdf_doc = LegalDocumentProcessor().process_bytes(_make_digital_pdf([raw]), "MSA.pdf")
    docx_doc = LegalDocumentProcessor().process_bytes(_make_docx_bytes(["  " + raw + "\n"]), "MSA.docx")
    txt_doc = LegalDocumentProcessor().process_bytes(raw.encode("utf-8"), "MSA.txt")

    # Cross-format normalized hashes MUST match each other AND Deliverable 3's normalizer
    assert pdf_doc.content_hash == docx_doc.content_hash == txt_doc.content_hash
    assert d3_normalize_text(pdf_doc.full_text) == d3_normalize_text(txt_doc.full_text)

    chunks = pdf_doc.to_document_chunks()
    assert len(chunks) == 1
    ch = chunks[0]
    assert isinstance(ch, DocumentChunk)
    assert ch.document_name == "MSA.pdf"
    assert ch.page_number == 1
    assert ch.clause_id == "7.2"
    assert ch.metadata["doc_hash"] == pdf_doc.content_hash
    assert ch.metadata["extraction_method"] == "digital"


def test_is_scanned_page_heuristic() -> None:
    assert is_scanned_page("") is True
    assert is_scanned_page("tiny", has_images=True, min_chars_per_page=40) is True
    assert is_scanned_page("This is plenty of embedded digital text on a legal contract page.", has_images=True) is False


@pytest.mark.skipif(
    not is_tesseract_available(),
    reason="System Tesseract OCR binary is not installed on this machine.",
)
def test_real_tesseract_ocr_on_scanned_pdf() -> None:
    pdf = _make_mixed_pdf(
        "Section 1.1 Digital Page. This page contains embedded digital text long enough to skip OCR.",
        "CONFIDENTIAL 30 DAYS",
    )
    doc = LegalDocumentProcessor(enable_ocr=True).process_bytes(pdf, "RealOCR.pdf")
    assert doc.ok is True
    assert doc.ocr_pages == [2]
    assert doc.pages[1].extraction_method == "ocr"
    assert "30" in doc.pages[1].text


def test_missing_file_returns_error(tmp_path: Path) -> None:
    res = LegalDocumentProcessor().process_file(tmp_path / "missing.pdf")
    assert res.ok is False and res.error is not None
