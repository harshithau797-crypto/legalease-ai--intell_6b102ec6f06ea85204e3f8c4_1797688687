"""Automated offline tests for the reusable PDF/DOCX/TXT ingestion module."""

from __future__ import annotations

import io
from pathlib import Path

from docx import Document

from legalease_rag import (
    ChromaRetriever,
    DocumentIngestor,
    LocalOfflineEmbeddingFunction,
)


def _make_minimal_pdf_bytes(pages: list[list[str]]) -> bytes:
    objects: list[bytes] = []
    page_nums = [4 + 2 * i for i in range(len(pages))]
    content_nums = [5 + 2 * i for i in range(len(pages))]
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    kids = " ".join(f"{n} 0 R" for n in page_nums)
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>\nendobj\n".encode())
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
    for lines, p_num, c_num in zip(pages, page_nums, content_nums):
        stream = ["BT", "/F1 11 Tf", "50 750 Td", "16 TL"]
        for line in lines:
            esc = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream.append(f"({esc}) Tj T*")
        stream.append("ET")
        sbytes = "\n".join(stream).encode("latin-1")
        objects.append(
            f"{p_num} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {c_num} 0 R >>\nendobj\n".encode()
        )
        objects.append(
            f"{c_num} 0 obj\n<< /Length {len(sbytes)} >>\nstream\n".encode()
            + sbytes
            + b"\nendstream\nendobj\n"
        )
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode())
    buf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    )
    return bytes(buf)


def _make_docx_bytes(paragraphs: list[str]) -> bytes:
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_ingestor(tmp_path: Path, name: str = "ingest_test") -> DocumentIngestor:
    retriever = ChromaRetriever.from_persistent_path(
        tmp_path / "chroma",
        name,
        embedding_function=LocalOfflineEmbeddingFunction(dimension=128),
    )
    return DocumentIngestor(retriever=retriever)


def test_ingest_pdf_docx_txt_and_metadata(tmp_path: Path) -> None:
    ingestor = _make_ingestor(tmp_path)

    pdf_bytes = _make_minimal_pdf_bytes([
        ["Section 4.1 Confidentiality. Keep information confidential for three years."],
        ["Section 7.2 Termination. Either party may terminate on 30 days written notice."],
    ])
    pdf_res = ingestor.ingest_bytes(pdf_bytes, "Contract.pdf")
    assert pdf_res.ok and pdf_res.chunks_created == 2 and pdf_res.chunks_ingested == 2

    docx_bytes = _make_docx_bytes([
        "Clause 2.1 Payment. Customer shall pay invoices within 15 days.",
        "Clause 9.1 Governing Law. Governed by California law.",
    ])
    docx_res = ingestor.ingest_bytes(docx_bytes, "Terms.docx")
    assert docx_res.ok and docx_res.chunks_created == 2 and docx_res.chunks_ingested == 2

    txt_bytes = b"Article 1 Purpose.\nThis agreement establishes a mutual partnership.\nArticle 2 Duration.\nValid for 2 years."
    txt_res = ingestor.ingest_bytes(txt_bytes, "Memo.txt")
    assert txt_res.ok and txt_res.chunks_created == 2 and txt_res.chunks_ingested == 2

    assert ingestor.retriever.count() == 6

    top_pdf = ingestor.retriever.retrieve("termination 30 days notice", n_results=1)[0]
    assert top_pdf.document_name == "Contract.pdf"
    assert top_pdf.page_number == 2
    assert top_pdf.clause_id == "7.2"

    top_docx = ingestor.retriever.retrieve("pay invoices 15 days", n_results=1)[0]
    assert top_docx.document_name == "Terms.docx"
    assert top_docx.clause_id == "2.1"


def test_duplicate_document_is_skipped(tmp_path: Path) -> None:
    ingestor = _make_ingestor(tmp_path, name="dup_test")
    content = b"Section 1.1 Notice. Thirty days notice is required to cancel."

    first = ingestor.ingest_bytes(content, "Notice.txt")
    second = ingestor.ingest_bytes(content, "Notice_copy.txt")

    assert first.ok and first.chunks_ingested == 1 and not first.duplicate_skipped
    assert second.ok and second.duplicate_skipped and second.chunks_ingested == 0
    assert ingestor.retriever.count() == 1


def test_empty_invalid_and_unsupported_documents(tmp_path: Path) -> None:
    ingestor = _make_ingestor(tmp_path, name="err_test")

    assert not ingestor.ingest_bytes(b"", "empty.txt").ok
    assert not ingestor.ingest_bytes(b"   \n\t  ", "blank.txt").ok
    assert not ingestor.ingest_bytes(b"a,b\n1,2", "data.csv").ok
    assert not ingestor.ingest_bytes(b"not a real pdf", "bad.pdf").ok
    assert not ingestor.ingest_bytes(b"not a real docx", "bad.docx").ok
    assert not ingestor.ingest_file(tmp_path / "does_not_exist.pdf").ok
    assert ingestor.retriever.count() == 0
