# Deliverable 1: Legal Document Ingestion and OCR Processing Module

Standalone, modular document ingestion and selective OCR package for **LegalEase AI**. Keeps Deliverables 3 (`legalease_rag/`) and 4 (`app.py`, `d4_analysis.py`) completely untouched while exposing a drop-in adapter (`ProcessedDocument.to_document_chunks()`).

## Features
- **PyMuPDF (`fitz`) PDF extraction** preserving original 1-based page numbers.
- **Automatic scanned-page detection** (text-density + embedded image check).
- **Selective Tesseract OCR** — runs OCR **only** on scanned pages, supporting mixed digital + scanned PDFs.
- **DOCX extraction (`python-docx`)** — extracts paragraphs and table rows in order.
- **TXT extraction** — handles `utf-8-sig`, `utf-8`, `utf-16`, and `latin-1` fallback.
- **File validation** — checks empty payloads, file size limits, allowed extensions (`.pdf`, `.docx`, `.txt`), PDF `%PDF-` header, and DOCX ZIP header.
- **Cross-format duplicate detection** — `normalize_text()` + SHA-256 `content_hash` matching Deliverable 3 (`legalease_rag/ingestion.py`).
- **Graceful OCR fallback** — warns clearly instead of crashing if the system Tesseract binary is not installed.

## Setup
```powershell
.venv\Scripts\pip.exe install -r d1_ingestion\requirements-d1.txt
```

To enable **real OCR** for scanned PDFs on Windows, install Tesseract OCR locally (e.g. `winget install UB-Mannheim.TesseractOCR`) or set `TESSERACT_CMD` to the path of `tesseract.exe`.

## Usage
```python
from d1_ingestion import LegalDocumentProcessor

processor = LegalDocumentProcessor()
doc = processor.process_file("contract.pdf")
if doc.ok:
    chunks = doc.to_document_chunks()  # Returns legalease_rag.DocumentChunk list
```

## Testing
```powershell
.venv\Scripts\python.exe -m pytest tests\test_d1_ingestion.py -v
```
