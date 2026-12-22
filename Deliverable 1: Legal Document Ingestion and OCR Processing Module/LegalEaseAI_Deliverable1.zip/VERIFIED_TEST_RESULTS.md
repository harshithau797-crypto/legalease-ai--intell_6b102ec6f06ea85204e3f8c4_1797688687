# Deliverable 1 — Verified Test Results

- **Tesseract OCR Binary:** `C:\Program Files\Tesseract-OCR\tesseract.exe` (`tesseract v5.4.0.20240606`)
- **Full Pytest Suite:** `57 passed, 0 failed, 0 skipped` in `8.02s`
  - Includes real OCR test: `tests/test_d1_ingestion.py::test_real_tesseract_ocr_on_scanned_pdf` — **PASSED**
  - Includes all Deliverable 1, 3, and 4 regression tests.
- **Real OCR Verification:**
  - Pure scanned PDF (2 pages): `OK=True`, `OCR_PAGES=[1, 2]`
    - `p.1 [ocr]`: `Section 1.1 Payment. Net 30 days.`
    - `p.2 [ocr]`: `Section 7.2 Termination. 15 days notice.`
  - Mixed PDF (digital p.1 + scanned p.2): `OK=True`, `OCR_PAGES=[2]`
    - `p.1 [digital]`: `Section 2.1 Digital Clause. This page contains embedded digital text long enough to skip OCR.`
    - `p.2 [ocr]`: `Section 9.1 Confidentiality. Three years.`
- **Streamlit AppTest (all 10 views after integration):** `ALL_10_VIEWS_AFTER_D1_INTEGRATION_OK` (zero exceptions)
- **Deliverable 3 Integrity (`legalease_rag/` vs commit `ffec87a`):** `D3_FILES_CHECKED=15`, `D3_DIFFS=[]`
