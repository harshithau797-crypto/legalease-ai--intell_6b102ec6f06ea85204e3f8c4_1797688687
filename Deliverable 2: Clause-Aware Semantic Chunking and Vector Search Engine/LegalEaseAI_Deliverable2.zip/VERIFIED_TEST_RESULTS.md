# Deliverable 2 — Verified Test Results

- **Python:** `3.13.15` (same `.venv`, native `cp313-win_amd64` wheels)
- **Packages:** `torch==2.16.0+cpu`, `sentence-transformers==6.3.0`, `transformers==5.27.1`, `tokenizers==0.23.3`, `chromadb==1.5.9`
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (verified exact **384 dimensions**)
- **Isolated Store:** `chroma_db_d2/` / collection `legalease_d2_minilm384` (`hnsw:space="cosine"`)
- **Full Pytest Suite:** `61 passed, 0 failed, 0 skipped` in `89.72s`
  - **Mocked / Unit D2 Tests (3 passed):**
    - `test_chunker_segments_articles_clauses_headings_and_subclauses` — **PASSED**
    - `test_mocked_store_duplicates_persistence_and_neighbor_context` — **PASSED**
    - `test_dimension_guard_rejects_wrong_dim` — **PASSED**
  - **Real Model D2 Test (1 passed):**
    - `test_real_all_minilm_l6_v2_384_dim_and_semantic_ranking` — **PASSED** (`384` dims; ranked `Clause 7.2` Termination #1 for `"How much advance notice is required to cancel the agreement?"`)
  - **All 57 existing D1/D3/D4 regression tests:** **PASSED**
- **D3 Integrity Check:** `legalease_rag/` (`D3_FILES_CHECKED=15`, `D3_DIFFS=[]`); `chroma_db/legalease_documents` untouched (`count=3`, `dim=3072`).
