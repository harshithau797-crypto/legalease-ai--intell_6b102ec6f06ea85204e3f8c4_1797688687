# LegalEase AI — Deliverable 4: Interactive Streamlit Dashboard & Legal Analysis Interface

Premium editorial legal-tech dashboard built on the Stitch design system (**Deep Plum**, **Warm Ivory**, **Soft Lavender**, **Champagne Gold**), featuring **Lexora AI** as the flagship grounded RAG assistant.

Reuses the completed, untouched **Deliverable 3 (`legalease_rag/`)** backend powered by the Gemini API and persistent ChromaDB storage.

---

## Key Features (10 Views)

- **Workspace**
  1. **Overview:** Active matter header, real KPI metrics, Executive agreement brief, Priority findings, Contracting parties, Upcoming deadlines, and flagship **Ask Lexora** hero card.
  2. **Document upload:** Multi-file PDF, DOCX, and TXT upload with cross-format normalized duplicate detection and persistent upload feedback.
  3. **Analysis workflow:** Real **Nine-Stage Workflow** stepper (`d4_analysis.py`) with live progress, elapsed times, extraction logs, error isolation, and SHA-256 run caching.
- **Legal Analysis**
  4. **Clause analysis:** Filterable indexed clause cards with cached per-chunk plain-English explanations and expandable source evidence.
  5. **Obligation matrix:** Party-wise matrix table with party/keyword filters, verification counts, expandable evidence, and cross-referenced deadlines.
  6. **Deadline timeline:** Chronological timeline cards with `All` / `Exact dates only` / `Relative / undated` filters and citations.
  7. **Risk intelligence:** 7-category posture summary (no invented numeric scores), severity pill filters, and grounded finding cards.
  8. **Counsel questions:** Grounded pre-execution clarification questions with priority badges, editable counsel notes, and **resolved status persisted across server restarts** (`counsel_store.py` -> `data/counsel_state.json`, scoped by document + question ID).
- **AI Intelligence**
  9. **Lexora AI:** Flagship grounded conversational RAG assistant with active matter context bar, suggested questions, verified citation badges, insufficient-evidence indicators, and expandable pale-lavender **Source evidence** panels.
- **Export**
  10. **Reports:** Consolidated session report preview with Markdown and JSON downloads.

---

## Setup & Execution

```powershell
cd C:\LegalEaseAI
.venv\Scripts\pip.exe install -r legalease_rag\requirements-legalease.txt
```

Copy `legalease_rag\.env.example` to `.env` and set `GEMINI_API_KEY` and `GEMINI_MODEL=gemini-3.5-flash-lite`.

Run the dashboard:

```powershell
.venv\Scripts\streamlit.exe run app.py
```

Run the full automated test suite (offline, mocked APIs):

```powershell
.venv\Scripts\python.exe -m pytest tests\ -v
```