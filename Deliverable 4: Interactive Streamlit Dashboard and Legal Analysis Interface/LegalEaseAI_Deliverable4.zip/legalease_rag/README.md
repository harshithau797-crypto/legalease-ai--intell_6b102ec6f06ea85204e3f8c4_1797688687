# LegalEase AI — Grounded RAG + Gemini + Vertex AI Module

This self-contained module (`legalease_rag/`) implements grounded legal document analysis for **LegalEase AI** using the official `google-genai` Python SDK.

> **Workspace note:** This module is intentionally isolated inside `legalease_rag/` (with tests in `tests/test_legalease_rag.py`) so it does not modify or overwrite any existing SmartWattAI files in the repository.

---

## Features

1. **Dual Provider Support (`google-genai` SDK)**
   - **Gemini Developer API** (`LLM_PROVIDER=gemini`) using `GEMINI_API_KEY`.
   - **Google Cloud Vertex AI / Enterprise Agent Platform** (`LLM_PROVIDER=vertex`) using `enterprise=True` and Application Default Credentials (ADC).
   - Switch providers purely via `.env` without changing application code.
   - Exponential backoff retries on `429` rate limits and transient `5xx`/timeout errors, with typed exceptions (`RateLimitError`, `AuthenticationError`, `ConfigurationError`, `LLMProviderError`).
2. **Grounded RAG Engine**
   - Answers strictly from supplied `DocumentChunk` excerpts.
   - Uses `store=False` so legal document excerpts are handled statelessly.
   - Explicitly abstains (`insufficient_context=True`) when the context is empty, too short, or lacks the requested answer.
3. **Prompt Engineering & Prompt Injection Defense**
   - Reusable system prompts for `qa`, `explain_clause`, and `summarize`.
   - Wraps uploaded document text inside `<document_chunk>` XML delimiters, escapes closing-tag injection attempts, and treats document content strictly as untrusted data.
4. **Source Citations & Hallucination Prevention**
   - Returns verified `Citation` objects with `document_name`, `page_number`, `clause_id`, `chunk_id`, and supporting `quote`.
   - Rejects fabricated `chunk_id`s into `unverified_citations` (never returned as verified).
   - Canonicalizes citation metadata from the trusted retrieved chunks and handles missing metadata gracefully (`"Unknown document"`, `p. N/A`, `Clause N/A`).

---

## Architecture

```mermaid
flowchart LR
    R["Teammate Retriever\nlist[DocumentChunk]"] --> E["GroundedRAGEngine"]
    Q["User Question + RAGTask"] --> E
    E --> C{"Context\nSufficient?"}
    C -- No --> NF["RAGResponse\ninsufficient_context=True"]
    C -- Yes --> P["prompts.py\nXML-isolated prompts"]
    P --> F{"LLM_PROVIDER"}
    F -- gemini --> G["GeminiProvider\n(API Key)"]
    F -- vertex --> V["VertexAIProvider\n(ADC / GCP)"]
    G --> VAL["validators.py\nJSON + Citation Check"]
    V --> VAL
    VAL --> OUT["RAGResponse\n(answer + verified citations)"]
```

---

## Folder Structure

```text
legalease_rag/
├── __init__.py                   # Public exports
├── config.py                     # .env loader & RAGConfig
├── schemas.py                    # DocumentChunk, Citation, RAGRequest, RAGResponse, RAGTask
├── prompts.py                    # System prompts & injection-safe chunk formatting
├── validators.py                 # Context check, JSON parser, citation verifier
├── engine.py                     # GroundedRAGEngine orchestrator
├── providers/
│   ├── __init__.py
│   ├── base.py                   # BaseLLMProvider, retry logic, error classification
│   ├── gemini_provider.py        # Gemini Developer API adapter
│   ├── vertex_provider.py        # Google Cloud Vertex AI adapter
│   └── factory.py                # Provider switcher based on LLM_PROVIDER
├── .env.example                  # Environment variable template
├── requirements-legalease.txt    # Module dependencies
└── README.md                     # This file

tests/
└── test_legalease_rag.py         # Mocked unit tests (no API key required)
```

---

## Setup

### 1. Install Dependencies (in the existing `.venv`)

```powershell
.venv\Scripts\pip.exe install -r legalease_rag\requirements-legalease.txt
```

### 2. Configure Environment Variables

Copy `legalease_rag\.env.example` to `.env` in your project root and fill in your credentials (`.env` is already in `.gitignore`):

| Variable | Required For | Default | Description |
| --- | --- | --- | --- |
| `LLM_PROVIDER` | Always | `gemini` | `gemini` or `vertex` |
| `GEMINI_API_KEY` | `gemini` | — | Gemini Developer API key (also falls back to `GOOGLE_API_KEY`) |
| `GEMINI_MODEL` | `gemini` | `gemini-4-hydrogen` | Model name for Gemini Developer API |
| `GOOGLE_CLOUD_PROJECT` | `vertex` | — | GCP project ID |
| `GOOGLE_CLOUD_LOCATION` | `vertex` | `global` | GCP location (e.g., `global`, `us-central1`) |
| `VERTEX_MODEL` | `vertex` | `gemini-4-hydrogen` | Model name for Vertex AI |
| `RAG_TEMPERATURE` | Optional | `0.0` | Low temperature for factual grounding |
| `RAG_MAX_OUTPUT_TOKENS` | Optional | `1024` | Max tokens per response |
| `RAG_TIMEOUT_SECONDS` | Optional | `60` | Request timeout |
| `RAG_MAX_RETRIES` | Optional | `3` | Retry attempts for 429/5xx errors |
| `RAG_RETRY_BACKOFF_SECONDS` | Optional | `1.0` | Initial exponential backoff delay |
| `RAG_MIN_CONTEXT_CHARS` | Optional | `20` | Minimum text length before calling the LLM |

For Vertex AI (`LLM_PROVIDER=vertex`), authenticate locally using ADC:

```powershell
gcloud auth application-default login
```

---

## Teammate Integration Interface

```python
from legalease_rag import DocumentChunk, GroundedRAGEngine

# 1. Input from the retrieval module
chunks = [
    DocumentChunk(
        chunk_id="nda_p4_c7",
        text="Either party may terminate this Agreement upon thirty (30) days' prior written notice.",
        document_name="Mutual_NDA_2026.pdf",
        page_number=4,
        clause_id="7.2",
        score=0.91,
    )
]

# 2. Initialize once (reads LLM_PROVIDER and keys from .env)
engine = GroundedRAGEngine()

# 3a. Legal Q&A
qa_res = engine.answer_question("What is the termination notice period?", chunks)

# 3b. Simple-language clause explanation
exp_res = engine.explain_clause("Explain Clause 7.2 in simple English.", chunks)

# 3c. Document summarization
sum_res = engine.summarize_document(chunks)

# 4. Consume structured output in API / UI
print(qa_res.answer)
print("Grounded:", qa_res.is_grounded)
print("Insufficient context:", qa_res.insufficient_context)
for c in qa_res.citations:
    print(c.format_short(), "->", c.quote)
```

---

## Running Tests

Run the mocked unit tests using the existing `.venv` (no API key or network needed):

```powershell
.venv\Scripts\python.exe -m pytest tests\test_legalease_rag.py -v
```
