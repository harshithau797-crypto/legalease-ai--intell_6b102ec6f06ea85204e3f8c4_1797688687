# Deliverable 3: Grounded RAG and AI-Powered Legal Analysis Engine

**LegalEase AI** — Grounded Retrieval-Augmented Generation (RAG) and structured legal analysis module powered by the official `google-genai` SDK and persistent ChromaDB storage.

---

## Features

1. **Dual LLM Provider Support (`google-genai` SDK)**
   - **Gemini Developer API** (`LLM_PROVIDER=gemini`) using `GEMINI_API_KEY` (default model configurable via `GEMINI_MODEL`, verified with `gemini-3.5-flash-lite`).
   - **Google Cloud Vertex AI** (`LLM_PROVIDER=vertex`) using `enterprise=True` and Application Default Credentials (ADC).
   - Stateless requests (`store=False`), explicit timeouts, exponential backoff retries on `429`/`5xx`, and typed error classification (`RateLimitError`, `AuthenticationError`, `ConfigurationError`, `LLMProviderError`).
2. **Semantic Embeddings & Persistent ChromaDB Storage**
   - `GeminiEmbeddingFunction` (`gemini-embedding-001` via `client.models.embed_content`) for production semantic retrieval.
   - `LocalOfflineEmbeddingFunction` (deterministic L2-normalized token hashing) for offline/automated tests.
   - `ChromaRetriever` supporting persistent on-disk collections, scalar metadata sanitization, document filtering, and `DocumentChunk` normalization.
3. **Reusable Document Ingestion Helper (`legalease_rag/ingestion.py`)**
   - Supports PDF, DOCX, and TXT uploads (`pypdf` / `python-docx`).
   - Cross-format normalized text hashing (SHA-256) to skip duplicate documents across PDF/DOCX/TXT before invoking embedding APIs.
   - Preserves `document_name`, `page_number`, `clause_id`, and deterministic `chunk_id`.
4. **Grounded RAG Engine & Anti-Hallucination Safeguards**
   - Answers strictly from retrieved `<document_chunk>` excerpts (prompt-injection hardened with closing-tag escaping).
   - Detects insufficient context and explicitly abstains instead of inventing clauses, dates, or penalties.
   - Validates every citation against supplied retrieved chunks, canonicalizes metadata, and strips fabricated `chunk_id`s into `unverified_citations`.
   - Bounded retry on truncated/malformed JSON responses with safe trailing-comma cleanup and user-friendly error messages.
5. **Legal Analysis Capabilities**
   - Conversational Q&A with follow-up history (`engine.chat()` / `engine.answer_from_retriever()`).
   - Plain-language clause & legal terminology explanation (`engine.explain_clause()`).
   - Document summarization (`engine.summarize_document()`).
   - Party-wise obligation extraction (`engine.extract_obligations()`).
   - Chronological deadline extraction (`engine.extract_deadlines()`).
   - Configurable **7 legal risk categories** (`engine.classify_attention_points()`):
     1. Payment and Financial Risk
     2. Termination and Cancellation Risk
     3. Liability and Indemnification Risk
     4. Intellectual Property Risk
     5. Confidentiality and Data Privacy Risk
     6. Compliance and Regulatory Risk
     7. Dispute Resolution and Jurisdiction Risk

---

## Folder Structure

```text
Deliverable 3: Grounded RAG and AI-Powered Legal Analysis Engine/
├── legalease_rag/
│   ├── __init__.py
│   ├── config.py
│   ├── embeddings.py
│   ├── engine.py
│   ├── ingestion.py
│   ├── prompts.py
│   ├── retriever.py
│   ├── schemas.py
│   ├── validators.py
│   └── providers/
│       ├── __init__.py
│       ├── base.py
│       ├── factory.py
│       ├── gemini_provider.py
│       └── vertex_provider.py
├── tests/
│   ├── test_legalease_rag.py
│   ├── test_deliverable3.py
│   ├── test_chromadb_integration.py
│   ├── test_persistent_retrieval.py
│   ├── test_ingestion.py
│   └── test_bugfixes.py
├── .env.example
├── requirements.txt
├── info.txt
└── README.md
```

---

## Setup & Environment Variables

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure `.env`

Copy `.env.example` to `.env` and fill in your credentials (never commit `.env`):

| Variable | Required For | Default | Description |
| --- | --- | --- | --- |
| `LLM_PROVIDER` | Always | `gemini` | `gemini` or `vertex` |
| `GEMINI_API_KEY` | `gemini` | — | Gemini Developer API key |
| `GEMINI_MODEL` | `gemini` | `gemini-4-hydrogen` | Active Gemini model (e.g., `gemini-3.5-flash-lite`) |
| `GOOGLE_CLOUD_PROJECT` | `vertex` | — | GCP project ID |
| `GOOGLE_CLOUD_LOCATION` | `vertex` | `global` | GCP location |
| `VERTEX_MODEL` | `vertex` | `gemini-4-hydrogen` | Vertex AI model name |
| `EMBEDDING_PROVIDER` | Optional | `auto` | `auto`, `gemini`, or `offline` |
| `EMBEDDING_MODEL` | Optional | `gemini-embedding-001` | Embedding model name |
| `CHROMA_PERSIST_DIR` | Optional | `./chroma_db` | Local ChromaDB storage directory |
| `CHROMA_COLLECTION_NAME` | Optional | `legalease_documents` | ChromaDB collection name |
| `RAG_TEMPERATURE` | Optional | `0.0` | Generation temperature |
| `RAG_MAX_OUTPUT_TOKENS` | Optional | `4096` | Max output tokens per call |
| `RAG_TIMEOUT_SECONDS` | Optional | `60` | Request timeout in seconds |
| `RAG_MAX_RETRIES` | Optional | `3` | Retry attempts for 429/5xx |

---

## Quick Usage

```python
from legalease_rag import DocumentIngestor, GroundedRAGEngine, RAGConfig

cfg = RAGConfig.from_env()
ingestor = DocumentIngestor.from_config(cfg)
ingestor.ingest_file("sample_contract.pdf")

engine = GroundedRAGEngine(config=cfg, retriever=ingestor.retriever)
response = engine.answer_from_retriever("What is the termination notice period?", n_results=4)

print(response.answer)
for c in response.citations:
    print(c.format_short(), "->", c.quote)
```

---

## Running Tests

Run the full automated test suite offline (no API key or network calls required):

```bash
python -m pytest tests/ -v
```