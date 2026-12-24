# Deliverable 2: Clause-Aware Semantic Chunking and Vector Search Engine

Standalone module providing clause-aware legal segmentation, **384-dimensional dense embeddings** via `sentence-transformers/all-MiniLM-L6-v2`, persistent ChromaDB cosine-similarity vector storage, and neighbor-aware context retrieval.

Uses its own isolated persistent store (**`chroma_db_d2/`**, collection **`legalease_d2_minilm384`**) so it never collides with Deliverable 3/4's 3072-dim `chroma_db/legalease_documents`.

## Setup
```powershell
.venv\Scripts\pip.exe install torch sentence-transformers --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
.venv\Scripts\pip.exe install -r d2_vector_search\requirements-d2.txt
```

## Usage
```python
from d2_vector_search import ClauseAwareChunker, LegalVectorStore

chunker = ClauseAwareChunker(max_chunk_chars=1000, overlap_chars=150)
chunks = chunker.chunk_pages([(1, text)], "MSA_2026.pdf")

store = LegalVectorStore()  # chroma_db_d2 / legalease_d2_minilm384
store.add_chunks(chunks)

hits = store.search("termination notice period", top_k=3)
context = store.retrieve_context("termination notice period", top_k=2, neighbor_window=1)
```

## Testing
```powershell
.venv\Scripts\python.exe -m pytest tests\test_d2_vector_search.py -v
```
