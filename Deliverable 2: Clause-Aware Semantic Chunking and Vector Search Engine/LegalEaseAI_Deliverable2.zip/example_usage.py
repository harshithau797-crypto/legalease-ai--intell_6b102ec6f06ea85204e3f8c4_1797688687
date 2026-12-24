"""Example usage for Deliverable 2: clause-aware chunking and semantic search."""

from d2_vector_search import ClauseAwareChunker, LegalVectorStore

SAMPLE_AGREEMENT = [
    (1, """ARTICLE I GENERAL PROVISIONS
PAYMENT TERMS
Section 1.1 Invoices. Client shall pay all undisputed invoices within thirty (30) days of receipt."""),
    (2, """ARTICLE II TERMINATION
Clause 2.1 Termination for Convenience. Either party may terminate this Agreement upon fifteen (15) days prior written notice.
(a) Accrued fees remain payable through the termination date.
(b) Confidential Information must be returned or destroyed within ten (10) days."""),
]

if __name__ == "__main__":
    chunker = ClauseAwareChunker(max_chunk_chars=1000, overlap_chars=150)
    chunks = chunker.chunk_pages(SAMPLE_AGREEMENT, "Sample_Agreement.pdf")
    print(f"Created {len(chunks)} clause-aware chunks")

    store = LegalVectorStore()  # Uses isolated chroma_db_d2 / legalease_d2_minilm384
    result = store.add_chunks(chunks, skip_duplicates=True)
    print(f"Ingest result: {result} (total stored: {store.count()})")

    hits = store.search("How much advance notice is required to cancel?", top_k=2)
    for hit in hits:
        print(f"[{hit.score:.3f}] {hit.document_name} p.{hit.page_number} Clause {hit.clause_id}: {hit.text[:80]}...")
