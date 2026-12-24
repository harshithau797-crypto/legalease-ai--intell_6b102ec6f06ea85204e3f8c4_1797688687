"""Automated tests for Deliverable 2 (d2_vector_search).

Clearly separates fast mocked/unit tests from the real `all-MiniLM-L6-v2`
384-dimensional semantic ranking test.
"""

from __future__ import annotations

import gc
import math
from pathlib import Path

import pytest

from d2_vector_search import (
    DEFAULT_D2_COLLECTION_NAME,
    EXPECTED_EMBEDDING_DIM,
    ClauseAwareChunker,
    LegalVectorStore,
    SentenceTransformerEmbeddingFunction,
    compute_content_hash,
)
from legalease_rag import DocumentChunk


class Fake384Encoder:
    """Deterministic 384-dim mock encoder for offline unit tests."""

    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False):
        vocab = ("terminate", "notice", "payment", "invoice", "confidential", "liability")
        out = []
        for text in texts:
            lower = text.lower()
            vec = [0.0] * EXPECTED_EMBEDDING_DIM
            for i, word in enumerate(vocab):
                vec[i] = float(lower.count(word))
            if not any(vec):
                vec[0] = 0.01
            if normalize_embeddings:
                norm = math.sqrt(sum(v * v for v in vec))
                vec = [v / norm for v in vec]
            out.append(vec)
        return out


def test_chunker_segments_articles_clauses_headings_and_subclauses() -> None:
    text = (
        "ARTICLE I GENERAL TERMS\n"
        "CONFIDENTIALITY\n"
        "Section 1.1 Scope. The Receiving Party shall protect all Confidential Information.\n"
        "Clause 1.2 Exceptions. Protection does not apply when:\n"
        "(a) the information is already public through no fault of the Receiving Party;\n"
        "(b) the information is independently developed without reference to Confidential Information.\n"
        "ARTICLE II TERMINATION\n"
        "Section 2.1 Convenience. Either party may terminate upon thirty (30) days written notice."
    )
    chunker = ClauseAwareChunker(max_chunk_chars=160, overlap_chars=25)
    chunks = chunker.chunk_pages([(3, text)], "Master_Agreement.pdf")

    assert len(chunks) >= 4
    assert any(c.article_id == "ARTICLE I" for c in chunks)
    assert any(c.article_id == "ARTICLE II" for c in chunks)
    assert any(c.clause_id == "1.1" for c in chunks)
    assert any(c.clause_id == "1.2" for c in chunks)
    assert any(c.clause_id == "2.1" for c in chunks)
    assert all(c.page_number == 3 for c in chunks)
    assert all(c.document_name == "Master_Agreement.pdf" for c in chunks)
    assert all(isinstance(c.to_document_chunk(), DocumentChunk) for c in chunks)


def test_mocked_store_duplicates_persistence_and_neighbor_context(tmp_path: Path) -> None:
    store_dir = tmp_path / "chroma_mock"
    ef = SentenceTransformerEmbeddingFunction(model=Fake384Encoder())
    chunker = ClauseAwareChunker(max_chunk_chars=500, overlap_chars=50)

    text = (
        "Section 1.1 Payment. Customer pays each invoice within 15 days.\n"
        "Section 1.2 Termination. Either party may terminate with 30 days notice.\n"
        "Section 1.3 Liability. Liability is capped at fees paid."
    )
    chunks = chunker.chunk_pages([(2, text)], "MSA.pdf")
    store = LegalVectorStore(persist_dir=store_dir, collection_name=DEFAULT_D2_COLLECTION_NAME, embedding_function=ef)

    r1 = store.add_chunks(chunks, skip_duplicates=True)
    r2 = store.add_chunks(chunks, skip_duplicates=True)
    assert r1["inserted"] == len(chunks) and r1["skipped_duplicates"] == 0
    assert r2["inserted"] == 0 and r2["skipped_duplicates"] == len(chunks)
    assert store.count() == len(chunks)

    # Reopen persistent DB from disk
    del store
    gc.collect()
    reopened = LegalVectorStore(persist_dir=store_dir, collection_name=DEFAULT_D2_COLLECTION_NAME, embedding_function=ef)
    assert reopened.count() == len(chunks)

    hits = reopened.search("terminate notice", top_k=1, min_score=0.5)
    assert len(hits) == 1
    assert hits[0].clause_id == "1.2"
    assert hits[0].page_number == 2
    assert isinstance(hits[0].to_document_chunk(), DocumentChunk)

    ctx = reopened.retrieve_context("terminate notice", top_k=1, neighbor_window=1)
    assert len(ctx) >= 2  # Hit + adjacent neighbor clauses


def test_dimension_guard_rejects_wrong_dim() -> None:
    class BadEncoder:
        def encode(self, texts, **kwargs):
            return [[0.1, 0.2, 0.3] for _ in texts]

    ef = SentenceTransformerEmbeddingFunction(model=BadEncoder())
    with pytest.raises(ValueError, match="Expected 384-dim"):
        ef(["test clause"])


def test_real_all_minilm_l6_v2_384_dim_and_semantic_ranking(tmp_path: Path) -> None:
    """REAL MODEL TEST: downloads/loads all-MiniLM-L6-v2 and verifies 384-dim ranking."""
    pytest.importorskip("sentence_transformers")

    ef = SentenceTransformerEmbeddingFunction()
    vecs = ef(["Either party may terminate upon thirty days written notice."])
    assert len(vecs) == 1
    assert len(vecs[0]) == EXPECTED_EMBEDDING_DIM == 384

    store_dir = tmp_path / "chroma_real_d2"
    store = LegalVectorStore(
        persist_dir=store_dir,
        collection_name=DEFAULT_D2_COLLECTION_NAME,
        embedding_function=ef,
    )
    chunker = ClauseAwareChunker()
    chunks = chunker.chunk_pages(
        [
            (1, "Section 3.1 Payment Terms. All invoices are payable net 30 days in USD."),
            (2, "Section 7.2 Termination Notice. Either party may cancel this contract with 15 days prior written notice."),
            (3, "Section 9.1 Confidentiality. Receiving party must protect non-public trade secrets for three years."),
        ],
        "Real_MSA.pdf",
    )
    res = store.add_chunks(chunks)
    assert res["inserted"] == 3
    assert store.has_document_hash(compute_content_hash(" ".join(c.text for c in chunks))) is False or store.count() == 3

    hits = store.search("How much advance notice is required to cancel the agreement?", top_k=3)
    assert len(hits) == 3
    assert hits[0].clause_id == "7.2"
    assert hits[0].page_number == 2
    assert hits[0].score > hits[1].score
