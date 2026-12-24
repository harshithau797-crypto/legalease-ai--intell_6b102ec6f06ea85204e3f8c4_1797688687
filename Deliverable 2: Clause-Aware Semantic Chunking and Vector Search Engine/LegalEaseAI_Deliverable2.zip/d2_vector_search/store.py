"""Isolated persistent ChromaDB vector store and semantic search API for Deliverable 2.

Defaults strictly to `chroma_db_d2/` and collection `legalease_d2_minilm384`
so it NEVER collides with Deliverable 3/4's 3072-dim `chroma_db/legalease_documents`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import chromadb
from pydantic import BaseModel, Field

from d2_vector_search.chunker import LegalChunk
from d2_vector_search.embeddings import (
    DEFAULT_MODEL_NAME,
    SentenceTransformerEmbeddingFunction,
)

DEFAULT_D2_PERSIST_DIR = "chroma_db_d2"
DEFAULT_D2_COLLECTION_NAME = "legalease_d2_minilm384"


class SearchHit(BaseModel):
    """Single semantic similarity search result with cosine similarity score."""

    chunk_id: str
    text: str
    score: float = Field(description="Cosine similarity score in [-1, 1] (higher is better).")
    distance: float
    document_name: str
    page_number: Optional[int] = None
    article_id: Optional[str] = None
    section_heading: Optional[str] = None
    clause_id: Optional[str] = None
    chunk_index: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_document_chunk(self) -> Any:
        """Convert to `legalease_rag.DocumentChunk` for seamless D3/D4 integration."""
        from legalease_rag.schemas import DocumentChunk

        return DocumentChunk(
            chunk_id=self.chunk_id,
            text=self.text,
            document_name=self.document_name,
            page_number=self.page_number,
            clause_id=self.clause_id,
            score=self.score,
            metadata=self.metadata,
        )


class LegalVectorStore:
    """Persistent cosine-similarity ChromaDB vector store for 384-dim D2 embeddings."""

    def __init__(
        self,
        persist_dir: str | Path = DEFAULT_D2_PERSIST_DIR,
        collection_name: str = DEFAULT_D2_COLLECTION_NAME,
        *,
        embedding_function: Optional[Any] = None,
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_function = embedding_function or SentenceTransformerEmbeddingFunction(
            model_name=model_name
        )
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return int(self.collection.count())

    def has_document_hash(self, doc_hash: str) -> bool:
        if not doc_hash:
            return False
        res = self.collection.get(where={"doc_hash": doc_hash}, limit=1)
        return bool(res.get("ids"))

    def add_chunks(
        self,
        chunks: list[LegalChunk],
        *,
        skip_duplicates: bool = True,
    ) -> dict[str, int]:
        """Upsert `LegalChunk` objects, skipping duplicate `doc_hash` documents if enabled."""
        if not chunks:
            return {"inserted": 0, "skipped_duplicates": 0}

        to_insert: list[LegalChunk] = []
        skipped = 0
        checked_hashes: dict[str, bool] = {}

        for ch in chunks:
            if skip_duplicates and ch.doc_hash:
                if ch.doc_hash not in checked_hashes:
                    checked_hashes[ch.doc_hash] = self.has_document_hash(ch.doc_hash)
                if checked_hashes[ch.doc_hash]:
                    skipped += 1
                    continue
            to_insert.append(ch)

        if to_insert:
            self.collection.upsert(
                ids=[c.chunk_id for c in to_insert],
                documents=[c.text for c in to_insert],
                metadatas=[c.to_chroma_metadata() for c in to_insert],
            )
        return {"inserted": len(to_insert), "skipped_duplicates": skipped}

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        min_score: Optional[float] = None,
        where: Optional[dict[str, Any]] = None,
    ) -> list[SearchHit]:
        """Semantic similarity search returning hits ranked by descending cosine score."""
        if not query.strip() or self.count() == 0:
            return []
        kwargs: dict[str, Any] = {
            "query_texts": [query],
            "n_results": min(top_k, self.count()),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        raw = self.collection.query(**kwargs)
        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        hits: list[SearchHit] = []
        for idx, cid in enumerate(ids):
            dist = float(dists[idx]) if idx < len(dists) else 1.0
            score = round(1.0 - dist, 4)  # cosine similarity = 1 - cosine distance
            if min_score is not None and score < min_score:
                continue
            meta = metas[idx] if idx < len(metas) and isinstance(metas[idx], dict) else {}
            page = meta.get("page_number")
            hits.append(
                SearchHit(
                    chunk_id=str(cid),
                    text=str(docs[idx] or "") if idx < len(docs) else "",
                    score=score,
                    distance=round(dist, 4),
                    document_name=str(meta.get("document_name") or "Unknown document"),
                    page_number=int(page) if isinstance(page, int) and page >= 1 else None,
                    article_id=str(meta["article_id"]) if meta.get("article_id") else None,
                    section_heading=str(meta["section_heading"]) if meta.get("section_heading") else None,
                    clause_id=str(meta["clause_id"]) if meta.get("clause_id") else None,
                    chunk_index=int(meta.get("chunk_index", 0)),
                    metadata=dict(meta),
                )
            )
        return hits

    def retrieve_context(
        self,
        query: str,
        *,
        top_k: int = 3,
        neighbor_window: int = 1,
        where: Optional[dict[str, Any]] = None,
    ) -> list[SearchHit]:
        """Retrieve top semantic hits plus adjacent clause neighbors from the same document."""
        primary = self.search(query, top_k=top_k, where=where)
        if neighbor_window <= 0 or not primary:
            return primary

        collected: dict[str, SearchHit] = {h.chunk_id: h for h in primary}
        for hit in primary:
            indices = [
                hit.chunk_index + delta
                for delta in range(-neighbor_window, neighbor_window + 1)
                if delta != 0 and hit.chunk_index + delta >= 1
            ]
            if not indices:
                continue
            neighbors = self.collection.get(
                where={
                    "$and": [
                        {"document_name": hit.document_name},
                        {"chunk_index": {"$in": indices}},
                    ]
                },
                include=["documents", "metadatas"],
            )
            n_ids = neighbors.get("ids") or []
            n_docs = neighbors.get("documents") or []
            n_metas = neighbors.get("metadatas") or []
            for idx, n_cid in enumerate(n_ids):
                if n_cid in collected:
                    continue
                meta = n_metas[idx] if idx < len(n_metas) and isinstance(n_metas[idx], dict) else {}
                page = meta.get("page_number")
                collected[str(n_cid)] = SearchHit(
                    chunk_id=str(n_cid),
                    text=str(n_docs[idx] or "") if idx < len(n_docs) else "",
                    score=0.0,
                    distance=1.0,
                    document_name=str(meta.get("document_name") or hit.document_name),
                    page_number=int(page) if isinstance(page, int) and page >= 1 else None,
                    article_id=str(meta["article_id"]) if meta.get("article_id") else None,
                    section_heading=str(meta["section_heading"]) if meta.get("section_heading") else None,
                    clause_id=str(meta["clause_id"]) if meta.get("clause_id") else None,
                    chunk_index=int(meta.get("chunk_index", 0)),
                    metadata=dict(meta),
                )

        return sorted(collected.values(), key=lambda h: (h.document_name, h.chunk_index))
