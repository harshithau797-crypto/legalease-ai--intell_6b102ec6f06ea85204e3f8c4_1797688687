"""ChromaDB retrieval and persistent storage adapter for LegalEase AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from legalease_rag.schemas import DocumentChunk


def _sanitize_metadata(chunk: DocumentChunk) -> dict[str, str | int | float | bool]:
    """Keep ChromaDB-compatible scalar metadata while preserving core citation fields."""
    meta: dict[str, str | int | float | bool] = {}
    for key, value in chunk.metadata.items():
        if isinstance(value, (str, int, float, bool)):
            meta[str(key)] = value
    if chunk.document_name is not None:
        meta["document_name"] = chunk.document_name.strip()
    if chunk.page_number is not None:
        meta["page_number"] = int(chunk.page_number)
    if chunk.clause_id is not None:
        meta["clause_id"] = chunk.clause_id.strip()
    return meta


class ChromaRetriever:
    """Connects a ChromaDB collection (ephemeral or persistent) to `GroundedRAGEngine`."""

    def __init__(self, collection: Any) -> None:
        if collection is None or not hasattr(collection, "query"):
            raise ValueError("collection must be a ChromaDB collection exposing a .query() method.")
        self.collection = collection

    @classmethod
    def from_persistent_path(
        cls,
        path: str | Path,
        collection_name: str,
        *,
        embedding_function: Optional[Any] = None,
        create_if_missing: bool = True,
    ) -> "ChromaRetriever":
        """Open or create a persistent ChromaDB collection on disk."""
        try:
            import chromadb  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "chromadb is not installed in this environment. "
                "Install it with: pip install chromadb"
            ) from exc

        persist_dir = Path(path)
        persist_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(persist_dir))
        kwargs: dict[str, Any] = {"name": collection_name}
        if embedding_function is not None:
            kwargs["embedding_function"] = embedding_function

        if create_if_missing:
            collection = client.get_or_create_collection(**kwargs)
        else:
            collection = client.get_collection(**kwargs)
        return cls(collection=collection)

    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Upsert `DocumentChunk` records with preserved document/page/clause metadata."""
        if not chunks:
            return 0
        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [_sanitize_metadata(c) for c in chunks]
        if hasattr(self.collection, "upsert"):
            self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        else:
            self.collection.add(ids=ids, documents=documents, metadatas=metadatas)
        return len(chunks)

    def count(self) -> int:
        """Return the number of stored chunks in the collection."""
        return int(self.collection.count())

    def retrieve(
        self,
        query: str,
        *,
        n_results: int = 5,
        where: Optional[dict[str, Any]] = None,
    ) -> list[DocumentChunk]:
        """Query the collection and return normalized `DocumentChunk` objects."""
        kwargs: dict[str, Any] = {
            "query_texts": [query],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        raw = self.collection.query(**kwargs)
        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        chunks: list[DocumentChunk] = []
        for idx, chunk_id in enumerate(ids):
            text = docs[idx] if idx < len(docs) and docs[idx] is not None else ""
            meta = metas[idx] if idx < len(metas) and isinstance(metas[idx], dict) else {}
            dist = dists[idx] if idx < len(dists) else None

            page_val = meta.get("page_number", meta.get("page"))
            page_number: Optional[int] = None
            if isinstance(page_val, int) and page_val >= 1:
                page_number = page_val
            elif isinstance(page_val, str) and page_val.isdigit() and int(page_val) >= 1:
                page_number = int(page_val)

            doc_name = meta.get("document_name") or meta.get("source")
            clause_id = meta.get("clause_id") or meta.get("clause")
            score = round(1.0 / (1.0 + float(dist)), 4) if isinstance(dist, (int, float)) and dist >= 0 else None

            chunks.append(
                DocumentChunk(
                    chunk_id=str(chunk_id),
                    text=str(text),
                    document_name=str(doc_name) if doc_name else None,
                    page_number=page_number,
                    clause_id=str(clause_id) if clause_id else None,
                    score=score,
                    metadata=dict(meta),
                )
            )
        return chunks
