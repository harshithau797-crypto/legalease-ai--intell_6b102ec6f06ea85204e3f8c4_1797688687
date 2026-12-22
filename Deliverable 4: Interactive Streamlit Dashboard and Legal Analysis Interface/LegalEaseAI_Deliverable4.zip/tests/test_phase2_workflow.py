"""Phase 2 tests for d4_analysis.py nine-stage workflow orchestration (mocked LLM calls)."""

from __future__ import annotations

import json
from pathlib import Path

from d4_analysis import run_nine_stage_workflow
from legalease_rag import (
    BaseLLMProvider,
    ChromaRetriever,
    DocumentChunk,
    DocumentIngestor,
    GroundedRAGEngine,
    LocalOfflineEmbeddingFunction,
    RAGConfig,
    RateLimitError,
)


class ScriptedProvider(BaseLLMProvider):
    provider_name = "mock"
    model_name = "mock-gemini"

    def __init__(self, fail_on_substring: str | None = None) -> None:
        self.calls: list[str] = []
        self.fail_on_substring = fail_on_substring

    def generate(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
    ) -> str:
        self.calls.append(system_instruction)
        if self.fail_on_substring and self.fail_on_substring in system_instruction:
            raise RateLimitError("Rate limit (429)", status_code=429)

        if "Extract Obligations" in system_instruction:
            return json.dumps({
                "insufficient_context": False,
                "obligations": [
                    {
                        "party": "Vendor",
                        "description": "Provide notice before termination.",
                        "citations": [{"chunk_id": "c1", "quote": "30 days written notice"}],
                    }
                ],
            })
        if "Document Summarization" in system_instruction:
            return json.dumps({
                "answer": "This agreement covers confidentiality and 30-day termination notice.",
                "insufficient_context": False,
                "confidence": "high",
                "citations": [{"chunk_id": "c1", "quote": "30 days written notice"}],
            })
        if "Extract Deadlines" in system_instruction:
            return json.dumps({
                "insufficient_context": False,
                "deadlines": [
                    {
                        "event": "Termination notice period",
                        "date_text": "30 days written notice",
                        "iso_date": None,
                        "citations": [{"chunk_id": "c1", "quote": "30 days written notice"}],
                    }
                ],
            })
        if "Classify Attention Points" in system_instruction:
            return json.dumps({
                "insufficient_context": False,
                "attention_points": [
                    {
                        "category": "Termination and Cancellation Risk",
                        "severity": "Low",
                        "clause_text": "Either party may terminate on 30 days written notice.",
                        "simple_explanation": "Standard 30-day notice period.",
                        "reason": "Requires planning transition within 30 days.",
                        "suggested_action": "Confirm transition SLA.",
                        "citations": [{"chunk_id": "c1", "quote": "30 days written notice"}],
                    }
                ],
            })
        return json.dumps({"answer": "ok", "insufficient_context": True, "confidence": "low", "citations": []})


def _make_store(tmp_path: Path, name: str = "wf_test") -> tuple[ChromaRetriever, DocumentIngestor, list[DocumentChunk]]:
    retriever = ChromaRetriever.from_persistent_path(
        tmp_path / "chroma",
        name,
        embedding_function=LocalOfflineEmbeddingFunction(dimension=128),
    )
    ingestor = DocumentIngestor(retriever=retriever)
    chunk = DocumentChunk(
        chunk_id="c1",
        text="Section 7.2 Termination. Either party may terminate on 30 days written notice. Confidential data stays protected.",
        document_name="MSA.pdf",
        page_number=2,
        clause_id="7.2",
    )
    retriever.add_chunks([chunk])
    return retriever, ingestor, [chunk]


def test_full_nine_stage_workflow_completes_and_caches(tmp_path: Path) -> None:
    retriever, ingestor, chunks = _make_store(tmp_path)
    provider = ScriptedProvider()
    engine = GroundedRAGEngine(config=RAGConfig(provider="gemini", gemini_api_key="test"), provider=provider, retriever=retriever)
    cache = {}
    seen_statuses: list[tuple[int, str]] = []

    res1 = run_nine_stage_workflow(
        engine=engine,
        retriever=retriever,
        chunks=chunks,
        ingestor=ingestor,
        cache=cache,
        on_stage_update=lambda _, st: seen_statuses.append((st.stage_number, st.status)),
    )
    assert len(res1.stages) == 9
    assert res1.completed_count == 9
    assert res1.failed_count == 0
    assert res1.progress_fraction == 1.0
    assert res1.used_cache is False
    assert res1.parties == ["Vendor"]
    assert res1.indexed_chunk_count == 1
    assert "Termination and Cancellation Risk" in res1.clause_tags
    assert (1, "In Progress") in seen_statuses and (9, "Completed") in seen_statuses
    calls_first_run = len(provider.calls)
    assert calls_first_run == 4  # Obligations reused for Stage 3 & Stage 6!

    # Second run MUST hit cache with zero additional Gemini calls
    res2 = run_nine_stage_workflow(engine=engine, retriever=retriever, chunks=chunks, ingestor=ingestor, cache=cache)
    assert res2.used_cache is True
    assert len(provider.calls) == calls_first_run

    # force_refresh bypasses cache
    res3 = run_nine_stage_workflow(
        engine=engine, retriever=retriever, chunks=chunks, ingestor=ingestor, cache=cache, force_refresh=True
    )
    assert res3.used_cache is False
    assert len(provider.calls) > calls_first_run


def test_partial_failure_preserves_completed_stages_and_skips_caching(tmp_path: Path) -> None:
    retriever, ingestor, chunks = _make_store(tmp_path, name="wf_fail")
    provider = ScriptedProvider(fail_on_substring="Extract Deadlines")
    engine = GroundedRAGEngine(config=RAGConfig(provider="gemini", gemini_api_key="test"), provider=provider, retriever=retriever)
    cache = {}

    res = run_nine_stage_workflow(engine=engine, retriever=retriever, chunks=chunks, ingestor=ingestor, cache=cache)
    assert res.stages[0].status == "Completed"
    assert res.stages[4].status == "Completed"  # Executive brief preserved
    assert res.stages[5].status == "Completed"  # Obligations preserved
    assert res.stages[6].status == "Failed"     # Deadline extraction failed cleanly
    assert res.stages[6].error is not None
    assert res.stages[7].status == "Completed"  # Risk analysis still ran
    assert res.stages[8].status == "Completed"  # Vector index still verified
    assert res.failed_count == 1
    assert len(cache) == 0  # Failed run MUST NOT be cached


def test_duplicate_upload_inside_stage_1_is_skipped(tmp_path: Path) -> None:
    retriever = ChromaRetriever.from_persistent_path(
        tmp_path / "chroma_dup", "wf_dup", embedding_function=LocalOfflineEmbeddingFunction(dimension=128)
    )
    ingestor = DocumentIngestor(retriever=retriever)
    content = b"Section 7.2 Termination. Either party may terminate on 30 days written notice."
    ingestor.ingest_bytes(content, "Original.txt")
    chunks = [DocumentChunk(chunk_id="c1", text=content.decode("utf-8"), document_name="Original.txt")]

    provider = ScriptedProvider()
    engine = GroundedRAGEngine(config=RAGConfig(provider="gemini", gemini_api_key="test"), provider=provider, retriever=retriever)
    res = run_nine_stage_workflow(
        engine=engine,
        retriever=retriever,
        chunks=chunks,
        ingestor=ingestor,
        uploaded_files=[("Duplicate.txt", content)],
    )
    assert res.stages[0].status == "Completed"
    assert res.ingestion_results[0].duplicate_skipped is True
    assert "duplicate" in res.stages[0].detail.lower()


def test_empty_chunks_fail_stage_1_cleanly(tmp_path: Path) -> None:
    retriever = ChromaRetriever.from_persistent_path(
        tmp_path / "chroma_empty", "wf_empty", embedding_function=LocalOfflineEmbeddingFunction(dimension=128)
    )
    provider = ScriptedProvider()
    engine = GroundedRAGEngine(config=RAGConfig(provider="gemini", gemini_api_key="test"), provider=provider, retriever=retriever)
    res = run_nine_stage_workflow(engine=engine, retriever=retriever, chunks=[])
    assert res.stages[0].status == "Failed"
    assert res.completed_count == 0
    assert len(provider.calls) == 0
