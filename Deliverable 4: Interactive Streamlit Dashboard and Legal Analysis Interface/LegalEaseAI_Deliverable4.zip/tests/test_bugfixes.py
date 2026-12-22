"""Regression tests for Bug 1 (cross-format duplicate detection) and Bug 2 (Risk Analysis JSON)."""

from __future__ import annotations

import io
import json
from pathlib import Path

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from docx import Document

from legalease_rag import (
    DEFAULT_LEGAL_RISK_CATEGORIES,
    BaseLLMProvider,
    ChromaRetriever,
    DocumentChunk,
    DocumentIngestor,
    GroundedRAGEngine,
    LocalOfflineEmbeddingFunction,
    RAGConfig,
)
from legalease_rag.validators import JSONTruncatedError, parse_llm_json


class CountingEmbedding(EmbeddingFunction[Documents]):
    def __init__(self) -> None:
        self._inner = LocalOfflineEmbeddingFunction(dimension=128)
        self.call_count = 0

    @staticmethod
    def name() -> str:
        return "counting_test_embedding"

    def get_config(self) -> dict[str, object]:
        return {}

    @staticmethod
    def build_from_config(config: dict[str, object]) -> "CountingEmbedding":
        return CountingEmbedding()

    def __call__(self, input: Documents) -> Embeddings:
        self.call_count += 1
        return self._inner(input)


def _make_pdf_bytes(lines: list[str]) -> bytes:
    stream_lines = ["BT", "/F1 11 Tf", "50 750 Td", "16 TL"]
    for line in lines:
        esc = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_lines.append(f"({esc}) Tj T*")
    stream_lines.append("ET")
    sbytes = "\n".join(stream_lines).encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [4 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        b"4 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(sbytes)} >>\nstream\n".encode() + sbytes + b"\nendstream\nendobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)
    xref = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode())
    buf.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return bytes(buf)


def _make_docx_bytes(text: str) -> bytes:
    doc = Document()
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_cross_format_duplicate_detection_skips_embeddings_and_allows_modified(tmp_path: Path) -> None:
    ef = CountingEmbedding()
    retriever = ChromaRetriever.from_persistent_path(tmp_path / "chroma", "dup_cross", embedding_function=ef)
    ingestor = DocumentIngestor(retriever=retriever)

    base_text = "Section 7.2 Termination. Either party may terminate upon 15 days written notice."
    r_txt = ingestor.ingest_bytes(base_text.encode("utf-8"), "Agreement.txt")
    assert r_txt.ok and r_txt.chunks_ingested == 1
    calls_after_first = ef.call_count

    # Same wording in DOCX and PDF (different line breaks / spacing / format)
    r_docx = ingestor.ingest_bytes(_make_docx_bytes("  " + base_text + "\n"), "Agreement.docx")
    r_pdf = ingestor.ingest_bytes(_make_pdf_bytes(["Section 7.2 Termination. Either party", "may terminate upon 15 days written notice."]), "Agreement.pdf")

    assert r_docx.ok and r_docx.duplicate_skipped and r_docx.chunks_ingested == 0
    assert r_pdf.ok and r_pdf.duplicate_skipped and r_pdf.chunks_ingested == 0
    assert r_docx.warnings == ["Document already indexed."]
    assert ef.call_count == calls_after_first  # No embedding calls for duplicates
    assert retriever.count() == 1

    # Modified content MUST be indexed
    modified = "Section 7.2 Termination. Either party may terminate upon 30 days written notice."
    r_mod = ingestor.ingest_bytes(modified.encode("utf-8"), "Agreement_v2.txt")
    assert r_mod.ok and not r_mod.duplicate_skipped and r_mod.chunks_ingested == 1
    assert retriever.count() == 2


class SequenceProvider(BaseLLMProvider):
    provider_name = "mock"
    model_name = "mock-gemini"

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls = 0
        self.max_tokens_seen: list[int] = []

    def generate(self, *, system_instruction: str, user_prompt: str, temperature: float = 0.0, max_output_tokens: int = 1024) -> str:
        self.max_tokens_seen.append(max_output_tokens)
        resp = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return resp


def test_parse_llm_json_handles_trailing_commas_and_detects_truncation() -> None:
    parsed = parse_llm_json('{"insufficient_context": false, "attention_points": [],}')
    assert parsed["insufficient_context"] is False

    try:
        parse_llm_json('{"insufficient_context": false, "attention_points": [{"category":')
        assert False, "Expected JSONTruncatedError"
    except JSONTruncatedError:
        pass


def test_risk_analysis_retries_on_truncated_json_and_preserves_citations() -> None:
    truncated = '{"insufficient_context": false, "attention_points": [{"category":'
    valid = json.dumps({
        "insufficient_context": False,
        "attention_points": [
            {
                "category": "Termination and Cancellation Risk",
                "severity": "Medium",
                "clause_text": "Either party may terminate with 15 days notice.",
                "simple_explanation": "Short notice period to end the contract.",
                "reason": "15 days may be too short to transition services.",
                "suggested_action": "Consider negotiating a 30-day notice period.",
                "citations": [{"chunk_id": "c1", "quote": "15 days notice"}],
            }
        ],
    })
    chunk = DocumentChunk(chunk_id="c1", text="Either party may terminate with 15 days notice.", document_name="Sample.pdf", page_number=2, clause_id="7.2")
    provider = SequenceProvider([truncated, valid])
    engine = GroundedRAGEngine(config=RAGConfig(provider="gemini", gemini_api_key="test", max_output_tokens=1024), provider=provider)

    res = engine.classify_attention_points([chunk])
    assert provider.calls == 2
    assert provider.max_tokens_seen[0] >= 4096
    assert res.error is None
    assert res.is_grounded is True
    assert len(res.attention_points) == 1
    assert res.attention_points[0].category == "Termination and Cancellation Risk"
    assert res.attention_points[0].citations[0].document_name == "Sample.pdf"
    assert res.attention_points[0].citations[0].page_number == 2


def test_risk_analysis_hides_raw_json_errors_on_repeated_failure() -> None:
    bad = '{"insufficient_context": false, "attention_points": [invalid'
    chunk = DocumentChunk(chunk_id="c1", text="Sample legal clause text long enough for check.", document_name="Sample.pdf", page_number=1)
    provider = SequenceProvider([bad, bad])
    engine = GroundedRAGEngine(config=RAGConfig(provider="gemini", gemini_api_key="test"), provider=provider)

    res = engine.classify_attention_points([chunk])
    assert provider.calls == 2
    assert res.error is not None
    assert "Expecting" not in res.error
    assert "column" not in res.error
    assert res.attention_points == []
    assert res.is_grounded is False
