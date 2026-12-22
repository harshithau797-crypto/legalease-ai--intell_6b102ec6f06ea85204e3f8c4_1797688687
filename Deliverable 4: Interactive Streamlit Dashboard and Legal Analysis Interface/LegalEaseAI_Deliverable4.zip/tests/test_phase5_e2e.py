"""Phase 5 end-to-end mocked tests covering persistence, full flow, and edge cases."""

from __future__ import annotations

import json
from pathlib import Path

from counsel_store import get_counsel_entry, load_counsel_scope, save_counsel_entry
from d4_analysis import generate_counsel_questions, run_nine_stage_workflow
from legalease_rag import (
    DEFAULT_LEGAL_RISK_CATEGORIES,
    BaseLLMProvider,
    ChromaRetriever,
    DocumentChunk,
    DocumentIngestor,
    GroundedRAGEngine,
    LocalOfflineEmbeddingFunction,
    RAGConfig,
    RateLimitError,
)
from ui_helpers import (
    build_json_report,
    build_markdown_report,
    build_obligation_rows,
    filter_deadlines,
    summarize_risk_categories,
)


class ScriptedE2EProvider(BaseLLMProvider):
    provider_name = "mock"
    model_name = "mock-gemini"

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[str] = []

    def generate(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
    ) -> str:
        self.calls.append(system_instruction)
        if self.fail:
            raise RateLimitError("Rate limit (429)", status_code=429)

        if "Extract Obligations" in system_instruction:
            return json.dumps({
                "insufficient_context": False,
                "obligations": [
                    {
                        "party": "Vendor",
                        "description": "Deliver services and maintain confidentiality.",
                        "citations": [{"chunk_id": "FAKE_ID", "quote": "fake"}],
                    }
                ],
            })
        if "Document Summarization" in system_instruction:
            return json.dumps({
                "answer": "Summary of MSA covering confidentiality and 30-day termination notice.",
                "insufficient_context": False,
                "confidence": "high",
                "citations": [{"chunk_id": _extract_first_chunk_id(user_prompt), "quote": "30 days"}],
            })
        if "Extract Deadlines" in system_instruction:
            return json.dumps({
                "insufficient_context": False,
                "deadlines": [
                    {
                        "event": "Notice deadline",
                        "date_text": "30 days prior written notice",
                        "iso_date": None,
                        "citations": [{"chunk_id": _extract_first_chunk_id(user_prompt), "quote": "30 days"}],
                    }
                ],
            })
        if "Classify Attention Points" in system_instruction:
            return json.dumps({
                "insufficient_context": False,
                "attention_points": [
                    {
                        "category": "Termination and Cancellation Risk",
                        "severity": "Medium",
                        "clause_text": "Either party may terminate on 30 days written notice.",
                        "simple_explanation": "Short notice window.",
                        "reason": "Transition risk.",
                        "suggested_action": "Confirm handoff period.",
                        "citations": [{"chunk_id": _extract_first_chunk_id(user_prompt), "quote": "30 days"}],
                    }
                ],
            })
        if "counsel clarification questions" in system_instruction.lower():
            return json.dumps({
                "insufficient_context": False,
                "questions": [
                    {
                        "question": "Is a transition assistance period needed?",
                        "rationale": "Only 30 days written notice is specified.",
                        "priority": "High Priority",
                        "clause_ref": "§ 7.2",
                        "citations": [{"chunk_id": _extract_first_chunk_id(user_prompt), "quote": "30 days"}],
                    }
                ],
            })
        return json.dumps({
            "answer": "Either party may terminate upon 30 days written notice.",
            "insufficient_context": False,
            "confidence": "high",
            "citations": [{"chunk_id": _extract_first_chunk_id(user_prompt), "quote": "30 days"}],
        })


def _extract_first_chunk_id(prompt: str) -> str:
    marker = 'chunk_id="'
    idx = prompt.find(marker)
    if idx < 0:
        return "unknown"
    start = idx + len(marker)
    end = prompt.find('"', start)
    return prompt[start:end]


def test_counsel_store_persists_across_restart_and_scopes_by_document(tmp_path: Path) -> None:
    store_file = tmp_path / "data" / "counsel_state.json"

    save_counsel_entry("MSA_A.pdf", "Q-01", note="Ask vendor for DPA.", resolved=True, path=store_file)
    save_counsel_entry("MSA_B.pdf", "Q-01", note="Different matter note.", resolved=False, path=store_file)

    # Simulate fresh read after restart
    a = get_counsel_entry("MSA_A.pdf", "Q-01", path=store_file)
    b = get_counsel_entry("MSA_B.pdf", "Q-01", path=store_file)
    missing = get_counsel_entry("MSA_C.pdf", "Q-01", path=store_file)

    assert a == {"note": "Ask vendor for DPA.", "resolved": True}
    assert b == {"note": "Different matter note.", "resolved": False}
    assert missing == {"note": "", "resolved": False}
    assert list(load_counsel_scope("MSA_A.pdf", path=store_file).keys()) == ["Q-01"]


def test_complete_end_to_end_flow_and_document_switching(tmp_path: Path) -> None:
    store_file = tmp_path / "counsel_state.json"
    retriever = ChromaRetriever.from_persistent_path(
        tmp_path / "chroma", "e2e_d4", embedding_function=LocalOfflineEmbeddingFunction(dimension=128)
    )
    ingestor = DocumentIngestor(retriever=retriever)
    provider = ScriptedE2EProvider()
    engine = GroundedRAGEngine(config=RAGConfig(provider="gemini", gemini_api_key="test"), provider=provider, retriever=retriever)

    # 1. Upload + Duplicate Detection
    doc_a = b"Section 7.2 Termination. Either party may terminate on 30 days written notice."
    doc_b = b"Section 3.1 Payment. Client pays invoices within 15 days of receipt."
    assert ingestor.ingest_bytes(doc_a, "MSA_A.txt").chunks_ingested == 1
    assert ingestor.ingest_bytes(doc_a, "MSA_A_copy.txt").duplicate_skipped is True
    assert ingestor.ingest_bytes(doc_b, "MSA_B.txt").chunks_ingested == 1
    assert retriever.count() == 2

    # 2. Empty document edge case
    assert ingestor.ingest_bytes(b"", "Empty.txt").error is not None

    # 3. Nine-stage workflow + cache reuse
    chunks_a = retriever.retrieve("termination", n_results=1, where={"document_name": "MSA_A.txt"})
    cache = {}
    wf1 = run_nine_stage_workflow(engine=engine, retriever=retriever, chunks=chunks_a, ingestor=ingestor, document_scope="MSA_A.txt", cache=cache)
    assert wf1.completed_count == 9
    # Invalid citation in obligations was stripped (not marked verified!)
    assert wf1.obligations is not None
    assert wf1.obligations.obligations_by_party["Vendor"][0].verified is False
    assert len(wf1.obligations.obligations_by_party["Vendor"][0].unverified_citations) == 1

    calls_before_cache = len(provider.calls)
    wf_cached = run_nine_stage_workflow(engine=engine, retriever=retriever, chunks=chunks_a, ingestor=ingestor, document_scope="MSA_A.txt", cache=cache)
    assert wf_cached.used_cache is True
    assert len(provider.calls) == calls_before_cache

    # 4. Legal analysis helpers
    obl_rows = build_obligation_rows(wf1.obligations.obligations_by_party)
    assert len(obl_rows) == 1
    assert len(filter_deadlines(wf1.deadlines.deadlines, mode="Relative / undated")) == 1
    risk_summary = summarize_risk_categories(list(DEFAULT_LEGAL_RISK_CATEGORIES), wf1.risks.attention_points)
    assert len(risk_summary) == 7

    # 5. Counsel questions + persistent save scoped to MSA_A.txt
    cq = generate_counsel_questions(engine, chunks_a, existing_risks=wf1.risks)
    assert len(cq.questions) == 1
    save_counsel_entry("MSA_A.txt", cq.questions[0].question_id, note="Reviewed", resolved=True, path=store_file)
    assert get_counsel_entry("MSA_B.txt", cq.questions[0].question_id, path=store_file)["resolved"] is False

    # 6. Lexora AI Q&A with document switching
    qa = engine.answer_from_retriever("termination notice", n_results=1, where={"document_name": "MSA_A.txt"})
    assert qa.is_grounded is True
    assert qa.citations[0].document_name == "MSA_A.txt"

    # 7. Reports (Markdown & JSON)
    state = {
        "chat_messages": [{"role": "user", "content": "Notice?"}, {"role": "assistant", "content": qa.answer, "citations": qa.citations}],
        "last_obligations": wf1.obligations,
        "last_deadlines": wf1.deadlines,
        "last_risks": wf1.risks,
    }
    md = build_markdown_report(state, ["MSA_A.txt", "MSA_B.txt"], 2)
    js = json.loads(build_json_report(state, ["MSA_A.txt", "MSA_B.txt"], 2))
    assert "LegalEase AI" in md and "MSA_A.txt" in md
    assert js["corpus"]["stored_chunks"] == 2


def test_api_failure_handled_gracefully_in_workflow_and_counsel(tmp_path: Path) -> None:
    retriever = ChromaRetriever.from_persistent_path(
        tmp_path / "chroma_fail", "fail_d4", embedding_function=LocalOfflineEmbeddingFunction(dimension=128)
    )
    chunk = DocumentChunk(chunk_id="c1", text="Section 7.2 Termination. 30 days written notice.", document_name="MSA.pdf", page_number=1, clause_id="7.2")
    retriever.add_chunks([chunk])
    engine = GroundedRAGEngine(config=RAGConfig(provider="gemini", gemini_api_key="test"), provider=ScriptedE2EProvider(fail=True), retriever=retriever)

    wf = run_nine_stage_workflow(engine=engine, retriever=retriever, chunks=[chunk])
    assert wf.stages[0].status == "Completed"
    assert wf.stages[4].status == "Failed"
    assert wf.stages[6].status == "Failed"
    assert wf.stages[7].status == "Failed"

    cq = generate_counsel_questions(engine, [chunk])
    assert cq.error is not None
    assert cq.questions == []
