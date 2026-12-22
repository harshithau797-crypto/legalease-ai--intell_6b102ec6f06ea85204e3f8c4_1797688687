"""Phase 3 tests for Legal Analysis page helpers, filtering, citations, and empty states."""

from __future__ import annotations

from legalease_rag import (
    DEFAULT_LEGAL_RISK_CATEGORIES,
    Citation,
    DeadlineItem,
    DocumentChunk,
    ObligationItem,
    RiskAttentionItem,
)
from ui_helpers import (
    build_obligation_rows,
    filter_chunks,
    filter_deadlines,
    filter_risks,
    summarize_risk_categories,
)


def test_filter_chunks_by_document_and_keyword() -> None:
    chunks = [
        DocumentChunk(chunk_id="c1", text="Termination requires 30 days notice.", document_name="A.pdf", page_number=1, clause_id="7.2"),
        DocumentChunk(chunk_id="c2", text="Payment due within 15 days.", document_name="B.pdf", page_number=2, clause_id="3.1"),
    ]
    assert len(filter_chunks(chunks, document_name="A.pdf")) == 1
    assert filter_chunks(chunks, query="7.2")[0].chunk_id == "c1"
    assert filter_chunks(chunks, document_name="All documents", query="payment")[0].chunk_id == "c2"
    assert filter_chunks(chunks, query="nonexistent") == []


def test_build_obligation_rows_filters_and_preserves_citations() -> None:
    cite = Citation(chunk_id="c1", document_name="MSA.pdf", page_number=2, clause_id="3.1", quote="pay rent", verified=True)
    grouped = {
        "Tenant": [ObligationItem(party="Tenant", description="Pay monthly rent.", citations=[cite], verified=True)],
        "Landlord": [ObligationItem(party="Landlord", description="Return deposit.", citations=[], verified=False)],
    }
    all_rows = build_obligation_rows(grouped)
    assert len(all_rows) == 2
    tenant_rows = build_obligation_rows(grouped, parties=["Tenant"], query="rent")
    assert len(tenant_rows) == 1
    assert tenant_rows[0]["Status"] == "Verified"
    assert "MSA.pdf" in tenant_rows[0]["Citations"]
    assert "Clause 3.1" in tenant_rows[0]["Citations"]
    assert build_obligation_rows(grouped, parties=[]) == []


def test_filter_deadlines_modes() -> None:
    dls = [
        DeadlineItem(event="Renewal", date_text="2026-09-01", iso_date="2026-09-01", verified=True),
        DeadlineItem(event="Notice", date_text="30 days prior", iso_date=None, verified=True),
    ]
    assert len(filter_deadlines(dls, mode="All")) == 2
    assert [d.event for d in filter_deadlines(dls, mode="Exact dates only")] == ["Renewal"]
    assert [d.event for d in filter_deadlines(dls, mode="Relative / undated")] == ["Notice"]


def test_summarize_risk_categories_and_filter_risks_no_fake_scores() -> None:
    cite = Citation(chunk_id="c2", document_name="MSA.pdf", page_number=5, clause_id="10.1", verified=True)
    findings = [
        RiskAttentionItem(category="Liability and Indemnification Risk", severity="High", simple_explanation="Uncapped.", citations=[cite], verified=True),
        RiskAttentionItem(category="Payment and Financial Risk", severity="Low", simple_explanation="Net 30.", citations=[cite], verified=True),
    ]
    summary = summarize_risk_categories(list(DEFAULT_LEGAL_RISK_CATEGORIES), findings)
    assert len(summary) == 7
    by_cat = {s["category"]: s for s in summary}
    assert by_cat["Liability and Indemnification Risk"]["posture"] == "High"
    assert by_cat["Liability and Indemnification Risk"]["high"] == 1
    assert by_cat["Intellectual Property Risk"]["posture"] == "No finding"
    assert by_cat["Intellectual Property Risk"]["count"] == 0

    high_only = filter_risks(findings, severities=["High"])
    assert len(high_only) == 1
    assert high_only[0].category == "Liability and Indemnification Risk"
    assert filter_risks(findings, categories=["Intellectual Property Risk"]) == []
