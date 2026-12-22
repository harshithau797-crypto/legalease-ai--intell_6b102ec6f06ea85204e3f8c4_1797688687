"""LegalEase AI — Interactive Streamlit Dashboard & Legal Analysis Interface.

Implements the Stitch design system (Deep Plum, Warm Ivory, Soft Lavender,
Champagne Gold) with Lexora AI as the flagship grounded RAG assistant.
Reuses the untouched `legalease_rag` Deliverable 3 backend.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from counsel_store import get_counsel_entry, save_counsel_entry
from d1_ingestion import LegalDocumentProcessor
from d4_analysis import STAGE_DEFINITIONS, generate_counsel_questions, run_nine_stage_workflow
from legalease_rag import DEFAULT_LEGAL_RISK_CATEGORIES, SUPPORTED_EXTENSIONS
from ui_helpers import (
    build_chat_history_payload,
    build_json_report,
    build_markdown_report,
    build_obligation_rows,
    filter_chunks,
    filter_deadlines,
    filter_risks,
    summarize_risk_categories,
    fetch_stored_chunks,
    init_session_state,
    list_stored_documents,
    load_backend,
    render_citations,
)
from ui_theme import inject_stitch_theme, render_kpi_card, render_page_header

st.set_page_config(
    page_title="LegalEase AI — Legal Research Workspace",
    page_icon=":material/balance:",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_stitch_theme()
init_session_state()

if "workflow_cache" not in st.session_state:
    st.session_state["workflow_cache"] = {}
if "last_workflow_run" not in st.session_state:
    st.session_state["last_workflow_run"] = None
if "last_counsel_questions" not in st.session_state:
    st.session_state["last_counsel_questions"] = None
if "counsel_notes" not in st.session_state:
    st.session_state["counsel_notes"] = {}
if "counsel_resolved" not in st.session_state:
    st.session_state["counsel_resolved"] = {}
if "pending_lexora_q" not in st.session_state:
    st.session_state["pending_lexora_q"] = None
if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Overview"

cfg, retriever, ingestor, engine, init_error = load_backend()

stored_docs = list_stored_documents(retriever) if retriever is not None else []
chunk_count = retriever.count() if retriever is not None else 0
active_doc_label = stored_docs[0] if len(stored_docs) == 1 else (
    f"{len(stored_docs)} documents indexed" if stored_docs else "No document uploaded"
)

def _go(target: str) -> None:
    st.session_state["active_page"] = target


# ---------------------------------------------------------------------------
# Sidebar — Stitch Deep Plum Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## :material/balance: LegalEase AI")
    st.caption("Intelligent legal workspace")

    st.html(
        f"""
        <div class="le-matter-card">
          <div class="le-matter-label">Active Matter</div>
          <div class="le-matter-title">{active_doc_label}</div>
          <div class="le-matter-sub">{chunk_count} indexed chunk{'s' if chunk_count != 1 else ''}</div>
        </div>
        """
    )

    st.html('<div class="le-nav-group">Workspace</div>')
    for label, icon, key in [
        ("Overview", ":material/dashboard:", "nav_overview"),
        ("Document upload", ":material/upload_file:", "nav_upload"),
        ("Analysis workflow", ":material/account_tree:", "nav_workflow"),
    ]:
        st.button(
            label,
            icon=icon,
            width="stretch",
            type="primary" if st.session_state["active_page"] == label else "secondary",
            key=key,
            on_click=_go,
            args=(label,),
        )

    st.html('<div class="le-nav-group">Legal Analysis</div>')
    for label, icon, key in [
        ("Clause analysis", ":material/article:", "nav_clauses"),
        ("Obligation matrix", ":material/table_chart:", "nav_obligations"),
        ("Deadline timeline", ":material/calendar_month:", "nav_deadlines"),
        ("Risk intelligence", ":material/shield:", "nav_risks"),
        ("Counsel questions", ":material/help:", "nav_questions"),
    ]:
        st.button(
            label,
            icon=icon,
            width="stretch",
            type="primary" if st.session_state["active_page"] == label else "secondary",
            key=key,
            on_click=_go,
            args=(label,),
        )

    st.html('<div class="le-nav-group">AI Intelligence</div>')
    st.button(
        "Lexora AI — Grounded assistant",
        icon=":material/auto_awesome:",
        width="stretch",
        type="primary" if st.session_state["active_page"] == "Lexora AI" else "secondary",
        key="nav_lexora",
        on_click=_go,
        args=("Lexora AI",),
    )

    st.divider()
    st.button(
        "Export brief / Reports",
        icon=":material/description:",
        width="stretch",
        type="primary" if st.session_state["active_page"] == "Reports" else "secondary",
        key="nav_reports",
        on_click=_go,
        args=("Reports",),
    )

    if init_error or cfg is None or retriever is None:
        st.caption(":material/error: Backend unavailable")
    else:
        st.caption(f"Gemini API · `{cfg.active_model}`")
        st.caption(f"Embeddings · `{cfg.embedding_model}`")
    st.caption("Informational analysis only — not legal advice.")

if init_error or cfg is None or retriever is None or ingestor is None or engine is None:
    st.title("LegalEase AI")
    st.error(
        f"Could not initialize the backend: {init_error or 'Missing configuration'}. "
        "Verify GEMINI_API_KEY and .env settings, then restart the app.",
        title="Backend configuration error",
    )
    st.stop()

page = st.session_state["active_page"]

# ---------------------------------------------------------------------------
# 1. Document Overview (Stitch Screen 1)
# ---------------------------------------------------------------------------
if page == "Overview":
    hdr_l, hdr_r = st.columns([3, 2], vertical_alignment="bottom")
    with hdr_l:
        render_page_header(
            f"LegalEase AI · {active_doc_label}",
            "Document Overview",
        )
    with hdr_r:
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Ask Lexora", icon=":material/auto_awesome:", width="stretch", key="ov_ask_lexora"):
                _go("Lexora AI")
                st.rerun()
        with b2:
            if st.button("Upload Document", icon=":material/upload_file:", type="primary", width="stretch", key="ov_upload"):
                _go("Document upload")
                st.rerun()

    if stored_docs:
        st.success(
            f"{len(stored_docs)} document{'s' if len(stored_docs) != 1 else ''} indexed ({chunk_count} searchable chunks stored in ChromaDB).",
            icon=":material/check_circle:",
        )
    else:
        st.info(
            "No documents indexed yet. Upload a PDF, DOCX, or TXT legal agreement to begin analysis.",
            icon=":material/upload_file:",
        )

    obl_res = st.session_state.get("last_obligations")
    dl_res = st.session_state.get("last_deadlines")
    risk_res = st.session_state.get("last_risks")

    obl_count = sum(len(v) for v in obl_res.obligations_by_party.values()) if obl_res else 0
    party_count = len(obl_res.obligations_by_party) if obl_res else 0
    dl_count = len(dl_res.deadlines) if dl_res else 0
    risk_count = len(risk_res.attention_points) if risk_res else 0
    high_risks = sum(1 for r in risk_res.attention_points if r.severity == "High") if risk_res else 0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Chunks indexed", chunk_count, f"{len(stored_docs)} indexed document(s)")
    with k2:
        render_kpi_card(
            "Risks flagged",
            risk_count if risk_res is not None else "—",
            f"{high_risks} high severity" if risk_res is not None else "Run Risk intelligence",
        )
    with k3:
        render_kpi_card(
            "Party obligations",
            obl_count if obl_res is not None else "—",
            f"{party_count} parties mapped" if obl_res is not None else "Run Obligation matrix",
        )
    with k4:
        render_kpi_card(
            "Tracked deadlines",
            dl_count if dl_res is not None else "—",
            "Sorted chronologically" if dl_res is not None else "Run Deadline timeline",
        )

    st.write("")
    left_col, right_col = st.columns([1.65, 1.0], gap="large")

    with left_col:
        with st.container(border=True):
            st.subheader("Executive agreement brief")
            if st.session_state.get("last_brief"):
                st.markdown(st.session_state["last_brief"])
            elif stored_docs:
                st.caption(
                    f"Indexed documents: {', '.join(stored_docs)}. "
                    "Unified executive brief generation will run automatically inside the Nine-Stage Workflow (Phase 2)."
                )
            else:
                st.caption("Upload a document to generate a grounded executive brief.")

        with st.container(border=True):
            st.subheader("Priority findings")
            if risk_res is not None and risk_res.attention_points:
                sev_color = {"High": "red", "Medium": "orange", "Low": "blue"}
                for item in risk_res.attention_points[:3]:
                    st.markdown(f"**{item.category}**")
                    st.badge(item.severity, color=sev_color.get(item.severity, "gray"))
                    if item.simple_explanation or item.reason:
                        st.caption(item.simple_explanation or item.reason)
                if st.button("View all risk categories", key="ov_view_risks"):
                    _go("Risk intelligence")
                    st.rerun()
            else:
                st.caption("No risk findings yet. Open **Risk intelligence** to run the 7-category analysis on your uploaded document.")

    with right_col:
        st.html(
            f"""
            <div class="le-lexora-hero">
              <div class="le-gold-pill">Grounded AI · Source-Only</div>
              <div class="le-lexora-hero-title">Ask Lexora</div>
              <div class="le-lexora-hero-sub">
                Lexora AI — your grounded legal research assistant. Query {chunk_count} indexed chunk{'s' if chunk_count != 1 else ''} with verified clause citations and zero invented answers.
              </div>
            </div>
            """
        )
        if st.button("Launch Lexora AI", icon=":material/auto_awesome:", type="primary", width="stretch", key="ov_hero_lexora"):
            _go("Lexora AI")
            st.rerun()

        st.write("")
        with st.container(border=True):
            st.subheader("Contracting parties")
            if obl_res is not None and obl_res.obligations_by_party:
                for party, items in obl_res.obligations_by_party.items():
                    st.markdown(f"**{party}** — {len(items)} obligation(s)")
            else:
                st.caption("Parties appear here after running **Obligation matrix**.")

        with st.container(border=True):
            st.subheader("Upcoming deadlines")
            if dl_res is not None and dl_res.deadlines:
                for d in dl_res.deadlines[:3]:
                    st.markdown(f"**{d.event}**")
                    st.caption(d.iso_date or d.date_text)
            else:
                st.caption("Deadlines appear here after running **Deadline timeline**.")

# ---------------------------------------------------------------------------
# 2. Document Upload (Stitch Screen 2)
# ---------------------------------------------------------------------------
elif page == "Document upload":
    render_page_header(
        "Workspace · Ingestion",
        "Document Upload",
        "Upload PDF, DOCX, or TXT legal documents. Duplicate content across formats is detected automatically before embedding.",
    )

    with st.container(border=True):
        uploads = st.file_uploader(
            "Choose legal documents",
            type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
            accept_multiple_files=True,
            help="Duplicate files are automatically skipped by normalized SHA-256 content hash.",
        )

        if uploads and st.button("Process and index documents", type="primary", icon=":material/cloud_upload:"):
            processor = LegalDocumentProcessor(enable_ocr=True)
            batch_results = []
            with st.status("Processing uploaded documents (PyMuPDF + OCR)...", expanded=True) as status:
                for file in uploads:
                    st.write(f"Validating and extracting `{file.name}`...")
                    raw_bytes = file.getvalue()
                    doc = processor.process_bytes(raw_bytes, file.name)
                    if not doc.ok:
                        batch_results.append({"document_name": file.name, "error": doc.error, "warnings": doc.warnings})
                        continue
                    # Preserve cross-format duplicate detection without unnecessary embedding calls
                    dup = (
                        ingestor._has_metadata_hash("raw_hash", doc.raw_hash)
                        or ingestor._has_metadata_hash("doc_hash", doc.content_hash)
                        or ingestor._has_matching_normalized_document(doc.content_hash)
                    )
                    if dup:
                        batch_results.append(
                            {
                                "document_name": file.name,
                                "duplicate_skipped": True,
                                "warnings": ["Document already indexed."] + doc.warnings,
                                "ocr_pages": doc.ocr_pages,
                            }
                        )
                        continue
                    chunks = doc.to_document_chunks()
                    ingested_n = retriever.add_chunks(chunks)
                    entry = {
                        "document_name": file.name,
                        "chunks_ingested": ingested_n,
                        "duplicate_skipped": False,
                        "ocr_pages": doc.ocr_pages,
                        "warnings": doc.warnings,
                    }
                    batch_results.append(entry)
                    st.session_state["uploaded_docs"].append(entry)
                status.update(label="Upload processing complete", state="complete")
            st.session_state["last_upload_results"] = batch_results
            st.rerun()

    for res_data in st.session_state.get("last_upload_results", []):
        fname = res_data.get("document_name", "Document")
        ocr_pages = res_data.get("ocr_pages") or []
        ocr_note = f" (OCR applied on page(s): {', '.join(str(p) for p in ocr_pages)})" if ocr_pages else ""
        if res_data.get("error"):
            st.error(f"**{fname}:** {res_data['error']}")
        elif res_data.get("duplicate_skipped"):
            st.warning(f"**{fname}:** Document already indexed — skipped duplicate ingestion.{ocr_note}")
        else:
            st.success(f"**{fname}:** Indexed successfully ({res_data.get('chunks_ingested', 0)} chunks).{ocr_note}")
        for w in res_data.get("warnings") or []:
            if w != "Document already indexed.":
                st.caption(f":material/info: {w}")

    st.divider()
    st.subheader("Indexed documents")
    refreshed_docs = list_stored_documents(retriever)
    if refreshed_docs:
        st.dataframe(
            pd.DataFrame({"Document name": refreshed_docs}),
            hide_index=True,
            width="stretch",
            alt="Indexed legal documents stored in persistent ChromaDB",
        )
    else:
        st.caption("No documents stored yet.")

# ---------------------------------------------------------------------------
# 3. Nine-Stage Analysis Workflow (Stitch Screen 3)
# ---------------------------------------------------------------------------
elif page == "Analysis workflow":
    render_page_header(
        f"Analysis Pipeline · {active_doc_label}",
        "Nine-Stage Workflow",
        "Run the unified legal analysis pipeline with real stage progress, timing, caching, and error isolation.",
    )

    wc1, wc2, wc3 = st.columns([2, 1, 1], vertical_alignment="bottom")
    with wc1:
        wf_scope = st.selectbox(
            "Document scope",
            options=["All documents"] + stored_docs,
            key="wf_doc_filter",
        )
    with wc2:
        force_rerun = st.checkbox("Bypass cache", value=False, key="wf_force_refresh")
    with wc3:
        run_wf = st.button(
            "Run 9-stage analysis",
            type="primary",
            width="stretch",
            icon=":material/play_arrow:",
            key="wf_run_btn",
        )

    if run_wf:
        if chunk_count == 0:
            st.warning("No documents are indexed yet. Upload a PDF, DOCX, or TXT file first.")
        else:
            target = None if wf_scope == "All documents" else wf_scope
            wf_chunks = fetch_stored_chunks(retriever, document_name=target)
            prog_bar = st.progress(0.0, text="Starting 9-stage workflow...")
            status_slot = st.empty()

            def _on_update(run_state, stage_state):
                prog_bar.progress(
                    run_state.progress_fraction,
                    text=f"Stage {stage_state.stage_number}/9: {stage_state.name} — {stage_state.status}",
                )
                status_slot.caption(stage_state.detail)

            wf_result = run_nine_stage_workflow(
                engine=engine,
                retriever=retriever,
                chunks=wf_chunks,
                ingestor=ingestor,
                document_scope=wf_scope,
                categories=list(DEFAULT_LEGAL_RISK_CATEGORIES),
                cache=st.session_state["workflow_cache"],
                force_refresh=force_rerun,
                on_stage_update=_on_update,
            )
            st.session_state["last_workflow_run"] = wf_result

            # Sync completed results into session state so Overview & analysis tabs reuse them
            if wf_result.executive_brief and not wf_result.executive_brief.error:
                st.session_state["last_brief"] = wf_result.executive_brief.answer
            if wf_result.obligations and not wf_result.obligations.error:
                st.session_state["last_obligations"] = wf_result.obligations
            if wf_result.deadlines and not wf_result.deadlines.error:
                st.session_state["last_deadlines"] = wf_result.deadlines
            if wf_result.risks and not wf_result.risks.error:
                st.session_state["last_risks"] = wf_result.risks

            prog_bar.progress(wf_result.progress_fraction, text="Workflow execution finished.")
            status_slot.empty()
            st.rerun()

    wf_last = st.session_state.get("last_workflow_run")
    if wf_last is not None:
        with st.container(border=True):
            pc1, pc2 = st.columns([3, 1], vertical_alignment="center")
            with pc1:
                st.subheader("Pipeline execution progress")
                cache_note = " · Served from cache (0 API calls)" if wf_last.used_cache else ""
                st.caption(
                    f"{wf_last.completed_count} of 9 completed · {wf_last.failed_count} failed · "
                    f"Total {wf_last.total_elapsed_seconds:.2f}s{cache_note}"
                )
            with pc2:
                pct = int(round(wf_last.progress_fraction * 100))
                st.badge(f"{pct}% complete", color="green" if wf_last.failed_count == 0 else "orange")
            st.progress(wf_last.progress_fraction)

        col_stages, col_log = st.columns([1.65, 1.0], gap="large")
        badge_colors = {
            "Completed": "green",
            "In Progress": "violet",
            "Skipped": "gray",
            "Failed": "red",
            "Pending": "gray",
        }
        with col_stages:
            with st.container(border=True):
                st.subheader("Analysis stages")
                for s in wf_last.stages:
                    with st.container(border=True):
                        sc1, sc2 = st.columns([3, 1], vertical_alignment="center")
                        with sc1:
                            st.markdown(f"**{s.stage_number}. {s.name}**")
                            st.caption(f"{s.detail} · `{s.elapsed_seconds:.2f}s`")
                            if s.error:
                                st.error(s.error)
                        with sc2:
                            st.badge(s.status, color=badge_colors.get(s.status, "gray"))

        with col_log:
            with st.container(border=True):
                st.subheader("Stage extraction log")
                log_lines: list[str] = []
                for s in wf_last.stages:
                    log_lines.extend(s.logs)
                if log_lines:
                    st.code("\n".join(log_lines), language="text")
                else:
                    st.caption("No log entries recorded yet.")
    else:
        with st.container(border=True):
            st.subheader("Ready to run nine-stage pipeline")
            for num, name in STAGE_DEFINITIONS:
                st.caption(f"{num}. {name} — Pending")

# ---------------------------------------------------------------------------
# 4. Clause Analysis (Stitch Screen 4)
# ---------------------------------------------------------------------------
elif page == "Clause analysis":
    render_page_header(
        f"Legal Analysis · {active_doc_label}",
        "Clause Explanations",
        "Browse indexed clauses, filter by keyword, and generate cached plain-English explanations with verified citations.",
    )

    if chunk_count == 0:
        st.info(
            "No clauses are indexed yet. Upload a PDF, DOCX, or TXT document in **Document upload** first.",
            icon=":material/upload_file:",
        )
    else:
        fc1, fc2 = st.columns([2, 2], vertical_alignment="bottom")
        with fc1:
            cl_doc = st.selectbox(
                "Filter by document",
                options=["All documents"] + stored_docs,
                key="cl_doc_filter",
            )
        with fc2:
            cl_query = st.text_input(
                "Search clauses or section ID",
                placeholder="e.g., termination, payment, 7.2",
                key="cl_search_query",
            )

        all_chunks = fetch_stored_chunks(
            retriever,
            document_name=None if cl_doc == "All documents" else cl_doc,
            limit=50,
        )
        matched_chunks = filter_chunks(all_chunks, document_name=cl_doc, query=cl_query)
        st.caption(f"Showing **{len(matched_chunks)}** of **{len(all_chunks)}** indexed chunk(s).")

        if not matched_chunks:
            st.info("No indexed clauses match your current filter.")
        else:
            for ch in matched_chunks:
                page_txt = f"p. {ch.page_number}" if ch.page_number is not None else "p. N/A"
                clause_txt = f"Clause {ch.clause_id}" if ch.clause_id else "Clause N/A"
                with st.container(border=True):
                    hc1, hc2 = st.columns([3, 1], vertical_alignment="center")
                    with hc1:
                        st.markdown(f"**{ch.display_document_name}** · `{page_txt}` · `{clause_txt}`")
                        st.caption(f"Chunk ID: `{ch.chunk_id}`")
                    with hc2:
                        cached_exp = st.session_state["clause_explanations"].get(ch.chunk_id)
                        btn_label = "View explanation" if cached_exp else "Explain clause"
                        if st.button(btn_label, key=f"exp_btn_{ch.chunk_id}", width="stretch", icon=":material/translate:"):
                            if not cached_exp:
                                with st.spinner("Generating plain-English explanation..."):
                                    exp_res = engine.explain_clause(
                                        f"Explain {clause_txt} from {ch.display_document_name} in plain English, defining any legal terms.",
                                        [ch],
                                    )
                                st.session_state["clause_explanations"][ch.chunk_id] = exp_res

                    st.markdown(f"> {ch.text}")

                    cached_exp = st.session_state["clause_explanations"].get(ch.chunk_id)
                    if cached_exp is not None:
                        if cached_exp.error:
                            st.error(cached_exp.error)
                        else:
                            st.markdown(f"**Plain-English explanation:** {cached_exp.answer}")
                            render_citations(cached_exp.citations, label="Source evidence")

        st.divider()
        with st.expander(":material/search: Ask about a specific clause topic", expanded=False):
            with st.form("simplify_form"):
                clause_topic = st.text_input(
                    "Topic or section to simplify",
                    placeholder="e.g., Liability cap, Auto-renewal notice",
                )
                top_k = st.slider("Chunks to inspect", min_value=1, max_value=8, value=3, key="simp_top_k")
                submitted = st.form_submit_button("Simplify topic", type="primary", icon=":material/translate:")
            if submitted and clause_topic.strip():
                where = None if cl_doc == "All documents" else {"document_name": cl_doc}
                with st.spinner("Retrieving matching clauses and simplifying..."):
                    found = retriever.retrieve(clause_topic, n_results=top_k, where=where)
                    st.session_state["last_simplification"] = engine.explain_clause(clause_topic, found)
            last_simp = st.session_state.get("last_simplification")
            if last_simp is not None:
                if last_simp.error:
                    st.error(last_simp.error)
                else:
                    st.markdown(last_simp.answer)
                    render_citations(last_simp.citations, label="Source evidence")

# ---------------------------------------------------------------------------
# 5. Obligation Matrix (Stitch Screen 5)
# ---------------------------------------------------------------------------
elif page == "Obligation matrix":
    render_page_header(
        f"Legal Analysis · {active_doc_label}",
        "Obligation Matrix",
        "Inspect contractual obligations grouped by responsible party. Reuses cached Phase 2 workflow results when available.",
    )

    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    with c1:
        doc_filter = st.selectbox(
            "Select document",
            options=["All documents"] + stored_docs,
            key="obl_doc_filter",
        )
    with c2:
        run_obl = st.button(
            "Extract / refresh obligations",
            type="primary",
            width="stretch",
            icon=":material/fact_check:",
            key="obl_run_btn",
        )

    if run_obl:
        if chunk_count == 0:
            st.warning("No documents are indexed yet. Upload a document first.")
        else:
            target = None if doc_filter == "All documents" else doc_filter
            with st.spinner("Extracting party obligations..."):
                chunks = fetch_stored_chunks(retriever, document_name=target)
                st.session_state["last_obligations"] = engine.extract_obligations(chunks)

    obl_res = st.session_state.get("last_obligations")
    if obl_res is None:
        st.info(
            "No obligation analysis available yet. Run the **Nine-Stage Workflow** or click **Extract / refresh obligations** above.",
            icon=":material/fact_check:",
        )
    elif obl_res.error:
        st.error(obl_res.error)
    elif obl_res.insufficient_context or not obl_res.obligations_by_party:
        st.info("No explicit party obligations found in the selected document excerpts.")
    else:
        all_parties = sorted(obl_res.obligations_by_party.keys())
        fc1, fc2 = st.columns([2, 2], vertical_alignment="bottom")
        with fc1:
            selected_parties = st.multiselect(
                "Filter by party",
                options=all_parties,
                default=all_parties,
                key="obl_party_filter",
            )
        with fc2:
            obl_query = st.text_input(
                "Search obligations",
                placeholder="e.g., pay, notify, protect",
                key="obl_search_query",
            )

        rows = build_obligation_rows(
            obl_res.obligations_by_party,
            parties=selected_parties,
            query=obl_query,
        )
        m1, m2, m3 = st.columns(3)
        with m1:
            render_kpi_card("Obligations shown", len(rows), "Filtered matrix rows")
        with m2:
            render_kpi_card("Parties mapped", len(all_parties), "Unique responsible roles")
        with m3:
            verified_n = sum(1 for r in rows if r["Status"] == "Verified")
            render_kpi_card("Verified citations", verified_n, "Matched to indexed chunks")

        st.write("")
        if rows:
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                width="stretch",
                alt="Party-wise obligation matrix with verification status and source citations",
            )
        else:
            st.info("No obligations match the current filter.")

        st.subheader("Party breakdown")
        for party in selected_parties:
            items = obl_res.obligations_by_party.get(party, [])
            if not items:
                continue
            with st.container(border=True):
                st.markdown(f"### {party}")
                for item in items:
                    if obl_query.strip() and obl_query.strip().lower() not in f"{party} {item.description}".lower():
                        continue
                    st.markdown(f"- {item.description}")
                    render_citations(item.citations, label="Source evidence")

        dl_res = st.session_state.get("last_deadlines")
        if dl_res is not None and dl_res.deadlines:
            with st.expander(f":material/calendar_month: Linked deadlines from cached analysis ({len(dl_res.deadlines)})", expanded=False):
                for d in dl_res.deadlines:
                    st.markdown(f"- **{d.iso_date or d.date_text}** — {d.event}")

# ---------------------------------------------------------------------------
# 6. Deadline Timeline (Stitch Screen 6)
# ---------------------------------------------------------------------------
elif page == "Deadline timeline":
    render_page_header(
        f"Legal Analysis · {active_doc_label}",
        "Deadline Timeline",
        "Chronological contractual dates, notice periods, and renewal milestones with verified citations.",
    )

    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    with c1:
        doc_filter = st.selectbox(
            "Select document",
            options=["All documents"] + stored_docs,
            key="dl_doc_filter",
        )
    with c2:
        run_dl = st.button(
            "Extract / refresh deadlines",
            type="primary",
            width="stretch",
            icon=":material/calendar_month:",
            key="dl_run_btn",
        )

    if run_dl:
        if chunk_count == 0:
            st.warning("No documents are indexed yet. Upload a document first.")
        else:
            target = None if doc_filter == "All documents" else doc_filter
            with st.spinner("Extracting and sorting deadlines..."):
                chunks = fetch_stored_chunks(retriever, document_name=target)
                st.session_state["last_deadlines"] = engine.extract_deadlines(chunks)

    dl_res = st.session_state.get("last_deadlines")
    if dl_res is None:
        st.info(
            "No deadline analysis available yet. Run the **Nine-Stage Workflow** or click **Extract / refresh deadlines** above.",
            icon=":material/calendar_month:",
        )
    elif dl_res.error:
        st.error(dl_res.error)
    elif dl_res.insufficient_context or not dl_res.deadlines:
        st.info("No explicit deadlines or timeframes found in the selected document excerpts.")
    else:
        dl_mode = st.segmented_control(
            "Show deadlines",
            options=["All", "Exact dates only", "Relative / undated"],
            default="All",
            key="dl_mode_filter",
        )
        filtered_dls = filter_deadlines(dl_res.deadlines, mode=dl_mode or "All")
        if not filtered_dls:
            st.info("No deadlines match the selected filter.")
        else:
            for idx, d in enumerate(filtered_dls, start=1):
                with st.container(border=True):
                    tc1, tc2 = st.columns([1, 3], vertical_alignment="center")
                    with tc1:
                        if d.iso_date:
                            st.badge(d.iso_date, color="violet")
                        else:
                            st.badge("Relative / undated", color="orange")
                        st.caption(d.date_text)
                    with tc2:
                        st.markdown(f"**{idx}. {d.event}**")
                        render_citations(d.citations, label="Source evidence")

# ---------------------------------------------------------------------------
# 7. Risk Intelligence (Stitch Screen 7)
# ---------------------------------------------------------------------------
elif page == "Risk intelligence":
    render_page_header(
        f"Legal Analysis · {active_doc_label}",
        "Risk Intelligence",
        "Screen agreements across the seven configurable legal risk categories with grounded evidence and zero invented scores.",
    )

    selected_categories = st.multiselect(
        "Active risk categories",
        options=list(DEFAULT_LEGAL_RISK_CATEGORIES),
        default=list(DEFAULT_LEGAL_RISK_CATEGORIES),
        key="risk_categories",
    )

    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    with c1:
        doc_filter = st.selectbox(
            "Select document",
            options=["All documents"] + stored_docs,
            key="risk_doc_filter",
        )
    with c2:
        run_risk = st.button(
            "Run / refresh risk analysis",
            type="primary",
            width="stretch",
            icon=":material/security:",
            key="risk_run_btn",
        )

    if run_risk:
        if chunk_count == 0:
            st.warning("No documents are indexed yet. Upload a document first.")
        elif not selected_categories:
            st.warning("Select at least one risk category.")
        else:
            target = None if doc_filter == "All documents" else doc_filter
            with st.spinner("Analyzing legal risks across selected categories..."):
                chunks = fetch_stored_chunks(retriever, document_name=target)
                st.session_state["last_risks"] = engine.classify_attention_points(
                    chunks, categories=selected_categories
                )

    risk_res = st.session_state.get("last_risks")
    if risk_res is None:
        st.info(
            "No risk analysis available yet. Run the **Nine-Stage Workflow** or click **Run / refresh risk analysis** above.",
            icon=":material/shield:",
        )
    elif risk_res.error:
        st.error(risk_res.error)
    else:
        st.subheader("Seven-category posture summary")
        sev_color = {"High": "red", "Medium": "orange", "Low": "blue", "No finding": "gray"}
        cat_summaries = summarize_risk_categories(selected_categories, risk_res.attention_points)
        sum_rows = [
            {
                "Risk category": s["category"],
                "Posture": s["posture"],
                "Findings": s["count"],
                "High": s["high"],
                "Medium": s["medium"],
                "Low": s["low"],
            }
            for s in cat_summaries
        ]
        st.dataframe(
            pd.DataFrame(sum_rows),
            hide_index=True,
            width="stretch",
            alt="Summary of grounded findings and severity counts across the seven legal risk categories",
        )

        st.subheader("Detected risk findings")
        sev_filter = st.pills(
            "Filter by severity",
            options=["High", "Medium", "Low"],
            default=["High", "Medium", "Low"],
            selection_mode="multi",
            key="risk_sev_filter",
        )
        filtered_risks = filter_risks(
            risk_res.attention_points,
            categories=selected_categories,
            severities=sev_filter if sev_filter is not None else ["High", "Medium", "Low"],
        )
        if not filtered_risks:
            st.info("No grounded risks match the current filters.")
        else:
            for item in filtered_risks:
                with st.container(border=True):
                    rc1, rc2 = st.columns([3, 1], vertical_alignment="center")
                    with rc1:
                        st.markdown(f"**{item.category}**")
                    with rc2:
                        st.badge(item.severity, color=sev_color.get(item.severity, "gray"))
                    if item.clause_text:
                        st.markdown(f"> {item.clause_text}")
                    if item.simple_explanation:
                        st.markdown(f"**Simple explanation:** {item.simple_explanation}")
                    if item.reason:
                        st.markdown(f"**Reason for risk:** {item.reason}")
                    if item.suggested_action:
                        st.markdown(f"**Suggested action:** {item.suggested_action}")
                    render_citations(item.citations, label="Source evidence")
# ---------------------------------------------------------------------------
# 8. Counsel Clarification Questions (Stitch Screen 8)
# ---------------------------------------------------------------------------
elif page == "Counsel questions":
    render_page_header(
        f"Pre-Execution Review · {active_doc_label}",
        "Counsel Clarification Questions",
        "Generate grounded clarification questions before signing, record counsel notes, and track resolution status.",
    )

    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    with c1:
        cq_doc = st.selectbox(
            "Select document",
            options=["All documents"] + stored_docs,
            key="cq_doc_filter",
        )
    with c2:
        run_cq = st.button(
            "Generate / refresh questions",
            type="primary",
            width="stretch",
            icon=":material/help:",
            key="cq_run_btn",
        )

    if run_cq:
        if chunk_count == 0:
            st.warning("No documents are indexed yet. Upload a PDF, DOCX, or TXT file first.")
        else:
            target = None if cq_doc == "All documents" else cq_doc
            with st.spinner("Identifying grounded clarification questions..."):
                cq_chunks = fetch_stored_chunks(retriever, document_name=target)
                st.session_state["last_counsel_questions"] = generate_counsel_questions(
                    engine,
                    cq_chunks,
                    existing_risks=st.session_state.get("last_risks"),
                )

    cq_res = st.session_state.get("last_counsel_questions")
    if cq_res is None:
        st.info(
            "No counsel clarification questions generated yet. Click **Generate / refresh questions** above.",
            icon=":material/help:",
        )
    elif cq_res.error:
        st.error(cq_res.error)
    elif cq_res.insufficient_context or not cq_res.questions:
        st.info("No grounded clarification questions were identified from the available document excerpts.")
    else:
        fc1, fc2 = st.columns([1.2, 1.8], vertical_alignment="bottom")
        with fc1:
            status_filter = st.segmented_control(
                "Status filter",
                options=["All", "Open", "Resolved"],
                default="All",
                key="cq_status_filter",
            )
        with fc2:
            prio_filter = st.pills(
                "Priority filter",
                options=["Blocking", "High Priority", "Clarification"],
                default=["Blocking", "High Priority", "Clarification"],
                selection_mode="multi",
                key="cq_prio_filter",
            )

        st.caption(
            "Counsel notes and resolution status persist across server restarts (scoped to the selected document)."
        )

        prio_color = {"Blocking": "red", "High Priority": "orange", "Clarification": "violet"}
        allowed_prios = set(prio_filter if prio_filter is not None else ["Blocking", "High Priority", "Clarification"])
        shown = 0
        for q in cq_res.questions:
            persisted = get_counsel_entry(cq_doc, q.question_id)
            is_resolved = bool(persisted["resolved"])
            if status_filter == "Open" and is_resolved:
                continue
            if status_filter == "Resolved" and not is_resolved:
                continue
            if q.priority not in allowed_prios:
                continue
            shown += 1

            with st.container(border=True):
                hc1, hc2 = st.columns([3, 1], vertical_alignment="center")
                with hc1:
                    clause_lbl = f" · `{q.clause_ref}`" if q.clause_ref else ""
                    st.markdown(f"`{q.question_id}`{clause_lbl}")
                    st.markdown(f"### {q.question}")
                with hc2:
                    st.badge(q.priority, color=prio_color.get(q.priority, "gray"))
                    if is_resolved:
                        st.badge("Resolved", color="green")
                    else:
                        st.badge("Open", color="gray")

                if q.rationale:
                    st.markdown(q.rationale)
                render_citations(q.citations, label="Source evidence")

                note_key = f"cq_note_{cq_doc}_{q.question_id}"
                existing_note = persisted["note"]
                new_note = st.text_area(
                    "Counsel response note",
                    value=existing_note,
                    placeholder="Record guidance, redline instruction, or answer from opposing counsel...",
                    key=note_key,
                    height=80,
                )
                nc1, nc2 = st.columns([1.2, 2.8], vertical_alignment="center")
                with nc1:
                    btn_lbl = "Reopen question" if is_resolved else "Save & mark resolved"
                    if st.button(btn_lbl, key=f"cq_toggle_{cq_doc}_{q.question_id}", width="stretch", type="primary" if not is_resolved else "secondary"):
                        save_counsel_entry(cq_doc, q.question_id, note=new_note, resolved=not is_resolved)
                        st.session_state["counsel_notes"][f"{cq_doc}::{q.question_id}"] = new_note
                        st.session_state["counsel_resolved"][f"{cq_doc}::{q.question_id}"] = not is_resolved
                        st.rerun()
                with nc2:
                    if st.button("Save note only", key=f"cq_save_{cq_doc}_{q.question_id}"):
                        save_counsel_entry(cq_doc, q.question_id, note=new_note, resolved=is_resolved)
                        st.session_state["counsel_notes"][f"{cq_doc}::{q.question_id}"] = new_note
                        st.success("Note saved permanently.")

        if shown == 0:
            st.info("No counsel questions match the current filters.")

# ---------------------------------------------------------------------------
# 9. Lexora AI — Flagship Grounded Assistant (Stitch Screen 9)
# ---------------------------------------------------------------------------
elif page == "Lexora AI":
    render_page_header(
        "Lexora AI — Grounded Legal Research Assistant",
        "Ask Lexora",
        "Answers are strictly grounded in your indexed clauses with verified source citations.",
    )

    # Active Matter Context Bar
    with st.container(border=True):
        mc1, mc2 = st.columns([2.4, 1.2], vertical_alignment="center")
        with mc1:
            st.markdown(f":material/description: **{active_doc_label}** · `{chunk_count}` indexed chunk(s)")
            st.badge("Grounded AI · Source-Only", color="green")
        with mc2:
            if st.button("New conversation", width="stretch", icon=":material/add_comment:", key="lex_new_chat"):
                st.session_state["chat_messages"] = []
                st.session_state["pending_lexora_q"] = None
                st.rerun()

        col_f1, col_f2 = st.columns([2.5, 1], vertical_alignment="bottom")
        with col_f1:
            doc_filter = st.selectbox(
                "Document scope",
                options=["All documents"] + stored_docs,
                key="qa_doc_filter",
            )
        with col_f2:
            top_k = st.slider("Retrieved chunks", min_value=1, max_value=10, value=4, key="qa_top_k")

    # Suggested Legal Questions
    st.caption("Suggested legal questions")
    s1, s2, s3 = st.columns(3)
    suggestions = [
        ("Termination & Notice", "What notice period is required to terminate this agreement?"),
        ("Liability & Caps", "What is the liability cap or indemnification obligation in this agreement?"),
        ("Payment & Deadlines", "What are the payment terms and key deadlines stated in this agreement?"),
    ]
    for col, (title_lbl, q_text), idx in zip((s1, s2, s3), suggestions, range(3)):
        with col:
            with st.container(border=True):
                st.caption(title_lbl)
                st.markdown(q_text)
                if st.button("Ask this", key=f"lex_suggest_{idx}", width="stretch", icon=":material/north_east:"):
                    st.session_state["pending_lexora_q"] = q_text
                    st.rerun()

    # Conversation thread
    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("insufficient_context"):
                    st.badge("Insufficient evidence", color="orange")
                elif msg.get("is_grounded"):
                    c_n = len(msg.get("citations", []))
                    st.badge(f"{c_n} verified citation{'s' if c_n != 1 else ''}", color="green")
                elif msg.get("error"):
                    st.error(msg["error"])
                render_citations(msg.get("citations", []), label="Source evidence")

    typed_q = st.chat_input(f"Ask Lexora a legal question about {active_doc_label}...")
    question = typed_q or st.session_state.pop("pending_lexora_q", None) if "pending_lexora_q" in st.session_state else typed_q
    if typed_q:
        st.session_state["pending_lexora_q"] = None

    if question:
        st.session_state["chat_messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            if chunk_count == 0:
                reply = "No documents are indexed yet. Upload a PDF, DOCX, or TXT file first so Lexora AI can provide grounded answers."
                st.warning(reply)
                st.session_state["chat_messages"].append(
                    {"role": "assistant", "content": reply, "citations": [], "insufficient_context": True}
                )
            else:
                where = None if doc_filter == "All documents" else {"document_name": doc_filter}
                history = build_chat_history_payload(st.session_state["chat_messages"][:-1])
                with st.spinner("Lexora AI is searching indexed clauses..."):
                    res = engine.answer_from_retriever(
                        question,
                        n_results=top_k,
                        where=where,
                        conversation_history=history,
                    )
                st.markdown(res.answer)
                if res.error:
                    st.error(res.error)
                elif res.insufficient_context:
                    st.badge("Insufficient evidence", color="orange")
                elif res.is_grounded:
                    c_n = len(res.citations)
                    st.badge(f"{c_n} verified citation{'s' if c_n != 1 else ''}", color="green")
                render_citations(res.citations, label="Source evidence")
                st.session_state["chat_messages"].append(
                    {
                        "role": "assistant",
                        "content": res.answer,
                        "citations": res.citations,
                        "is_grounded": res.is_grounded,
                        "insufficient_context": res.insufficient_context,
                        "confidence": res.confidence,
                        "error": res.error,
                    }
                )
# ---------------------------------------------------------------------------
# Reports / Export Brief
# ---------------------------------------------------------------------------
elif page == "Reports":
    render_page_header(
        "Export Brief",
        "Reports",
        "Download a consolidated summary of your session analyses and verified source citations.",
    )

    md_report = build_markdown_report(st.session_state, stored_docs, chunk_count)
    json_report = build_json_report(st.session_state, stored_docs, chunk_count)

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download Markdown brief",
            data=md_report,
            file_name="legalease_report.md",
            mime="text/markdown",
            type="primary",
            width="stretch",
            icon=":material/download:",
        )
    with c2:
        st.download_button(
            "Download JSON report",
            data=json_report,
            file_name="legalease_report.json",
            mime="application/json",
            width="stretch",
            icon=":material/data_object:",
        )

    st.divider()
    st.subheader("Report preview")
    st.markdown(md_report)
