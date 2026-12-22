"""Shared UI helpers for the LegalEase AI Streamlit app."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, Optional

import streamlit as st

from legalease_rag import (
    ChatMessage,
    ChromaRetriever,
    Citation,
    DocumentChunk,
    DocumentIngestor,
    GroundedRAGEngine,
    RAGConfig,
    get_embedding_function,
)


def init_session_state() -> None:
    """Initialize all per-user Streamlit session state keys once."""
    defaults: dict[str, Any] = {
        "chat_messages": [],
        "uploaded_docs": [],
        "last_simplification": None,
        "clause_explanations": {},
        "last_obligations": None,
        "last_deadlines": None,
        "last_risks": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_resource(max_entries=1)
def load_backend() -> tuple[Optional[RAGConfig], Optional[ChromaRetriever], Optional[DocumentIngestor], Optional[GroundedRAGEngine], Optional[str]]:
    """Initialize Gemini-backed RAG components once per server process."""
    try:
        base_cfg = RAGConfig.from_env()
        # Explicitly use Gemini API (never Vertex AI) for this app.
        cfg = replace(base_cfg, provider="gemini")
        ef = get_embedding_function(cfg)
        retriever = ChromaRetriever.from_persistent_path(
            cfg.chroma_persist_dir,
            cfg.chroma_collection_name,
            embedding_function=ef,
            create_if_missing=True,
        )
        ingestor = DocumentIngestor(retriever=retriever)
        engine = GroundedRAGEngine(config=cfg, retriever=retriever)
        return cfg, retriever, ingestor, engine, None
    except Exception as exc:
        return None, None, None, None, str(exc)


def list_stored_documents(retriever: ChromaRetriever) -> list[str]:
    """Return sorted unique document names stored in ChromaDB."""
    try:
        data = retriever.collection.get(include=["metadatas"])
        metas = data.get("metadatas") or []
        names = {
            str(m["document_name"]).strip()
            for m in metas
            if isinstance(m, dict) and m.get("document_name")
        }
        return sorted(names)
    except Exception:
        return []


def fetch_stored_chunks(
    retriever: ChromaRetriever,
    document_name: Optional[str] = None,
    limit: int = 30,
) -> list[DocumentChunk]:
    """Load stored chunks from ChromaDB for whole-document analysis tasks."""
    kwargs: dict[str, Any] = {"include": ["documents", "metadatas"], "limit": limit}
    if document_name:
        kwargs["where"] = {"document_name": document_name}
    raw = retriever.collection.get(**kwargs)
    ids = raw.get("ids") or []
    docs = raw.get("documents") or []
    metas = raw.get("metadatas") or []
    chunks: list[DocumentChunk] = []
    for idx, cid in enumerate(ids):
        text = docs[idx] if idx < len(docs) and docs[idx] is not None else ""
        meta = metas[idx] if idx < len(metas) and isinstance(metas[idx], dict) else {}
        page_val = meta.get("page_number")
        page_num = int(page_val) if isinstance(page_val, int) and page_val >= 1 else None
        chunks.append(
            DocumentChunk(
                chunk_id=str(cid),
                text=str(text),
                document_name=str(meta.get("document_name")) if meta.get("document_name") else None,
                page_number=page_num,
                clause_id=str(meta.get("clause_id")) if meta.get("clause_id") else None,
                metadata=dict(meta),
            )
        )
    return chunks


def render_citations(citations: list[Citation], *, label: str = "Source evidence") -> None:
    """Display verified source citations inside Stitch pale-lavender expandable panels."""
    if not citations:
        return
    with st.expander(f":material/menu_book: {label} ({len(citations)})", expanded=False):
        for c in citations:
            page_txt = f"p. {c.page_number}" if c.page_number is not None else "p. N/A"
            clause_txt = f"Clause {c.clause_id}" if c.clause_id else "Clause N/A"
            badge_txt = "Verified" if c.verified else "Unverified"
            quote_html = f'<div style="margin-top:6px;font-style:italic;color:#292532;">"{c.quote}"</div>' if c.quote else ""
            st.html(
                f"""
                <div class="le-citation-box">
                  <div style="font-weight:700;color:#30243D;">
                    {c.document_name}
                    <span style="font-weight:500;color:#5F5E5B;"> · {page_txt} · {clause_txt}</span>
                    <span style="float:right;font-size:11px;font-weight:700;color:#1E6B45;">{badge_txt}</span>
                  </div>
                  <div style="font-family:'Red Hat Mono',monospace;font-size:11px;color:#5F5E5B;margin-top:2px;">
                    {c.chunk_id}
                  </div>
                  {quote_html}
                </div>
                """
            )


def build_chat_history_payload(messages: list[dict[str, Any]], max_turns: int = 6) -> list[ChatMessage]:
    """Convert recent UI chat turns into `ChatMessage` objects for `GroundedRAGEngine`."""
    recent = messages[-max_turns:]
    history: list[ChatMessage] = []
    for msg in recent:
        role = msg.get("role")
        content = str(msg.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            history.append(ChatMessage(role=role, content=content))
    return history


def build_markdown_report(state: dict[str, Any], doc_names: list[str], chunk_count: int) -> str:
    """Assemble a downloadable Markdown summary report of session analyses."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# LegalEase AI — Analysis Report",
        f"_Generated: {ts}_",
        "",
        "## Corpus summary",
        f"- Stored chunks: **{chunk_count}**",
        f"- Indexed documents: {', '.join(doc_names) if doc_names else 'None'}",
        "",
    ]
    if state.get("chat_messages"):
        lines.append("## Legal Q&A log")
        for m in state["chat_messages"]:
            role = "User" if m["role"] == "user" else "LegalEase AI"
            lines.append(f"**{role}:** {m['content']}")
            if m.get("citations"):
                for c in m["citations"]:
                    lines.append(f"- Citation: `{c.format_short()}`")
            lines.append("")
    if state.get("last_obligations") and state["last_obligations"].obligations_by_party:
        lines.append("## Obligations by party")
        for party, items in state["last_obligations"].obligations_by_party.items():
            lines.append(f"### {party}")
            for item in items:
                cites = ", ".join(c.format_short() for c in item.citations) or "No verified citation"
                lines.append(f"- {item.description} ({cites})")
        lines.append("")
    if state.get("last_deadlines") and state["last_deadlines"].deadlines:
        lines.append("## Deadlines (chronological)")
        for d in state["last_deadlines"].deadlines:
            cites = ", ".join(c.format_short() for c in d.citations) or "No verified citation"
            lines.append(f"- **{d.date_text}** — {d.event} ({cites})")
        lines.append("")
    if state.get("last_risks") and state["last_risks"].attention_points:
        lines.append("## Risk analysis")
        for r in state["last_risks"].attention_points:
            cites = ", ".join(c.format_short() for c in r.citations) or "No verified citation"
            lines.append(f"### [{r.severity}] {r.category}")
            if r.simple_explanation:
                lines.append(f"- Explanation: {r.simple_explanation}")
            if r.reason:
                lines.append(f"- Reason: {r.reason}")
            if r.suggested_action:
                lines.append(f"- Suggested action: {r.suggested_action}")
            lines.append(f"- Source: {cites}")
            lines.append("")
    lines.append("---")
    lines.append("_Informational analysis only — not formal legal advice._")
    return "\n".join(lines)


def build_json_report(state: dict[str, Any], doc_names: list[str], chunk_count: int) -> str:
    """Assemble a downloadable JSON report of session analyses."""
    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus": {"stored_chunks": chunk_count, "documents": doc_names},
        "qa_history": [
            {
                "role": m["role"],
                "content": m["content"],
                "citations": [c.model_dump() for c in m.get("citations", [])],
            }
            for m in state.get("chat_messages", [])
        ],
        "obligations": state["last_obligations"].model_dump() if state.get("last_obligations") else None,
        "deadlines": state["last_deadlines"].model_dump() if state.get("last_deadlines") else None,
        "risks": state["last_risks"].model_dump() if state.get("last_risks") else None,
    }
    return json.dumps(payload, indent=2)


def filter_chunks(
    chunks: list[DocumentChunk],
    *,
    document_name: Optional[str] = None,
    query: str = "",
) -> list[DocumentChunk]:
    """Filter indexed chunks locally by document name and keyword search."""
    q = query.strip().lower()
    out: list[DocumentChunk] = []
    for ch in chunks:
        if document_name and document_name != "All documents" and ch.display_document_name != document_name:
            continue
        if q:
            haystack = f"{ch.text} {ch.clause_id or ''} {ch.chunk_id} {ch.display_document_name}".lower()
            if q not in haystack:
                continue
        out.append(ch)
    return out


def build_obligation_rows(
    obligations_by_party: dict[str, list[Any]],
    *,
    parties: Optional[list[str]] = None,
    query: str = "",
) -> list[dict[str, str]]:
    """Flatten grouped obligations into filtered rows for the Obligation Matrix table."""
    allowed = set(parties) if parties is not None else None
    q = query.strip().lower()
    rows: list[dict[str, str]] = []
    for party, items in obligations_by_party.items():
        if allowed is not None and party not in allowed:
            continue
        for item in items:
            if q and q not in f"{party} {item.description}".lower():
                continue
            cite_str = ", ".join(c.format_short() for c in item.citations) or "No verified citation"
            rows.append(
                {
                    "Party": party,
                    "Obligation": item.description,
                    "Status": "Verified" if item.verified else "Unverified",
                    "Citations": cite_str,
                }
            )
    return rows


def filter_deadlines(deadlines: list[Any], *, mode: str = "All") -> list[Any]:
    """Filter deadline items by 'All', 'Exact dates only', or 'Relative / undated'."""
    if mode == "Exact dates only":
        return [d for d in deadlines if d.iso_date]
    if mode == "Relative / undated":
        return [d for d in deadlines if not d.iso_date]
    return list(deadlines)


def summarize_risk_categories(
    categories: list[str],
    attention_points: list[Any],
) -> list[dict[str, Any]]:
    """Compute real per-category severity counts without inventing numeric scores."""
    summary: list[dict[str, Any]] = []
    for cat in categories:
        matched = [p for p in attention_points if p.category == cat]
        high = sum(1 for p in matched if p.severity == "High")
        med = sum(1 for p in matched if p.severity == "Medium")
        low = sum(1 for p in matched if p.severity == "Low")
        if high:
            posture = "High"
        elif med:
            posture = "Medium"
        elif low:
            posture = "Low"
        else:
            posture = "No finding"
        summary.append(
            {
                "category": cat,
                "count": len(matched),
                "high": high,
                "medium": med,
                "low": low,
                "posture": posture,
            }
        )
    return summary


def filter_risks(
    attention_points: list[Any],
    *,
    categories: Optional[list[str]] = None,
    severities: Optional[list[str]] = None,
) -> list[Any]:
    """Filter risk findings by category and severity."""
    cat_set = set(categories) if categories is not None else None
    sev_set = set(severities) if severities is not None else None
    out: list[Any] = []
    for item in attention_points:
        if cat_set is not None and item.category not in cat_set:
            continue
        if sev_set is not None and item.severity not in sev_set:
            continue
        out.append(item)
    return out