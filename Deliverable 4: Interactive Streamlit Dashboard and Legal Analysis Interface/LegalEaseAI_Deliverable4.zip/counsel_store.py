"""Persistent document-scoped storage for Counsel Clarification notes & status.

Stored outside `legalease_rag/` (default: `data/counsel_state.json`) so
Deliverable 3 stays completely untouched. Entries are scoped strictly by
`(document_scope, question_id)` to prevent cross-document leakage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_COUNSEL_STATE_PATH = Path("data") / "counsel_state.json"


def _load_raw(path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_raw(path: Path, data: dict[str, dict[str, dict[str, Any]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def get_counsel_entry(
    document_scope: str,
    question_id: str,
    *,
    path: str | Path = DEFAULT_COUNSEL_STATE_PATH,
) -> dict[str, Any]:
    """Return persisted {'note': str, 'resolved': bool} for (document_scope, question_id)."""
    store = _load_raw(Path(path))
    entry = store.get(document_scope, {}).get(question_id, {})
    return {
        "note": str(entry.get("note", "")),
        "resolved": bool(entry.get("resolved", False)),
    }


def save_counsel_entry(
    document_scope: str,
    question_id: str,
    *,
    note: str,
    resolved: bool,
    path: str | Path = DEFAULT_COUNSEL_STATE_PATH,
) -> None:
    """Persist note and resolution status atomically under (document_scope, question_id)."""
    store_path = Path(path)
    store = _load_raw(store_path)
    doc_bucket = store.setdefault(document_scope, {})
    doc_bucket[question_id] = {
        "note": str(note),
        "resolved": bool(resolved),
    }
    _save_raw(store_path, store)


def load_counsel_scope(
    document_scope: str,
    *,
    path: str | Path = DEFAULT_COUNSEL_STATE_PATH,
) -> dict[str, dict[str, Any]]:
    """Load all persisted question states for a single document scope."""
    store = _load_raw(Path(path))
    bucket = store.get(document_scope, {})
    return bucket if isinstance(bucket, dict) else {}
