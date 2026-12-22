"""Tesseract OCR discovery, scanned-page detection, and image OCR helpers."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Callable, Optional

_COMMON_WINDOWS_PATHS = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
)


def find_tesseract_binary() -> Optional[str]:
    """Locate the Tesseract OCR executable via env var, PATH, or standard install dirs."""
    env_cmd = os.getenv("TESSERACT_CMD", "").strip()
    if env_cmd and Path(env_cmd).is_file():
        return env_cmd
    in_path = shutil.which("tesseract")
    if in_path:
        return in_path
    for candidate in _COMMON_WINDOWS_PATHS:
        if Path(candidate).is_file():
            return candidate
    return None


def is_tesseract_available() -> bool:
    """Return True if a usable Tesseract OCR binary is available on this host."""
    return find_tesseract_binary() is not None


def is_scanned_page(
    extracted_text: str,
    *,
    has_images: bool = False,
    min_chars_per_page: int = 40,
) -> bool:
    """Heuristic detecting whether a PDF page requires OCR.

    A page is treated as scanned when:
    - It yields fewer than `min_chars_per_page` non-whitespace characters AND
      either has zero text or contains embedded image(s).
    """
    compact = "".join(extracted_text.split())
    if not compact:
        return True
    if has_images and len(compact) < min_chars_per_page:
        return True
    return False


def ocr_image_with_tesseract(
    image: Any,
    *,
    lang: str = "eng",
    tesseract_cmd: Optional[str] = None,
    ocr_fn: Optional[Callable[[Any, str], str]] = None,
) -> str:
    """Run Tesseract OCR on a PIL Image (or injected `ocr_fn` for unit testing)."""
    if ocr_fn is not None:
        return (ocr_fn(image, lang) or "").strip()

    binary = tesseract_cmd or find_tesseract_binary()
    if not binary:
        raise RuntimeError(
            "Tesseract OCR executable not found. Install Tesseract OCR or set TESSERACT_CMD."
        )

    import pytesseract

    pytesseract.pytesseract.tesseract_cmd = binary
    text = pytesseract.image_to_string(image, lang=lang)
    return (text or "").strip()
