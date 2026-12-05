"""Language detection for Arabic, English, and mixed input."""

from __future__ import annotations

import re

_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def detect_language(text: str) -> str:
    if not text or not text.strip():
        return "en"
    arabic_chars = len(_ARABIC_RE.findall(text))
    latin_chars = len(_LATIN_RE.findall(text))
    total = arabic_chars + latin_chars
    if total == 0:
        return "en"
    arabic_ratio = arabic_chars / total
    latin_ratio = latin_chars / total
    if arabic_ratio > 0.8:
        return "ar"
    if latin_ratio > 0.8:
        return "en"
    return "mixed"


def response_language(detected: str) -> str:
    if detected in ("ar", "mixed"):
        return "ar"
    return "en"
