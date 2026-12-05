"""
Language detection for Arabic, English, and mixed input.

Uses Unicode code-point ranges for Arabic script detection and a simple
heuristic for English.  No external NLP library is required.
"""

from __future__ import annotations

import re
import unicodedata


# Arabic Unicode block: U+0600 – U+06FF  (+ supplemental ranges)
_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def detect_language(text: str) -> str:
    """Detect the dominant language of *text*.

    Returns
    -------
    str
        ``'ar'`` for Arabic, ``'en'`` for English, ``'mixed'`` when both
        scripts are significantly present, or the configured default when
        detection is inconclusive.
    """
    if not text or not text.strip():
        return "en"  # default for empty input

    arabic_chars = len(_ARABIC_RE.findall(text))
    latin_chars = len(_LATIN_RE.findall(text))
    total = arabic_chars + latin_chars

    if total == 0:
        # Possibly numbers / punctuation only
        return "en"

    arabic_ratio = arabic_chars / total
    latin_ratio = latin_chars / total

    # Thresholds: if one script dominates (>80%), classify as that language.
    # If both are present in meaningful proportion, classify as mixed.
    if arabic_ratio > 0.8:
        return "ar"
    if latin_ratio > 0.8:
        return "en"
    return "mixed"


def is_arabic(text: str) -> bool:
    """Return True if the text is predominantly Arabic."""
    return detect_language(text) == "ar"


def is_english(text: str) -> bool:
    """Return True if the text is predominantly English."""
    return detect_language(text) == "en"


def response_language(detected: str) -> str:
    """Choose the language for user-facing responses.

    For ``'mixed'`` input, we default to Arabic since the user is
    comfortable with Arabic script.
    """
    if detected in ("ar", "mixed"):
        return "ar"
    return "en"
