"""
Deterministic medical information extraction from free-text messages.

This module uses regex and keyword matching to extract structured fields
from user messages in Arabic and English.  It does **not** diagnose or
interpret — it only identifies explicitly stated information.

If an LLM provider is enabled, the extracted data can be augmented by
LLM-based parsing, but the deterministic layer always runs first and
the LLM output is validated against the same Pydantic schemas.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from intake_agent.schemas import (
    MedicationEntry,
    PatientContext,
    Sex,
    SmokingStatus,
    SymptomEntry,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

# Age patterns
_AGE_EN = re.compile(
    r"""
    (?:i\s*(?:am|'m)\s+(\d{1,3})\s*(?:years?\s*old)?)|     # I am 45 / I'm 45 years old
    (?:age\s*[:=]?\s*(\d{1,3}))|                             # age: 45  / age 45
    (?:(\d{1,3})\s*(?:[-\s]?years?[-\s]?old|y/?o\b))         # 45 years old / 45-year-old / 45yo
    """,
    re.IGNORECASE | re.VERBOSE,
)

_AGE_AR = re.compile(
    r"""
    (?:عمري|سني)\s*(\d{1,3})\s*(?:سنة|سنه|عام)?|            # عمري 45 / سني 45 سنة
    (?:عندي\s*(\d{1,3})\s*(?:سنة|سنه|عام))|                  # عندي 45 سنة (requires unit to avoid 'عندي 3 أيام')
    (?:(\d{1,3})\s*(?:سنة|سنه|عام))                          # 45 سنة
    """,
    re.VERBOSE,
)

# Sex patterns
_SEX_MALE_EN = re.compile(r"\b(?:male|man|boy)\b", re.IGNORECASE)
_SEX_FEMALE_EN = re.compile(r"\b(?:female|woman|girl)\b", re.IGNORECASE)
_SEX_MALE_AR = re.compile(r"\b(?:ذكر|رجل|ولد|راجل)\b")
_SEX_FEMALE_AR = re.compile(r"\b(?:أنثى|انثى|بنت|ست|سيدة|امرأة)\b")

# Duration patterns (days, weeks, months)
_DURATION_EN = re.compile(
    r"(?:for|since|past|last)\s+(\d+\.?\d*)\s*(day|days|week|weeks|month|months|hour|hours|year|years)",
    re.IGNORECASE,
)
_DURATION_AR = re.compile(
    r"(?:منذ|من|بقالي|بقالى|لمدة|خلال)\s*(\d+\.?\d*)\s*(يوم|أيام|ايام|اسبوع|أسبوع|اسابيع|أسابيع|شهر|أشهر|اشهر|سنة|سنين|ساعة|ساعات)|"
    r"(\d+\.?\d*)\s*(يوم|أيام|ايام|اسبوع|أسبوع|اسابيع|أسابيع|شهر|أشهر|اشهر|ساعة|ساعات)",
)

# Smoking
_SMOKING_EN = re.compile(r"\b(?:smok(?:er?|ing)|cigarette|tobacco)\b", re.IGNORECASE)
_NON_SMOKING_EN = re.compile(r"\b(?:non[\s-]?smoker|never\s+smoked?|don'?t\s+smoke)\b", re.IGNORECASE)
_FORMER_SMOKING_EN = re.compile(r"\b(?:ex[\s-]?smoker|former\s+smoker|quit\s+smoking|stopped?\s+smoking)\b", re.IGNORECASE)
_SMOKING_AR = re.compile(r"(?:مدخن|بدخن|تدخين|سجاير|سجائر)")
_NON_SMOKING_AR = re.compile(r"(?:مش\s*مدخن|مش\s*بدخن|لا\s*أدخن|لا\s*ادخن|مبدخنش|غير\s*مدخن)")
_FORMER_SMOKING_AR = re.compile(r"(?:مدخن\s*سابق|بطلت\s*تدخين|وقفت\s*تدخين)")

# Scan modality (do NOT match bare 'صدر' — that is a body region, not an imaging modality)
_MODALITY_MAP: dict[re.Pattern, str] = {
    re.compile(r"\b(?:chest\s*x[\s-]?ray|cxr)\b|(?:أشعة|اشعة|اشعه)\s*(?:على\s*)?(?:ال)?صدر", re.IGNORECASE): "chest_xray",
    re.compile(r"\b(?:x[\s-]?ray|radiograph)\b|(?:أشعة|اشعة|اشعه)(?:\s*عادية|\s*سينية)?", re.IGNORECASE): "xray",
    re.compile(r"\b(?:ct\s*scan|cat\s*scan)\b|(?:أشعة|اشعة|اشعه)\s*(?:مقطعية|مقطعيه)", re.IGNORECASE): "ct",
    re.compile(r"\b(?:mri)\b|(?:رنين\s*مغناطيسي)", re.IGNORECASE): "mri",
    re.compile(r"\b(?:ultrasound)\b|(?:سونار|موجات\s*صوتية|موجات\s*صوتيه)", re.IGNORECASE): "ultrasound",
}

# Common symptom keywords (non-exhaustive — the agent should still capture
# free-text symptoms via LLM or simple noun-phrase extraction)
_SYMPTOMS_EN: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bcough(?:ing)?\b", re.IGNORECASE), "cough"),
    (re.compile(r"\bfever\b", re.IGNORECASE), "fever"),
    (re.compile(r"\bheadache\b", re.IGNORECASE), "headache"),
    (re.compile(r"\bchest\s*pain\b", re.IGNORECASE), "chest pain"),
    (re.compile(r"\bshortness\s*of\s*breath\b", re.IGNORECASE), "shortness of breath"),
    (re.compile(r"\bdifficulty\s*breathing\b", re.IGNORECASE), "difficulty breathing"),
    (re.compile(r"\bwheezing\b", re.IGNORECASE), "wheezing"),
    (re.compile(r"\bfatigue\b", re.IGNORECASE), "fatigue"),
    (re.compile(r"\btiredness\b", re.IGNORECASE), "tiredness"),
    (re.compile(r"\bweight\s*loss\b", re.IGNORECASE), "weight loss"),
    (re.compile(r"\bnight\s*sweats?\b", re.IGNORECASE), "night sweats"),
    (re.compile(r"\bsore\s*throat\b", re.IGNORECASE), "sore throat"),
    (re.compile(r"\bback\s*pain\b", re.IGNORECASE), "back pain"),
    (re.compile(r"\bnausea\b", re.IGNORECASE), "nausea"),
    (re.compile(r"\bvomit(?:ing)?\b", re.IGNORECASE), "vomiting"),
    (re.compile(r"\bdizziness\b", re.IGNORECASE), "dizziness"),
    (re.compile(r"\bswelling\b", re.IGNORECASE), "swelling"),
    (re.compile(r"\bjoint\s*pain\b", re.IGNORECASE), "joint pain"),
    (re.compile(r"\bpalpitation\b", re.IGNORECASE), "palpitation"),
]

_SYMPTOMS_AR: list[tuple[re.Pattern, str]] = [
    (re.compile(r"كح[ةه]|سعال"), "cough"),
    (re.compile(r"سخون[يةه]|حرار[ةه]|حم[ىي]"), "fever"),
    (re.compile(r"صداع"), "headache"),
    (re.compile(r"ألم\s*(?:في\s*)?(?:ال)?صدر|وجع\s*(?:في\s*)?(?:ال)?صدر"), "chest pain"),
    (re.compile(r"ضيق\s*(?:في\s*)?(?:ال)?تنفس|ضيق\s*نفس"), "shortness of breath"),
    (re.compile(r"صعوب[ةه]\s*(?:في\s*)?(?:ال)?تنفس"), "difficulty breathing"),
    (re.compile(r"صفير|أزيز"), "wheezing"),
    (re.compile(r"إرهاق|ارهاق|تعب"), "fatigue"),
    (re.compile(r"فقدان\s*وزن|نحاف[ةه]"), "weight loss"),
    (re.compile(r"عرق\s*(?:ب)?الليل|تعرق\s*ليلي"), "night sweats"),
    (re.compile(r"التهاب\s*(?:في\s*)?(?:ال)?حلق|وجع\s*(?:في\s*)?(?:ال)?زور"), "sore throat"),
    (re.compile(r"ألم\s*(?:في\s*)?(?:ال)?ضهر|وجع\s*(?:في\s*)?(?:ال)?ظهر"), "back pain"),
    (re.compile(r"غثيان"), "nausea"),
    (re.compile(r"قي[ءئ]|استفراغ|ترجيع"), "vomiting"),
    (re.compile(r"دوخ[ةه]"), "dizziness"),
    (re.compile(r"ورم|تورم|انتفاخ"), "swelling"),
]


# ---------------------------------------------------------------------------
# Duration normalisation
# ---------------------------------------------------------------------------

_DURATION_MULTIPLIER: dict[str, float] = {
    "hour": 1 / 24,
    "hours": 1 / 24,
    "ساعة": 1 / 24,
    "ساعات": 1 / 24,
    "day": 1,
    "days": 1,
    "يوم": 1,
    "أيام": 1,
    "ايام": 1,
    "week": 7,
    "weeks": 7,
    "اسبوع": 7,
    "أسبوع": 7,
    "اسابيع": 7,
    "أسابيع": 7,
    "month": 30,
    "months": 30,
    "شهر": 30,
    "أشهر": 30,
    "اشهر": 30,
    "year": 365,
    "years": 365,
    "سنة": 365,
    "سنين": 365,
}


def _parse_duration_days(value: str, unit: str) -> float | None:
    """Convert a numeric value + unit string to days."""
    try:
        num = float(value)
    except ValueError:
        return None
    multiplier = _DURATION_MULTIPLIER.get(unit.lower().strip())
    if multiplier is None:
        return None
    return round(num * multiplier, 2)


# ---------------------------------------------------------------------------
# Public extraction function
# ---------------------------------------------------------------------------

def extract_information(text: str, language: str) -> dict[str, Any]:
    """Extract structured medical intake fields from *text*.

    Parameters
    ----------
    text:
        The raw user message.
    language:
        Detected language (``'ar'``, ``'en'``, or ``'mixed'``).

    Returns
    -------
    dict
        A flat dictionary of extracted fields.  Keys match
        :class:`PatientContext` field names.  Only fields for which
        information was found are included.
    """
    result: dict[str, Any] = {}

    # --- Age ---
    age = _extract_age(text)
    if age is not None:
        result["age"] = age

    # --- Sex ---
    sex = _extract_sex(text)
    if sex is not None:
        result["sex"] = sex

    # --- Symptoms ---
    symptoms = _extract_symptoms(text, language)
    if symptoms:
        result["symptoms"] = symptoms

    # --- Duration ---
    duration = _extract_duration(text, language)
    if duration is not None:
        result["symptom_duration_days"] = duration

    # --- Smoking ---
    smoking = _extract_smoking(text, language)
    if smoking is not None:
        result["smoking_status"] = smoking

    # --- Scan modality ---
    modality = _extract_modality(text)
    if modality is not None:
        result["scan_modality"] = modality

    return result


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _extract_age(text: str) -> int | None:
    for pattern in (_AGE_EN, _AGE_AR):
        match = pattern.search(text)
        if match:
            for group in match.groups():
                if group is not None:
                    try:
                        return int(group)
                    except ValueError:
                        continue
    return None


def _extract_sex(text: str) -> Sex | None:
    if _SEX_FEMALE_EN.search(text) or _SEX_FEMALE_AR.search(text):
        return Sex.FEMALE
    if _SEX_MALE_EN.search(text) or _SEX_MALE_AR.search(text):
        return Sex.MALE
    return None


_NEGATION_PREFIX_EN = re.compile(
    r"(?:\b(?:no|not|without|denies?|denied|never\s+had)\s+(?:\w+\s+){0,2})$",
    re.IGNORECASE,
)
_NEGATION_PREFIX_AR = re.compile(
    r"(?:(?:لا\s*يوجد|مفيش|ما\s*فيش|معنديش|ما\s*عنديش|بدون|لا\s*أعاني\s*من|لا\s*اعاني\s*من)\s+(?:\S+\s+){0,2})$",
)


def _is_negated(text: str, match_start: int) -> bool:
    """Return True if the matched span is immediately preceded by a negation cue."""
    prefix = text[max(0, match_start - 40):match_start]
    return bool(_NEGATION_PREFIX_EN.search(prefix) or _NEGATION_PREFIX_AR.search(prefix))


def _extract_symptoms(text: str, language: str) -> list[SymptomEntry]:
    found: dict[str, SymptomEntry] = {}  # deduplicate by normalised name

    symptom_lists = []
    if language in ("en", "mixed"):
        symptom_lists.append(_SYMPTOMS_EN)
    if language in ("ar", "mixed"):
        symptom_lists.append(_SYMPTOMS_AR)
    # Always try both for safety
    if language == "en":
        symptom_lists.append(_SYMPTOMS_AR)
    elif language == "ar":
        symptom_lists.append(_SYMPTOMS_EN)

    for symptom_list in symptom_lists:
        for pattern, name in symptom_list:
            match = pattern.search(text)
            if match and name not in found and not _is_negated(text, match.start()):
                found[name] = SymptomEntry(name=name)

    return list(found.values())


def _extract_duration(text: str, language: str) -> float | None:
    for pattern in (_DURATION_EN, _DURATION_AR):
        match = pattern.search(text)
        if match:
            groups = [g for g in match.groups() if g is not None]
            if len(groups) >= 2:
                days = _parse_duration_days(groups[0], groups[1])
                if days is not None:
                    return days
    return None


def _extract_smoking(text: str, language: str) -> SmokingStatus | None:
    # Check non-smoker / former before smoker (more specific first)
    if _NON_SMOKING_EN.search(text) or _NON_SMOKING_AR.search(text):
        return SmokingStatus.NEVER
    if _FORMER_SMOKING_EN.search(text) or _FORMER_SMOKING_AR.search(text):
        return SmokingStatus.FORMER
    if _SMOKING_EN.search(text) or _SMOKING_AR.search(text):
        return SmokingStatus.CURRENT
    return None


def _extract_modality(text: str) -> str | None:
    for pattern, modality in _MODALITY_MAP.items():
        if pattern.search(text):
            return modality
    return None
