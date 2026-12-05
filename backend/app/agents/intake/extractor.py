"""Deterministic bilingual (Arabic & English) medical information extractor."""

from __future__ import annotations

import re
from typing import Any

from .schemas import Sex, SmokingStatus, SymptomEntry

_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

_AGE_EN = re.compile(
    r"""
    (?:i\s*(?:am|'m)\s+(\d{1,3})\s*(?:years?\s*old)?)|
    (?:age\s*[:=]?\s*(\d{1,3}))|
    (?:(\d{1,3})\s*(?:[-\s]?years?[-\s]?old|y/?o\b))
    """,
    re.IGNORECASE | re.VERBOSE,
)

_AGE_AR = re.compile(
    r"""
    (?:عمري|سني)\s*(\d{1,3})\s*(?:سنة|سنه|عام)?|
    (?:عندي\s*(\d{1,3})\s*(?:سنة|سنه|عام))|
    (?:(\d{1,3})\s*(?:سنة|سنه|عام))
    """,
    re.VERBOSE,
)

_SEX_MALE_EN = re.compile(r"\b(?:male|man|boy)\b", re.IGNORECASE)
_SEX_FEMALE_EN = re.compile(r"\b(?:female|woman|girl)\b", re.IGNORECASE)
_SEX_MALE_AR = re.compile(r"\b(?:ذكر|رجل|ولد|راجل)\b")
_SEX_FEMALE_AR = re.compile(r"\b(?:أنثى|انثى|بنت|ست|سيدة|امرأة)\b")

_DURATION_EN = re.compile(
    r"(?:for|since|past|last)\s+(\d+\.?\d*)\s*(day|days|week|weeks|month|months|hour|hours|year|years)",
    re.IGNORECASE,
)
_DURATION_AR = re.compile(
    r"(?:منذ|من|بقالي|بقالى|لمدة|خلال)\s*(\d+\.?\d*)\s*(يوم|أيام|ايام|اسبوع|أسبوع|اسابيع|أسابيع|شهر|أشهر|اشهر|سنة|سنين|ساعة|ساعات)|"
    r"(\d+\.?\d*)\s*(يوم|أيام|ايام|اسبوع|أسبوع|اسابيع|أسابيع|شهر|أشهر|اشهر|ساعة|ساعات)",
)

_SMOKING_EN = re.compile(r"\b(?:smok(?:er?|ing)|cigarette|tobacco)\b", re.IGNORECASE)
_NON_SMOKING_EN = re.compile(r"\b(?:non[\s-]?smoker|never\s+smoked?|don'?t\s+smoke)\b", re.IGNORECASE)
_FORMER_SMOKING_EN = re.compile(r"\b(?:ex[\s-]?smoker|former\s+smoker|quit\s+smoking|stopped?\s+smoking)\b", re.IGNORECASE)
_SMOKING_AR = re.compile(r"(?:مدخن|بدخن|تدخين|سجاير|سجائر)")
_NON_SMOKING_AR = re.compile(r"(?:مش\s*مدخن|مش\s*بدخن|لا\s*أدخن|لا\s*ادخن|مبدخنش|غير\s*مدخن)")
_FORMER_SMOKING_AR = re.compile(r"(?:مدخن\s*سابق|بطلت\s*تدخين|وقفت\s*تدخين)")

_MODALITY_MAP: list[tuple[re.Pattern, str]] = [
    (
        re.compile(
            r"\b(?:chest\s*x[\s-]?ray|cxr)\b|(?:أشعة|اشعة|اشعه)\s*(?:على\s*)?(?:ال)?صدر",
            re.IGNORECASE,
        ),
        "chest_xray",
    ),
    (
        re.compile(
            r"\b(?:bone\s*x[\s-]?ray|fracture\s*x[\s-]?ray|orthopedic\s*x[\s-]?ray)\b|"
            r"(?:أشعة|اشعة|اشعه)\s*(?:على\s*)?(?:ال)?(?:عظام|عظم|يد|ذراع|معصم|كتف|رجل|ساق|كاحل|مرفق|إصبع)",
            re.IGNORECASE,
        ),
        "bone_xray",
    ),
    (
        re.compile(r"\b(?:x[\s-]?ray|radiograph)\b|(?:أشعة|اشعة|اشعه)(?:\s*عادية|\s*سينية)?", re.IGNORECASE),
        "xray",
    ),
    (re.compile(r"\b(?:ct\s*scan|cat\s*scan)\b|(?:أشعة|اشعة|اشعه)\s*(?:مقطعية|مقطعيه)", re.IGNORECASE), "ct"),
    (re.compile(r"\b(?:mri)\b|(?:رنين\s*مغناطيسي)", re.IGNORECASE), "mri"),
    (
        re.compile(r"\b(?:ultrasound)\b|(?:سونار|موجات\s*صوتية|موجات\s*صوتيه)", re.IGNORECASE),
        "ultrasound",
    ),
]

_REGION_MAP: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(?:chest|lung|thorax)\b|صدر|رئة", re.IGNORECASE), "chest"),
    (re.compile(r"\b(?:wrist)\b|معصم|رسغ", re.IGNORECASE), "wrist"),
    (re.compile(r"\b(?:hand|finger)\b|يد|كف|إصبع|اصبع", re.IGNORECASE), "hand"),
    (re.compile(r"\b(?:elbow)\b|مرفق|كوع", re.IGNORECASE), "elbow"),
    (re.compile(r"\b(?:shoulder)\b|كتف", re.IGNORECASE), "shoulder"),
    (re.compile(r"\b(?:forearm|arm|humerus)\b|ذراع|ساعد|عضد", re.IGNORECASE), "arm"),
    (re.compile(r"\b(?:ankle|foot|leg|knee)\b|كاحل|قدم|رجل|ساق|ركبة", re.IGNORECASE), "lower_limb"),
]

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
    (re.compile(r"\b(?:fall|fell|trauma|injury)\b", re.IGNORECASE), "trauma / fall"),
    (re.compile(r"\b(?:bruis(?:e|ing)|tenderness|deformity)\b", re.IGNORECASE), "localized tenderness / bruising"),
    (re.compile(r"\b(?:limb|arm|wrist|hand|leg|ankle|bone)\s*pain\b", re.IGNORECASE), "limb / bone pain"),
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
    (re.compile(r"وقع[ت]?|سقوط|خبط[ةه]|حادث"), "trauma / fall"),
    (re.compile(r"كدم[ةه]|ازرقاق|تشوه"), "localized tenderness / bruising"),
    (re.compile(r"ألم\s*(?:في\s*)?(?:ال)?(?:يد|ذراع|معصم|كتف|رجل|ساق|عظم)|وجع\s*(?:في\s*)?(?:ال)?(?:يد|ذراع|رجل|عظم)"), "limb / bone pain"),
]

_DURATION_MULTIPLIER: dict[str, float] = {
    "hour": 1 / 24, "hours": 1 / 24, "ساعة": 1 / 24, "ساعات": 1 / 24,
    "day": 1, "days": 1, "يوم": 1, "أيام": 1, "ايام": 1,
    "week": 7, "weeks": 7, "اسبوع": 7, "أسبوع": 7, "اسابيع": 7, "أسابيع": 7,
    "month": 30, "months": 30, "شهر": 30, "أشهر": 30, "اشهر": 30,
    "year": 365, "years": 365, "سنة": 365, "سنين": 365,
}

_NEGATION_PREFIX_EN = re.compile(
    r"(?:\b(?:no|not|without|denies?|denied|never\s+had)\s+(?:\w+\s+){0,2})$",
    re.IGNORECASE,
)
_NEGATION_PREFIX_AR = re.compile(
    r"(?:(?:لا\s*يوجد|مفيش|ما\s*فيش|معنديش|ما\s*عنديش|بدون|لا\s*أعاني\s*من|لا\s*اعاني\s*من)\s+(?:\S+\s+){0,2})$",
)


def _is_negated(text: str, match_start: int) -> bool:
    prefix = text[max(0, match_start - 40) : match_start]
    return bool(_NEGATION_PREFIX_EN.search(prefix) or _NEGATION_PREFIX_AR.search(prefix))


def _parse_duration_days(value: str, unit: str) -> float | None:
    try:
        num = float(value)
    except ValueError:
        return None
    multiplier = _DURATION_MULTIPLIER.get(unit.lower().strip())
    if multiplier is None:
        return None
    return round(num * multiplier, 2)


def extract_information(text: str, language: str) -> dict[str, Any]:
    norm = text.translate(_ARABIC_DIGITS)
    result: dict[str, Any] = {}

    for pattern in (_AGE_EN, _AGE_AR):
        match = pattern.search(norm)
        if match:
            for group in match.groups():
                if group is not None:
                    try:
                        result["age"] = int(group)
                        break
                    except ValueError:
                        continue
            if "age" in result:
                break

    if _SEX_FEMALE_EN.search(norm) or _SEX_FEMALE_AR.search(norm):
        result["sex"] = Sex.FEMALE
    elif _SEX_MALE_EN.search(norm) or _SEX_MALE_AR.search(norm):
        result["sex"] = Sex.MALE

    found: dict[str, SymptomEntry] = {}
    for symptom_list in (_SYMPTOMS_EN, _SYMPTOMS_AR):
        for pattern, name in symptom_list:
            match = pattern.search(norm)
            if match and name not in found and not _is_negated(norm, match.start()):
                found[name] = SymptomEntry(name=name)
    if found:
        result["symptoms"] = list(found.values())

    for pattern in (_DURATION_EN, _DURATION_AR):
        match = pattern.search(norm)
        if match:
            groups = [g for g in match.groups() if g is not None]
            if len(groups) >= 2:
                days = _parse_duration_days(groups[0], groups[1])
                if days is not None:
                    result["symptom_duration_days"] = days
                    break

    if _NON_SMOKING_EN.search(norm) or _NON_SMOKING_AR.search(norm):
        result["smoking_status"] = SmokingStatus.NEVER
    elif _FORMER_SMOKING_EN.search(norm) or _FORMER_SMOKING_AR.search(norm):
        result["smoking_status"] = SmokingStatus.FORMER
    elif _SMOKING_EN.search(norm) or _SMOKING_AR.search(norm):
        result["smoking_status"] = SmokingStatus.CURRENT

    for pattern, modality in _MODALITY_MAP:
        if pattern.search(norm):
            result["scan_modality"] = modality
            break

    for pattern, region in _REGION_MAP:
        if pattern.search(norm):
            result["scan_region"] = region
            break

    return result
