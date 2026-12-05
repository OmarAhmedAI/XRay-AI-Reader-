"""Deterministic intake safety checks (emergency escalation + diagnosis requests)."""

from __future__ import annotations

import re

from .config import IntakeAgentConfig
from .schemas import PatientContext, SafetyFlag, SafetyFlagLevel

_NEGATION_EN = re.compile(
    r"(?:\b(?:no|not|without|denies?|denied|never\s+had)\s+(?:\w+\s+){0,2})$",
    re.IGNORECASE,
)
_NEGATION_AR = re.compile(
    r"(?:(?:لا\s*يوجد|مفيش|ما\s*فيش|معنديش|ما\s*عنديش|بدون|لا\s*أعاني\s*من|لا\s*اعاني\s*من)\s+(?:\S+\s+){0,2})$",
)


def _normalize_arabic(text: str) -> str:
    return (
        text.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
    )


def _is_negated(text: str, match_start: int) -> bool:
    prefix = text[max(0, match_start - 40) : match_start]
    return bool(_NEGATION_EN.search(prefix) or _NEGATION_AR.search(prefix))


def _check_emergency_keywords(text: str, config: IntakeAgentConfig) -> list[SafetyFlag]:
    flags: list[SafetyFlag] = []

    for keyword in config.emergency_keywords_en:
        pattern = re.compile(r"\b" + re.escape(keyword) + r"\b", re.IGNORECASE)
        for match in pattern.finditer(text):
            if not _is_negated(text, match.start()):
                flags.append(
                    SafetyFlag(
                        level=SafetyFlagLevel.URGENT,
                        code="EMERGENCY_SYMPTOM",
                        message_en=(
                            f"⚠️ You mentioned '{keyword}'. If you are experiencing a medical emergency, "
                            "please seek immediate medical attention or call your local emergency number."
                        ),
                        message_ar=(
                            f"⚠️ لقد ذكرت '{keyword}'. إذا كنت تعاني من حالة طوارئ طبية، "
                            "يرجى طلب الرعاية الطبية الفورية أو الاتصال برقم الطوارئ المحلي."
                        ),
                    )
                )
                return flags

    norm_text = _normalize_arabic(text)
    for keyword in config.emergency_keywords_ar:
        norm_kw = _normalize_arabic(keyword)
        idx = norm_text.find(norm_kw)
        if idx != -1 and not _is_negated(norm_text, idx):
            flags.append(
                SafetyFlag(
                    level=SafetyFlagLevel.URGENT,
                    code="EMERGENCY_SYMPTOM",
                    message_en=(
                        "⚠️ You mentioned symptoms that may indicate a medical emergency. "
                        "Please seek immediate medical attention or call your local emergency number."
                    ),
                    message_ar=(
                        "⚠️ لقد ذكرت أعراض قد تشير إلى حالة طوارئ طبية. "
                        "يرجى طلب الرعاية الطبية الفورية أو الاتصال برقم الطوارئ المحلي."
                    ),
                )
            )
            break

    return flags


_DIAG_REQUEST_EN = re.compile(
    r"\b(?:what\s+(?:do\s+i\s+have|is\s+(?:my|the)\s+diagnosis|disease|condition)|"
    r"diagnose\s+me|tell\s+me\s+what(?:'s| is)\s+wrong|"
    r"what\s+(?:is|are)\s+(?:my|the)\s+(?:results?|findings?))\b",
    re.IGNORECASE,
)

_DIAG_REQUEST_AR = re.compile(
    r"(?:عندي إيه|ايه المرض|إيه التشخيص|قولي التشخيص|نتيجة الأشعة|"
    r"إيه اللي عندي|تشخيص|ايه التشخيص|ايه اللي فيا|ايه المشكلة)",
)


def _check_diagnosis_request(text: str) -> list[SafetyFlag]:
    flags: list[SafetyFlag] = []
    if _DIAG_REQUEST_EN.search(text) or _DIAG_REQUEST_AR.search(text):
        flags.append(
            SafetyFlag(
                level=SafetyFlagLevel.INFO,
                code="DIAGNOSIS_REQUEST",
                message_en=(
                    "I understand you'd like clarity on your condition. My role is to collect "
                    "patient context accurately; AI imaging review provides preliminary decision support only."
                ),
                message_ar=(
                    "أتفهم رغبتك في معرفة النتيجة. دوري هو جمع المعلومات الطبية بدقة، "
                    "والتحليل بالذكاء الاصطناعي يقدم دعماً مبدئياً للقرار الطبي فقط وليس تشخيصاً نهائياً."
                ),
            )
        )
    return flags


def check_safety(
    text: str,
    ctx: PatientContext,
    config: IntakeAgentConfig,
    language: str,
) -> list[SafetyFlag]:
    flags: list[SafetyFlag] = []
    flags.extend(_check_emergency_keywords(text, config))
    flags.extend(_check_diagnosis_request(text))
    return flags
