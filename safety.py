"""
Intake safety rules.

The Intake Agent must NEVER:
  1. Provide a definitive medical diagnosis.
  2. Prescribe medication or treatment.
  3. Fabricate medical information.
  4. Assume a patient has a disease.
  5. Replace uncertainty with fabricated certainty.
  6. Claim it has reviewed an X-ray without actual image analysis.

When explicit emergency warning signs are reported, the agent produces
a safety flag recommending the user seek urgent medical evaluation.
"""

from __future__ import annotations

import re

from intake_agent.config import IntakeAgentConfig
from intake_agent.schemas import PatientContext, SafetyFlag, SafetyFlagLevel


def check_safety(
    text: str,
    ctx: PatientContext,
    config: IntakeAgentConfig,
    language: str,
) -> list[SafetyFlag]:
    """Run all deterministic safety checks.

    Parameters
    ----------
    text:
        The raw user message.
    ctx:
        Current patient context (after extraction).
    config:
        Agent configuration.
    language:
        Detected language.

    Returns
    -------
    list[SafetyFlag]
        Any safety flags raised.  Empty list means no concerns.
    """
    flags: list[SafetyFlag] = []

    # --- Emergency symptom detection ---
    flags.extend(_check_emergency_keywords(text, config))

    # --- Diagnosis request detection ---
    flags.extend(_check_diagnosis_request(text))

    return flags


# ---------------------------------------------------------------------------
# Emergency keywords
# ---------------------------------------------------------------------------

_NEGATION_EN = re.compile(
    r"(?:\b(?:no|not|without|denies?|denied|never\s+had)\s+(?:\w+\s+){0,2})$",
    re.IGNORECASE,
)
_NEGATION_AR = re.compile(
    r"(?:(?:لا\s*يوجد|مفيش|ما\s*فيش|معنديش|ما\s*عنديش|بدون|لا\s*أعاني\s*من|لا\s*اعاني\s*من)\s+(?:\S+\s+){0,2})$",
)


def _normalize_arabic(text: str) -> str:
    """Normalise common Arabic orthographic variants (alef, taa marbuta, alef maqsura)."""
    return (
        text.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
    )


def _is_negated(text: str, match_start: int) -> bool:
    prefix = text[max(0, match_start - 40):match_start]
    return bool(_NEGATION_EN.search(prefix) or _NEGATION_AR.search(prefix))


def _check_emergency_keywords(text: str, config: IntakeAgentConfig) -> list[SafetyFlag]:
    """Flag messages that mention potential emergency symptoms."""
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
                            f"⚠️ You mentioned '{keyword}'. If you are experiencing "
                            "a medical emergency, please seek immediate medical attention "
                            "or call your local emergency number. This system is not a "
                            "substitute for emergency medical care."
                        ),
                        message_ar=(
                            f"⚠️ لقد ذكرت '{keyword}'. إذا كنت تعاني من حالة طوارئ طبية، "
                            "يرجى طلب الرعاية الطبية الفورية أو الاتصال برقم الطوارئ المحلي. "
                            "هذا النظام لا يغني عن الرعاية الطبية الطارئة."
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
                        "⚠️ You mentioned symptoms that may indicate a medical "
                        "emergency. Please seek immediate medical attention or call "
                        "your local emergency number."
                    ),
                    message_ar=(
                        "⚠️ لقد ذكرت أعراض قد تشير إلى حالة طوارئ طبية. "
                        "يرجى طلب الرعاية الطبية الفورية أو الاتصال برقم الطوارئ المحلي."
                    ),
                )
            )
            break

    return flags


# ---------------------------------------------------------------------------
# Diagnosis request detection
# ---------------------------------------------------------------------------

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
    """Detect when the user asks for a diagnosis from the intake step."""
    flags: list[SafetyFlag] = []

    if _DIAG_REQUEST_EN.search(text) or _DIAG_REQUEST_AR.search(text):
        flags.append(
            SafetyFlag(
                level=SafetyFlagLevel.INFO,
                code="DIAGNOSIS_REQUEST",
                message_en=(
                    "I understand you'd like a diagnosis. My role is to collect "
                    "your medical information accurately. The diagnostic analysis "
                    "will be performed by the medical imaging and analysis modules "
                    "after your information is complete."
                ),
                message_ar=(
                    "أنا فاهم إنك عايز تعرف التشخيص. دوري هو جمع المعلومات "
                    "الطبية بتاعتك بدقة. التحليل التشخيصي هيتم عن طريق "
                    "وحدات التحليل الطبي والأشعة بعد ما المعلومات تكتمل."
                ),
            )
        )

    return flags
