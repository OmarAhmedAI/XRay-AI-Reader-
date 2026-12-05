"""Missing-information detection and bilingual follow-up question generation."""

from __future__ import annotations

from .config import IntakeAgentConfig
from .schemas import PatientContext

_QUESTIONS_EN: dict[str, str] = {
    "age": "Could you please tell me your age?",
    "sex": "Could you please tell me your biological sex (male/female)?",
    "symptoms": "What symptoms are you currently experiencing?",
    "symptom_duration_days": "How long have you been experiencing these symptoms?",
    "scan_modality": "What type of imaging scan are you uploading (e.g., chest X-ray or bone fracture X-ray)?",
    "medical_history": "Do you have any relevant medical history (e.g., chronic conditions, previous injuries)?",
    "current_medications": "Are you currently taking any medications?",
    "allergies": "Do you have any known allergies?",
    "smoking_status": "What is your smoking status (current smoker, former smoker, or non-smoker)?",
    "scan_region": "Which body region is being scanned?",
    "clinical_indication": "What is the clinical reason for this scan?",
}

_QUESTIONS_AR: dict[str, str] = {
    "age": "ممكن تقولي عمرك كام سنة؟",
    "sex": "ممكن تقولي الجنس (ذكر/أنثى)؟",
    "symptoms": "إيه الأعراض اللي بتحس بيها حالياً؟",
    "symptom_duration_days": "من فضلك، الأعراض بدأت من إمتى؟",
    "scan_modality": "إيه نوع الأشعة (مثلاً أشعة صدر أو أشعة عظام/كسور)؟",
    "medical_history": "عندك أي أمراض مزمنة أو تاريخ طبي مهم؟",
    "current_medications": "بتاخد أي أدوية حالياً؟",
    "allergies": "عندك أي حساسية معروفة؟",
    "smoking_status": "بتدخن؟ (مدخن حالياً / مدخن سابق / غير مدخن)",
    "scan_region": "إيه المنطقة التشريحية في الأشعة؟",
    "clinical_indication": "إيه السبب الطبي للأشعة دي؟",
}


def find_missing_fields(
    ctx: PatientContext,
    config: IntakeAgentConfig,
) -> tuple[list[str], list[str]]:
    filled = ctx.filled_field_names()
    all_clinical = {
        "age", "sex", "symptoms", "symptom_duration_days",
        "medical_history", "current_medications", "allergies",
        "smoking_status", "scan_modality", "scan_region",
        "clinical_indication", "previous_imaging", "additional_notes",
    }
    required_set = set(config.required_fields)
    missing_required = [f for f in config.required_fields if f not in filled]
    missing_optional = [f for f in sorted(all_clinical - required_set) if f not in filled]
    return missing_required, missing_optional


def generate_follow_up_question(
    missing_required: list[str],
    missing_optional: list[str],
    language: str,
    asked_already: set[str] | None = None,
) -> str | None:
    asked = asked_already or set()
    templates = _QUESTIONS_AR if language in ("ar", "mixed") else _QUESTIONS_EN

    for field in missing_required:
        if field not in asked and field in templates:
            return templates[field]

    for field in missing_optional:
        if field not in asked and field in templates:
            return templates[field]

    return None
