"""
Configuration for the Intake Agent.

All settings are configurable and can be overridden at instantiation time.
No hardcoded secrets or credentials.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class IntakeAgentConfig(BaseModel):
    """Configuration for the Intake Agent.

    Attributes:
        max_input_length: Maximum allowed characters in a single user message.
        min_age: Minimum valid patient age in years.
        max_age: Maximum valid patient age in years.
        supported_modalities: Allowed scan/imaging modalities.
        required_fields: Fields that must be present before the case
            is marked ``ready`` for prediction.
        default_language: Fallback language when detection is ambiguous.
        enable_llm: Whether to attempt LLM-based extraction (requires
            provider configuration via environment variables).
        llm_timeout_seconds: Timeout for LLM API calls.
        max_symptoms: Upper bound on the number of symptoms tracked.
        emergency_keywords_en: English keywords/phrases that trigger the
            safety escalation path.
        emergency_keywords_ar: Arabic keywords/phrases that trigger the
            safety escalation path.
    """

    max_input_length: int = Field(default=5000, ge=1)
    min_age: int = Field(default=0, ge=0)
    max_age: int = Field(default=120, le=200)
    supported_modalities: list[str] = Field(
        default_factory=lambda: [
            "chest_xray",
            "xray",
            "ct",
            "mri",
            "ultrasound",
        ]
    )
    required_fields: list[str] = Field(
        default_factory=lambda: [
            "age",
            "sex",
            "symptoms",
            "scan_modality",
        ]
    )
    default_language: str = "en"
    enable_llm: bool = False
    llm_timeout_seconds: int = Field(default=30, ge=1)
    max_symptoms: int = Field(default=50, ge=1)

    # Emergency / urgency keywords  ── deterministic safety layer
    emergency_keywords_en: list[str] = Field(
        default_factory=lambda: [
            "chest pain",
            "difficulty breathing",
            "shortness of breath",
            "cannot breathe",
            "can't breathe",
            "coughing blood",
            "coughing up blood",
            "hemoptysis",
            "severe pain",
            "unconscious",
            "collapse",
            "cardiac arrest",
            "heart attack",
            "stroke",
            "seizure",
            "choking",
            "anaphylaxis",
            "severe bleeding",
            "sudden weakness",
            "loss of consciousness",
        ]
    )
    emergency_keywords_ar: list[str] = Field(
        default_factory=lambda: [
            "ألم في الصدر",
            "ألم بالصدر",
            "وجع في الصدر",
            "صعوبة في التنفس",
            "ضيق تنفس",
            "ضيق في التنفس",
            "مش قادر أتنفس",
            "بصق دم",
            "كحة دم",
            "ألم شديد",
            "فقدان وعي",
            "إغماء",
            "سكتة قلبية",
            "جلطة",
            "نوبة صرع",
            "اختناق",
            "حساسية شديدة",
            "نزيف شديد",
            "ضعف مفاجئ",
        ]
    )

    model_config = {"frozen": False}
