"""
Pydantic v2 schemas for the Intake Agent.

╔═══════════════════════════════════════════════════════════════════════╗
║  PROVISIONAL SCHEMA — TEAM CONFIRMATION REQUIRED                     ║
║                                                                       ║
║  The architecture discussion mentions 13 input features. No formal   ║
║  contract was found in the existing project. The fields below are     ║
║  derived from the project requirements and common chest X-ray         ║
║  clinical metadata. The final 13-feature list MUST be confirmed by   ║
║  all team members before v1.0 release.                                ║
║                                                                       ║
║  Current provisional fields (13):                                     ║
║   1. age                                                              ║
║   2. sex                                                              ║
║   3. symptoms                                                         ║
║   4. symptom_duration_days                                            ║
║   5. medical_history                                                  ║
║   6. current_medications                                              ║
║   7. allergies                                                        ║
║   8. smoking_status                                                   ║
║   9. scan_modality                                                    ║
║  10. scan_region                                                      ║
║  11. clinical_indication                                              ║
║  12. previous_imaging                                                 ║
║  13. additional_notes                                                 ║
╚═══════════════════════════════════════════════════════════════════════╝
"""

from __future__ import annotations

import enum
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class Sex(str, enum.Enum):
    """Biological sex options relevant to radiological interpretation."""
    MALE = "male"
    FEMALE = "female"
    UNKNOWN = "unknown"


class SmokingStatus(str, enum.Enum):
    CURRENT = "current"
    FORMER = "former"
    NEVER = "never"
    UNKNOWN = "unknown"


class IntakeStatus(str, enum.Enum):
    """High-level status of the intake process."""
    COLLECTING = "collecting_information"
    READY = "ready"
    NEEDS_CLARIFICATION = "needs_clarification"
    INVALID_INPUT = "invalid_input"
    SAFETY_ESCALATION = "safety_escalation"


class SafetyFlagLevel(str, enum.Enum):
    INFO = "info"
    WARNING = "warning"
    URGENT = "urgent"


# ---------------------------------------------------------------------------
# Nested models
# ---------------------------------------------------------------------------

class SymptomEntry(BaseModel):
    """A single reported symptom with optional duration."""
    name: str = Field(..., min_length=1, max_length=200)
    duration_days: float | None = Field(default=None, ge=0)
    severity: str | None = Field(default=None, max_length=50)
    notes: str | None = Field(default=None, max_length=500)


class MedicationEntry(BaseModel):
    """A current medication reported by the patient."""
    name: str = Field(..., min_length=1, max_length=200)
    dosage: str | None = Field(default=None, max_length=100)
    frequency: str | None = Field(default=None, max_length=100)


class ValidationError(BaseModel):
    """A single validation error."""
    field: str
    message: str
    value: Any = None


class SafetyFlag(BaseModel):
    """A safety concern raised during intake."""
    level: SafetyFlagLevel
    code: str
    message_en: str
    message_ar: str


# ---------------------------------------------------------------------------
# PatientContext — the main structured output
# ---------------------------------------------------------------------------

class PatientContext(BaseModel):
    """Structured patient information collected by the Intake Agent.

    This is the central data object passed to downstream agents (ML prediction,
    explainer, RAG, safeguards).  Every field is optional because the intake
    process is incremental — fields are populated as the user provides data.

    **Provisional schema — 13 features.  See module docstring.**
    """

    # 1. Demographics
    age: int | None = Field(default=None, ge=0, le=120, description="Patient age in years")
    sex: Sex | None = Field(default=None, description="Biological sex")

    # 2. Symptoms
    symptoms: list[SymptomEntry] = Field(default_factory=list, description="Reported symptoms")
    symptom_duration_days: float | None = Field(
        default=None, ge=0,
        description="Overall symptom duration in days (convenience / summary field)",
    )

    # 3. History
    medical_history: list[str] = Field(default_factory=list, description="Relevant past medical conditions")
    current_medications: list[MedicationEntry] = Field(default_factory=list, description="Current medications")
    allergies: list[str] = Field(default_factory=list, description="Known allergies")
    smoking_status: SmokingStatus | None = Field(default=None, description="Smoking history")

    # 4. Imaging / scan
    scan_modality: str | None = Field(default=None, description="Imaging modality, e.g. 'chest_xray'")
    scan_region: str | None = Field(default=None, description="Body region scanned, e.g. 'chest'")

    # 5. Clinical context
    clinical_indication: str | None = Field(
        default=None, max_length=1000,
        description="Reason for the scan as stated by the referring physician or patient",
    )
    previous_imaging: bool | None = Field(
        default=None,
        description="Whether the patient has had prior imaging of the same region",
    )
    additional_notes: str | None = Field(
        default=None, max_length=2000,
        description="Any extra clinical context provided by the user",
    )

    # Metadata (not counted as clinical features)
    original_message: str | None = Field(default=None, exclude=True, description="Raw user message (not forwarded)")
    preferred_language: str | None = Field(default=None, description="User's preferred response language ('ar' or 'en')")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("scan_modality")
    @classmethod
    def _normalise_modality(cls, v: str | None) -> str | None:
        if v is not None:
            return v.strip().lower().replace("-", "_").replace(" ", "_")
        return v

    def filled_field_names(self) -> set[str]:
        """Return names of clinical fields that have been populated."""
        filled: set[str] = set()
        for name in _CLINICAL_FIELDS:
            val = getattr(self, name)
            if val is not None and val != [] and val != "":
                filled.add(name)
        return filled

    model_config = {"json_schema_extra": {"title": "PatientContext"}}


# The 13 provisional clinical fields
_CLINICAL_FIELDS: list[str] = [
    "age",
    "sex",
    "symptoms",
    "symptom_duration_days",
    "medical_history",
    "current_medications",
    "allergies",
    "smoking_status",
    "scan_modality",
    "scan_region",
    "clinical_indication",
    "previous_imaging",
    "additional_notes",
]


# ---------------------------------------------------------------------------
# IntakeResult — returned by IntakeAgent.process()
# ---------------------------------------------------------------------------

class IntakeResult(BaseModel):
    """Complete result of a single intake processing step."""

    status: IntakeStatus
    detected_language: str = Field(description="'ar', 'en', or 'mixed'")
    patient_context: PatientContext
    missing_fields: list[str] = Field(default_factory=list)
    follow_up_question: str | None = Field(default=None)
    validation_errors: list[ValidationError] = Field(default_factory=list)
    safety_flags: list[SafetyFlag] = Field(default_factory=list)
    is_ready_for_prediction: bool = Field(default=False)

    model_config = {"json_schema_extra": {"title": "IntakeResult"}}
