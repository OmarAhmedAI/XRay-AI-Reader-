"""Pydantic v2 schemas for the Bilingual Intake Agent."""

from __future__ import annotations

import enum
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field, field_validator


class Sex(str, enum.Enum):
    MALE = "male"
    FEMALE = "female"
    UNKNOWN = "unknown"


class SmokingStatus(str, enum.Enum):
    CURRENT = "current"
    FORMER = "former"
    NEVER = "never"
    UNKNOWN = "unknown"


class IntakeStatus(str, enum.Enum):
    COLLECTING = "collecting_information"
    READY = "ready"
    NEEDS_CLARIFICATION = "needs_clarification"
    INVALID_INPUT = "invalid_input"
    SAFETY_ESCALATION = "safety_escalation"


class SafetyFlagLevel(str, enum.Enum):
    INFO = "info"
    WARNING = "warning"
    URGENT = "urgent"


class SymptomEntry(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    duration_days: float | None = Field(default=None, ge=0)
    severity: str | None = Field(default=None, max_length=50)
    notes: str | None = Field(default=None, max_length=500)


class MedicationEntry(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    dosage: str | None = Field(default=None, max_length=100)
    frequency: str | None = Field(default=None, max_length=100)


class ValidationError(BaseModel):
    field: str
    message: str
    value: Any = None


class SafetyFlag(BaseModel):
    level: SafetyFlagLevel
    code: str
    message_en: str
    message_ar: str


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


class PatientContext(BaseModel):
    age: int | None = Field(default=None, ge=0, le=120)
    sex: Sex | None = Field(default=None)
    symptoms: list[SymptomEntry] = Field(default_factory=list)
    symptom_duration_days: float | None = Field(default=None, ge=0)
    medical_history: list[str] = Field(default_factory=list)
    current_medications: list[MedicationEntry] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)
    smoking_status: SmokingStatus | None = Field(default=None)
    scan_modality: str | None = Field(default=None)
    scan_region: str | None = Field(default=None)
    clinical_indication: str | None = Field(default=None, max_length=1000)
    previous_imaging: bool | None = Field(default=None)
    additional_notes: str | None = Field(default=None, max_length=2000)

    original_message: str | None = Field(default=None, exclude=True)
    preferred_language: str | None = Field(default=None)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("scan_modality")
    @classmethod
    def _normalise_modality(cls, v: str | None) -> str | None:
        if v is not None:
            return v.strip().lower().replace("-", "_").replace(" ", "_")
        return v

    def filled_field_names(self) -> set[str]:
        filled: set[str] = set()
        for name in _CLINICAL_FIELDS:
            val = getattr(self, name)
            if val is not None and val != [] and val != "":
                filled.add(name)
        return filled

    model_config = {"json_schema_extra": {"title": "PatientContext"}}


class IntakeResult(BaseModel):
    status: IntakeStatus
    detected_language: str
    patient_context: PatientContext
    missing_fields: list[str] = Field(default_factory=list)
    follow_up_question: str | None = Field(default=None)
    validation_errors: list[ValidationError] = Field(default_factory=list)
    safety_flags: list[SafetyFlag] = Field(default_factory=list)
    is_ready_for_prediction: bool = Field(default=False)

    model_config = {"json_schema_extra": {"title": "IntakeResult"}}
