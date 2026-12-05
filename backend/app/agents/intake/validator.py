"""Deterministic validation for patient intake messages and context."""

from __future__ import annotations

from .config import IntakeAgentConfig
from .schemas import PatientContext, ValidationError


def validate_input_message(message: str, config: IntakeAgentConfig) -> list[ValidationError]:
    errors: list[ValidationError] = []
    if not message or not message.strip():
        errors.append(
            ValidationError(
                field="user_message",
                message="Message is empty. Please provide your medical information.",
                value=message,
            )
        )
        return errors

    if len(message) > config.max_input_length:
        errors.append(
            ValidationError(
                field="user_message",
                message=f"Message exceeds maximum length of {config.max_input_length} characters.",
                value=f"length={len(message)}",
            )
        )
    return errors


def validate_patient_context(ctx: PatientContext, config: IntakeAgentConfig) -> list[ValidationError]:
    errors: list[ValidationError] = []

    if ctx.age is not None:
        if ctx.age < config.min_age:
            errors.append(
                ValidationError(
                    field="age",
                    message=f"Age {ctx.age} is below the minimum ({config.min_age}).",
                    value=ctx.age,
                )
            )
        if ctx.age > config.max_age:
            errors.append(
                ValidationError(
                    field="age",
                    message=f"Age {ctx.age} exceeds the maximum ({config.max_age}).",
                    value=ctx.age,
                )
            )

    if ctx.scan_modality is not None:
        normalised = ctx.scan_modality.strip().lower().replace("-", "_").replace(" ", "_")
        if normalised not in config.supported_modalities:
            errors.append(
                ValidationError(
                    field="scan_modality",
                    message=(
                        f"Unsupported scan modality '{ctx.scan_modality}'. "
                        f"Supported: {', '.join(config.supported_modalities)}."
                    ),
                    value=ctx.scan_modality,
                )
            )

    if len(ctx.symptoms) > config.max_symptoms:
        errors.append(
            ValidationError(
                field="symptoms",
                message=f"Too many symptoms reported ({len(ctx.symptoms)}). Maximum is {config.max_symptoms}.",
                value=len(ctx.symptoms),
            )
        )

    if ctx.symptom_duration_days is not None and ctx.symptom_duration_days > 36500:
        errors.append(
            ValidationError(
                field="symptom_duration_days",
                message="Symptom duration exceeds 100 years — please verify.",
                value=ctx.symptom_duration_days,
            )
        )

    return errors
