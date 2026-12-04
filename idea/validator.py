"""
Deterministic validation for patient intake data.

Validates extracted information against schema constraints and
business rules.  Returns a list of :class:`ValidationError` objects
rather than raising exceptions, so that the agent can report all
problems at once.
"""

from __future__ import annotations

import logging

from intake_agent.config import IntakeAgentConfig
from intake_agent.schemas import PatientContext, ValidationError

logger = logging.getLogger(__name__)


def validate_input_message(message: str, config: IntakeAgentConfig) -> list[ValidationError]:
    """Validate the raw user message before extraction.

    Returns
    -------
    list[ValidationError]
        Empty list when the message is acceptable.
    """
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


def validate_patient_context(
    ctx: PatientContext,
    config: IntakeAgentConfig,
) -> list[ValidationError]:
    """Validate a :class:`PatientContext` against business rules.

    This runs *after* extraction and merging.  Pydantic already enforces
    type/range constraints; this layer adds cross-field and domain rules.

    Returns
    -------
    list[ValidationError]
        Empty list when no issues are found.
    """
    errors: list[ValidationError] = []

    # Age range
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

    # Scan modality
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

    # Symptom count cap
    if len(ctx.symptoms) > config.max_symptoms:
        errors.append(
            ValidationError(
                field="symptoms",
                message=f"Too many symptoms reported ({len(ctx.symptoms)}). Maximum is {config.max_symptoms}.",
                value=len(ctx.symptoms),
            )
        )

    # Duration sanity
    if ctx.symptom_duration_days is not None and ctx.symptom_duration_days > 36500:
        errors.append(
            ValidationError(
                field="symptom_duration_days",
                message="Symptom duration exceeds 100 years — please verify.",
                value=ctx.symptom_duration_days,
            )
        )

    return errors
