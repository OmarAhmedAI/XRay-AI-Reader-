"""
Main IntakeAgent — the public interface for the intake module.

Usage::

    from intake_agent import IntakeAgent, IntakeAgentConfig

    agent = IntakeAgent()                        # default config
    result = agent.process("I'm 45, male, I have a cough for 3 days")
    print(result.model_dump_json(indent=2))

The agent is stateless per call.  Conversation-level state (previous
context, questions already asked) is passed in and returned explicitly
so that the LangGraph orchestrator can manage it.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from intake_agent.config import IntakeAgentConfig
from intake_agent.extractor import extract_information
from intake_agent.language_detector import detect_language, response_language
from intake_agent.missing_information import find_missing_fields, generate_follow_up_question
from intake_agent.safety import check_safety
from intake_agent.schemas import (
    IntakeResult,
    IntakeStatus,
    PatientContext,
    SafetyFlagLevel,
    Sex,
    SmokingStatus,
    SymptomEntry,
    MedicationEntry,
)
from intake_agent.validator import validate_input_message, validate_patient_context

logger = logging.getLogger(__name__)


class IntakeAgent:
    """Bilingual medical intake agent.

    Collects, validates, and structures patient information.
    Does NOT diagnose, prescribe, or interpret images.

    Parameters
    ----------
    config:
        Optional configuration override.  Uses sensible defaults when
        omitted.
    """

    def __init__(self, config: IntakeAgentConfig | None = None) -> None:
        self.config = config or IntakeAgentConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(
        self,
        user_message: str,
        existing_context: PatientContext | None = None,
        language: str | None = None,
        asked_fields: set[str] | None = None,
    ) -> IntakeResult:
        """Process a single user message through the intake pipeline.

        Parameters
        ----------
        user_message:
            Raw text from the user (Arabic, English, or mixed).
        existing_context:
            Previously accumulated patient context, if any.
        language:
            Override language detection (``'ar'``, ``'en'``, ``'mixed'``).
        asked_fields:
            Set of field names already asked about to prevent repetition.

        Returns
        -------
        IntakeResult
            Structured result with status, context, missing fields,
            follow-up question, validation errors, and safety flags.
        """
        # 1. Validate raw input
        input_errors = validate_input_message(user_message, self.config)
        if input_errors:
            return IntakeResult(
                status=IntakeStatus.INVALID_INPUT,
                detected_language=language or self.config.default_language,
                patient_context=existing_context or PatientContext(),
                validation_errors=input_errors,
            )

        # 2. Detect language
        detected = language or detect_language(user_message)
        resp_lang = response_language(detected)

        # 3. Extract information
        extracted = extract_information(user_message, detected)
        logger.debug("Extracted fields: %s", list(extracted.keys()))

        # 4. Build / merge context
        ctx = self._merge_context(existing_context, extracted, user_message, resp_lang)

        # 5. Validate merged context
        ctx_errors = validate_patient_context(ctx, self.config)

        # 6. Safety checks
        safety_flags = check_safety(user_message, ctx, self.config, detected)

        # 7. Check for emergency escalation
        has_urgent = any(f.level == SafetyFlagLevel.URGENT for f in safety_flags)
        if has_urgent:
            return IntakeResult(
                status=IntakeStatus.SAFETY_ESCALATION,
                detected_language=detected,
                patient_context=ctx,
                safety_flags=safety_flags,
                validation_errors=ctx_errors,
                follow_up_question=self._emergency_message(resp_lang),
            )

        # 8. Find missing information
        missing_req, missing_opt = find_missing_fields(ctx, self.config)

        # 9. Generate follow-up question
        follow_up = None
        if ctx_errors:
            status = IntakeStatus.INVALID_INPUT
        elif missing_req:
            follow_up = generate_follow_up_question(
                missing_req, missing_opt, resp_lang, asked_fields
            )
            status = IntakeStatus.COLLECTING if follow_up else IntakeStatus.NEEDS_CLARIFICATION
        else:
            status = IntakeStatus.READY

        is_ready = status == IntakeStatus.READY and not ctx_errors

        return IntakeResult(
            status=status,
            detected_language=detected,
            patient_context=ctx,
            missing_fields=missing_req + missing_opt,
            follow_up_question=follow_up,
            validation_errors=ctx_errors,
            safety_flags=safety_flags,
            is_ready_for_prediction=is_ready,
        )

    # ------------------------------------------------------------------
    # Context merging
    # ------------------------------------------------------------------

    def _merge_context(
        self,
        existing: PatientContext | None,
        extracted: dict,
        raw_message: str,
        resp_lang: str,
    ) -> PatientContext:
        """Merge newly extracted data into the existing context.

        Rules:
        - Scalar fields: new value overwrites if existing is None/empty.
        - List fields: new entries are appended (deduplicated).
        - Never silently replace a previously provided value.
        """
        ctx = existing.model_copy(deep=True) if existing else PatientContext()

        # Scalars
        if "age" in extracted and ctx.age is None:
            ctx.age = extracted["age"]
        if "sex" in extracted and ctx.sex is None:
            ctx.sex = extracted["sex"]
        if "symptom_duration_days" in extracted and ctx.symptom_duration_days is None:
            ctx.symptom_duration_days = extracted["symptom_duration_days"]
        if "smoking_status" in extracted and ctx.smoking_status is None:
            ctx.smoking_status = extracted["smoking_status"]
        if "scan_modality" in extracted and ctx.scan_modality is None:
            ctx.scan_modality = extracted["scan_modality"]

        # Symptoms — deduplicate by name
        if "symptoms" in extracted:
            existing_names = {s.name for s in ctx.symptoms}
            for symptom in extracted["symptoms"]:
                if isinstance(symptom, SymptomEntry) and symptom.name not in existing_names:
                    ctx.symptoms.append(symptom)
                    existing_names.add(symptom.name)

        # Apply duration to individual symptoms that lack it
        if ctx.symptom_duration_days is not None:
            for symptom in ctx.symptoms:
                if symptom.duration_days is None:
                    symptom.duration_days = ctx.symptom_duration_days

        # Metadata
        ctx.original_message = raw_message
        ctx.preferred_language = resp_lang
        ctx.updated_at = datetime.now(timezone.utc)

        return ctx

    # ------------------------------------------------------------------
    # Emergency message
    # ------------------------------------------------------------------

    @staticmethod
    def _emergency_message(language: str) -> str:
        if language == "ar":
            return (
                "⚠️ بناءً على ما ذكرته، قد تكون هذه حالة طبية طارئة. "
                "يرجى التوجه فوراً لأقرب مستشفى أو الاتصال برقم الطوارئ. "
                "هذا النظام لا يغني عن الرعاية الطبية المباشرة."
            )
        return (
            "⚠️ Based on what you've described, this may be a medical emergency. "
            "Please seek immediate medical attention or call your local emergency "
            "number. This system is not a substitute for emergency medical care."
        )
