"""Main stateless bilingual IntakeAgent."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from .config import IntakeAgentConfig
from .extractor import extract_information
from .language_detector import detect_language, response_language
from .missing_information import find_missing_fields, generate_follow_up_question
from .safety import check_safety
from .schemas import IntakeResult, IntakeStatus, PatientContext, SafetyFlagLevel, SymptomEntry
from .validator import validate_input_message, validate_patient_context

logger = logging.getLogger(__name__)


class IntakeAgent:
    """Collects, validates, and structures bilingual patient context without diagnosing."""

    def __init__(self, config: IntakeAgentConfig | None = None) -> None:
        self.config = config or IntakeAgentConfig()

    def process(
        self,
        user_message: str,
        existing_context: PatientContext | None = None,
        language: str | None = None,
        asked_fields: set[str] | None = None,
    ) -> IntakeResult:
        input_errors = validate_input_message(user_message, self.config)
        if input_errors:
            return IntakeResult(
                status=IntakeStatus.INVALID_INPUT,
                detected_language=language or self.config.default_language,
                patient_context=existing_context or PatientContext(),
                validation_errors=input_errors,
            )

        detected = language or detect_language(user_message)
        resp_lang = response_language(detected)

        extracted = extract_information(user_message, detected)
        ctx = self._merge_context(existing_context, extracted, user_message, resp_lang)
        ctx_errors = validate_patient_context(ctx, self.config)
        safety_flags = check_safety(user_message, ctx, self.config, detected)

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

        missing_req, missing_opt = find_missing_fields(ctx, self.config)

        follow_up = None
        if ctx_errors:
            status = IntakeStatus.INVALID_INPUT
        elif missing_req:
            follow_up = generate_follow_up_question(missing_req, missing_opt, resp_lang, asked_fields)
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

    def _merge_context(
        self,
        existing: PatientContext | None,
        extracted: dict,
        raw_message: str,
        resp_lang: str,
    ) -> PatientContext:
        ctx = existing.model_copy(deep=True) if existing else PatientContext()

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
        if "scan_region" in extracted and ctx.scan_region is None:
            ctx.scan_region = extracted["scan_region"]

        if "symptoms" in extracted:
            existing_names = {s.name for s in ctx.symptoms}
            for symptom in extracted["symptoms"]:
                if isinstance(symptom, SymptomEntry) and symptom.name not in existing_names:
                    ctx.symptoms.append(symptom)
                    existing_names.add(symptom.name)

        if ctx.symptom_duration_days is not None:
            for symptom in ctx.symptoms:
                if symptom.duration_days is None:
                    symptom.duration_days = ctx.symptom_duration_days

        ctx.original_message = raw_message
        ctx.preferred_language = resp_lang
        ctx.updated_at = datetime.now(timezone.utc)
        return ctx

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
