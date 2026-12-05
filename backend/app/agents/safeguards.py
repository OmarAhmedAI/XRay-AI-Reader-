"""Deterministic Response Safeguards & Citation Validation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.orchestrator.schemas import CitationClaim
from app.rag.schemas import MedicalEvidence

DISCLAIMERS = {
    "en": (
        "⚠️ AI decision-support output for educational/triage support only. "
        "Not a medical diagnosis and not a substitute for a qualified radiologist or physician. "
        "Highlighted regions show what influenced the model, not confirmed pathology."
    ),
    "ar": (
        "⚠️ مخرجات ذكاء اصطناعي لدعم القرار الطبي والفرز الأولي فقط. "
        "ليست تشخيصاً طبياً ولا تغني عن طبيب الأشعة أو الطبيب المختص. "
        "المناطق المظللة توضّح ما أثّر على النموذج وليست دليلاً مؤكداً على مرض."
    ),
}

SAFETY_MESSAGES = {
    "en": "Do not use this preliminary output to make medical decisions independently. Consult a qualified healthcare professional.",
    "ar": "لا تعتمد على هذه النتيجة الأولية لاتخاذ قرار طبي بمفردك، واستشر طبيباً مختصاً.",
}

FORBIDDEN_LANGUAGE = re.compile(
    r"\b(you have|diagnos\w*|definitely|certainly|confirmed|prescrib\w*|surgery|surgical|medication|"
    r"treatment|should (take|start|stop|undergo))\b|تشخيص مؤكد|أنت مصاب|وصف دواء|يجب إجراء جراحة|علاج فوري",
    re.IGNORECASE,
)
PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
CITE_TAG_RE = re.compile(r"\[(kb_[a-zA-Z0-9_]+)\]")


@dataclass
class SafeguardResult:
    is_valid: bool
    validation_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    citations: list[CitationClaim] = field(default_factory=list)


def allowed_numbers(payload: dict[str, Any]) -> set[str]:
    nums: set[str] = set()
    for f in payload.get("findings", []):
        nums.add(str(f["probability_pct"]))
        nums.update(str(e["share_of_attribution_pct"]) for e in f.get("evidence", []))
    nums.update(str(c["probability_pct"]) for c in payload.get("top_candidates", []))
    return nums


def verify_citations(text: str, rag_evidence: list[MedicalEvidence]) -> tuple[list[CitationClaim], list[str]]:
    """Map [evidence_id] tags in explanation back to frozen MedicalEvidence and flag unknown IDs."""
    by_id = {ev.evidence_id: ev for ev in rag_evidence}
    referenced = CITE_TAG_RE.findall(text or "")
    claims: list[CitationClaim] = []
    invalid_ids: list[str] = []

    seen: set[str] = set()
    for cid in referenced:
        if cid in seen:
            continue
        seen.add(cid)
        if cid in by_id:
            ev = by_id[cid]
            claims.append(
                CitationClaim(
                    evidence_id=ev.evidence_id,
                    source_title=ev.source_title,
                    section=ev.section,
                    url=ev.url,
                    verified=True,
                )
            )
        else:
            invalid_ids.append(cid)

    # Also attach top retrieved evidence claims when template/LLM referenced general guidance
    for ev in rag_evidence:
        if ev.evidence_id not in seen:
            claims.append(
                CitationClaim(
                    evidence_id=ev.evidence_id,
                    source_title=ev.source_title,
                    section=ev.section,
                    url=ev.url,
                    verified=True,
                )
            )
    return claims, invalid_ids


def validate_and_guard_response(
    text: str,
    payload: dict[str, Any],
    rag_evidence: list[MedicalEvidence],
) -> SafeguardResult:
    """Validate explanation for forbidden clinical claims, hallucinated percentages, and unverified citations."""
    errors: list[str] = []
    warnings: list[str] = []

    if not text or not text.strip():
        errors.append("empty_explanation")

    if FORBIDDEN_LANGUAGE.search(text or ""):
        errors.append("forbidden_diagnosis_or_treatment_language")

    allowed = allowed_numbers(payload)
    for match in PCT_RE.findall(text or ""):
        if match not in allowed:
            errors.append(f"unsupported_percentage:{match}%")
            break

    claims, invalid_ids = verify_citations(text or "", rag_evidence)
    if invalid_ids:
        errors.append(f"unverified_citations:{','.join(invalid_ids)}")

    if payload.get("uncertain"):
        warnings.append("Score is near decision threshold (uncertain).")

    return SafeguardResult(
        is_valid=(len(errors) == 0),
        validation_errors=errors,
        warnings=warnings,
        citations=claims,
    )
