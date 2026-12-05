"""Unified data contracts for the XRay-AI-Reader multi-agent platform."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from app.agents.intake.schemas import PatientContext, SafetyFlag
from app.rag.schemas import MedicalEvidence

Modality = Literal["chest", "fracture"]

NEGATIVE_LABELS = {"No Finding", "Normal", "not fractured", "non_fractured"}


class LabelScore(BaseModel):
    label: str
    probability: float = Field(ge=0.0, le=1.0)


class Region(BaseModel):
    """Normalised (0..1) salient region, origin top-left: (x0, y0, x1, y1)."""

    bbox: tuple[float, float, float, float]
    shap_value: float
    name: Optional[str] = None

    @field_validator("bbox")
    @classmethod
    def _bbox_ok(cls, v):
        x0, y0, x1, y1 = v
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise ValueError("bbox must be normalised with x0<x1 and y0<y1 inside [0,1]")
        return v


class ShapResult(BaseModel):
    label: str
    regions: list[Region] = Field(min_length=1)
    base_value: Optional[float] = None
    heatmap_base64: Optional[str] = None
    method: str = "grad-cam"


class Finding(BaseModel):
    label: str
    probability: float
    shap: Optional[ShapResult] = None


class CitationClaim(BaseModel):
    evidence_id: str
    source_title: str
    section: str
    url: str
    verified: bool = True


class TraceEvent(BaseModel):
    node: str
    status: Literal["ok", "fallback", "error"]
    ms: float
    detail: str = ""


class AnalysisReport(BaseModel):
    analysis_id: Optional[str] = None
    created_at: Optional[str] = None
    filename: str = "upload.png"
    status: Literal["ok", "no_finding", "error"]
    modality: Optional[str] = None
    modality_source: str = "manual"
    model_name: str = ""
    threshold: float = 0.5
    language: str = "en"
    predicted_class: Optional[str] = None
    positive_probability: float = 0.0
    findings: list[Finding] = Field(default_factory=list)
    top_scores: list[LabelScore] = Field(default_factory=list)
    uncertain: bool = False
    overlay_image_base64: Optional[str] = None
    original_image_base64: Optional[str] = None
    patient_context: Optional[PatientContext] = None
    safety_flags: list[SafetyFlag] = Field(default_factory=list)
    emergency_flagged: bool = False
    rag_evidence: list[MedicalEvidence] = Field(default_factory=list)
    citations: list[CitationClaim] = Field(default_factory=list)
    explanation: str = ""
    explanation_source: str = "template"
    fallback_used: bool = False
    safeguard_warnings: list[str] = Field(default_factory=list)
    disclaimer: str = ""
    safety_message: str = ""
    error: Optional[str] = None
    trace: list[TraceEvent] = Field(default_factory=list)

    def to_markdown(self) -> str:
        lines = [
            "# X-Ray AI Decision-Support Report",
            "",
            f"- **Analysis ID:** {self.analysis_id or '-'}",
            f"- **Status:** {self.status}",
            f"- **Modality:** {self.modality or '-'} ({self.modality_source})",
            f"- **Model:** {self.model_name or '-'}",
            f"- **Predicted Class:** {self.predicted_class or '-'}",
            f"- **Uncertain (near threshold):** {self.uncertain}",
            f"- **Emergency Flagged:** {self.emergency_flagged}",
            "",
        ]
        if self.error:
            lines += [f"**Error:** {self.error}", ""]
        if self.top_scores:
            lines += ["## Model Scores", "", "| Label | Probability |", "|---|---|"]
            lines += [f"| {s.label} | {s.probability:.1%} |" for s in self.top_scores] + [""]
        if self.patient_context:
            ctx = self.patient_context.model_dump(mode="json", exclude_none=True)
            cleaned = {k: v for k, v in ctx.items() if v not in ([], None, "") and k not in ("created_at", "updated_at")}
            if cleaned:
                lines += ["## Patient Intake Context", ""]
                for k, v in cleaned.items():
                    lines.append(f"- **{k}:** {v}")
                lines.append("")
        if self.explanation:
            lines += ["## Explanation", "", self.explanation, ""]
        if self.rag_evidence:
            lines += ["## Clinical Guidelines & RAG Evidence", ""]
            for ev in self.rag_evidence:
                lines.append(f"- **[{ev.evidence_id}] {ev.source_title} — {ev.section}** ({ev.organization}): {ev.content}")
                if ev.url:
                    lines.append(f"  Reference: {ev.url}")
            lines.append("")
        lines += ["---", self.disclaimer]
        return "\n".join(lines)
