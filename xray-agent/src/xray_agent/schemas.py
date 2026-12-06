"""Shared data contracts between components.

Member 2 (classifier + SHAP) MUST return ClassificationResult and ShapResult exactly as defined here.
Any change is a contract change: open an issue labelled `contract` and notify all members.
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

Modality = Literal["chest", "fracture"]

# NIH ChestX-ray14 finding labels (multi-label). "No Finding" may also be emitted by the model.
CHEST_LABELS = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion", "Emphysema", "Fibrosis",
    "Hernia", "Infiltration", "Mass", "Nodule", "Pleural_Thickening", "Pneumonia", "Pneumothorax",
]
FRACTURE_LABELS = ["fractured", "non_fractured"]
NEGATIVE_LABELS = {"No Finding", "non_fractured"}   # never reported as a "finding"


class LabelScore(BaseModel):
    label: str
    probability: float = Field(ge=0.0, le=1.0)


class ClassificationResult(BaseModel):
    modality: Modality
    scores: list[LabelScore] = Field(min_length=1)
    model_name: str = "unknown"
    model_version: str = "0"


class Region(BaseModel):
    """A salient region. bbox is NORMALISED (0..1), origin top-left: (x0, y0, x1, y1)."""
    bbox: tuple[float, float, float, float]
    shap_value: float          # signed: >0 pushes towards the label, <0 pushes against it
    name: Optional[str] = None

    @field_validator("bbox")
    @classmethod
    def _bbox_ok(cls, v):
        x0, y0, x1, y1 = v
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("bbox must be normalised with x0<x1 and y0<y1 inside [0,1]")
        return v


class ShapResult(BaseModel):
    label: str
    regions: list[Region] = Field(min_length=1)
    base_value: Optional[float] = None
    heatmap_path: Optional[str] = None      # optional PNG (same aspect ratio as the image)
    method: str = "shap"


class Finding(BaseModel):
    label: str
    probability: float
    shap: Optional[ShapResult] = None


class TraceEvent(BaseModel):
    node: str
    status: Literal["ok", "fallback", "error"]
    ms: float
    detail: str = ""


class Report(BaseModel):
    status: Literal["ok", "no_finding", "error"]
    modality: Optional[str] = None
    language: str = "en"
    findings: list[Finding] = []
    top_scores: list[LabelScore] = []
    uncertain: bool = False
    explanation: str = ""
    explanation_source: str = ""            # "llm" | "template"
    fallback_used: bool = False
    disclaimer: str = ""
    error: Optional[str] = None
    trace: list[TraceEvent] = []

    def to_markdown(self) -> str:
        out = ["# X-ray decision-support report", "", f"- **Status:** {self.status}",
               f"- **Modality:** {self.modality or '-'}", f"- **Uncertain:** {self.uncertain}", ""]
        if self.error:
            out += [f"**Error:** {self.error}", ""]
        if self.top_scores:
            out += ["## Model scores", "", "| Label | Probability |", "|---|---|"]
            out += [f"| {s.label} | {s.probability:.1%} |" for s in self.top_scores] + [""]
        if self.explanation:
            out += ["## Explanation", "", self.explanation, ""]
        out += ["---", self.disclaimer]
        return "\n".join(out)
