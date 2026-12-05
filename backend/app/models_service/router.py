"""Modality routing between Chest X-ray and Bone Fracture X-ray modules."""

from __future__ import annotations

import re
from typing import Any, Literal

Modality = Literal["chest", "fracture"]


class ModalityDetectionError(ValueError):
    """Raised when available clinical clues cannot safely select an X-ray model."""

_FRACTURE_HINTS = re.compile(
    r"\b(fracture|broken|bone|wrist|hand|arm|elbow|shoulder|forearm|humerus|finger|ankle|knee|leg|hip|trauma|fall|cast)\b"
    r"|كسر|عظام|عظم|يد|ذراع|كتف|معصم|مرفق|ساق|رجل|اصبع|إصبع|وقعت|خبطة",
    re.IGNORECASE,
)
_CHEST_HINTS = re.compile(
    r"\b(chest|lung|pneumonia|cough|breath|dyspnea|thorax|pulmonary|effusion|cxr|fever|wheezing|sputum)\b"
    r"|صدر|رئة|التهاب\s*رئوي|كحة|سعال|تنفس|ضيق\s*نفس|سخونية|بلغم",
    re.IGNORECASE,
)


def detect_modality(
    patient_context: Any | None = None,
    clinical_text: str = "",
) -> tuple[Modality, str]:
    """Resolve modality from clinical clues; never guess anatomy from image shape."""
    # Structured scan type is the strongest signal.
    if patient_context is not None:
        mod = (getattr(patient_context, "scan_modality", None) or "").lower()
        reg = (getattr(patient_context, "scan_region", None) or "").lower()
        if any(k in mod for k in ("fracture", "bone", "orthopedic")):
            return "fracture", "intake_context"
        if "chest" in mod:
            return "chest", "intake_context"

        has_frac_region = bool(_FRACTURE_HINTS.search(reg))
        has_chest_region = bool(_CHEST_HINTS.search(reg))
        if has_frac_region != has_chest_region:
            return ("fracture", "intake_context") if has_frac_region else ("chest", "intake_context")
        if has_frac_region and has_chest_region:
            raise ModalityDetectionError(_manual_selection_message())

        symptom_text = " ".join(getattr(s, "name", "") for s in (getattr(patient_context, "symptoms", None) or []))
        has_frac = bool(_FRACTURE_HINTS.search(symptom_text))
        has_chest = bool(_CHEST_HINTS.search(symptom_text))
        if has_frac and not has_chest:
            return "fracture", "intake_symptoms"
        if has_chest and not has_frac:
            return "chest", "intake_symptoms"
        if has_frac and has_chest:
            raise ModalityDetectionError(_manual_selection_message())

    # Explicit clinical text can resolve the type, but conflicting clues cannot.
    if clinical_text:
        has_frac = bool(_FRACTURE_HINTS.search(clinical_text))
        has_chest = bool(_CHEST_HINTS.search(clinical_text))
        if has_frac and not has_chest:
            return "fracture", "clinical_text"
        if has_chest and not has_frac:
            return "chest", "clinical_text"

        if has_frac and has_chest:
            raise ModalityDetectionError(_manual_selection_message())

    # Both modalities can be square, cropped, or rotated. Aspect ratio is not enough
    # evidence to choose a model, so ask for an explicit selection instead of guessing.
    raise ModalityDetectionError(_manual_selection_message())


def _manual_selection_message() -> str:
    return (
        "Could not confidently determine whether this is a chest or bone X-ray from the clinical details. "
        "Select Chest X-Ray or Bone Fracture X-Ray manually, or add clear scan details before using Auto."
    )
