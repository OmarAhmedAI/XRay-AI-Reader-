"""Reads results Member 2 exported to disk: <dir>/<image_stem>.json  (format: docs/CONTRACTS.md)."""
import json
from pathlib import Path

from ..schemas import ClassificationResult, ShapResult
from .base import BackendError, BaseBackend


class PrecomputedBackend(BaseBackend):
    name = "precomputed"

    def __init__(self, directory: str):
        self.dir = Path(directory)

    def _load(self, image) -> dict:
        path = self.dir / f"{image.image_id}.json"
        if not path.exists():
            raise BackendError(f"No precomputed result for '{image.image_id}' in {self.dir}")
        return json.loads(path.read_text(encoding="utf-8"))

    def detect_modality(self, image):
        return ClassificationResult.model_validate(self._load(image)["classification"]).modality

    def classify(self, image, modality):
        return ClassificationResult.model_validate(self._load(image)["classification"])

    def explain(self, image, modality, label):
        shap = self._load(image).get("shap", {})
        if label not in shap:
            raise BackendError(f"No SHAP result for label '{label}'")
        return ShapResult.model_validate(shap[label])
