"""Deterministic fake backend so the whole system runs before Member 2 delivers. Demo/tests only."""
import hashlib

import numpy as np

from ..schemas import CHEST_LABELS, ClassificationResult, LabelScore, Region, ShapResult
from .base import BaseBackend, ImageInput


class MockBackend(BaseBackend):
    name = "mock"

    @staticmethod
    def _rng(image: ImageInput, salt: str = "") -> np.random.Generator:
        digest = hashlib.sha256(image.pil.convert("L").resize((64, 64)).tobytes() + salt.encode()).digest()
        return np.random.default_rng(int.from_bytes(digest[:8], "big"))

    def detect_modality(self, image):
        w, h = image.pil.size
        return "chest" if abs(w / h - 1) < 0.25 else "fracture"     # demo heuristic only

    def classify(self, image, modality):
        rng = self._rng(image, "cls")
        if modality == "chest":
            probs = rng.beta(1, 8, len(CHEST_LABELS))
            k = int(rng.integers(0, 3))
            idx = rng.choice(len(CHEST_LABELS), k, replace=False)
            probs[idx] = rng.uniform(0.55, 0.95, k)
            scores = [LabelScore(label=name, probability=float(p)) for name, p in zip(CHEST_LABELS, probs, strict=True)]
        else:
            p = float(rng.uniform(0.05, 0.95))
            scores = [LabelScore(label="fractured", probability=p),
                      LabelScore(label="non_fractured", probability=1 - p)]
        return ClassificationResult(modality=modality, scores=scores, model_name="mock", model_version="0")

    def explain(self, image, modality, label):
        rng = self._rng(image, "shap:" + label)
        regions = []
        for sign in (1.0, 0.5, -0.3):
            w, h = rng.uniform(0.15, 0.4, 2)
            x0, y0 = rng.uniform(0, 1 - w), rng.uniform(0, 1 - h)
            regions.append(Region(bbox=(float(x0), float(y0), float(x0 + w), float(y0 + h)),
                                  shap_value=float(sign * rng.uniform(0.5, 1.0))))
        return ShapResult(label=label, regions=regions, method="mock-shap")
