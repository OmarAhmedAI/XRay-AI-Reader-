import io

import numpy as np
import pytest
from PIL import Image

from xray_agent import Orchestrator, Settings
from xray_agent.backends.base import BaseBackend
from xray_agent.schemas import ClassificationResult, LabelScore, Region, ShapResult


@pytest.fixture
def png_bytes():
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, (256, 256), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


class StubBackend(BaseBackend):
    name = "stub"

    def __init__(self, probs=None, modality="chest", explain_fails=False, wrong_modality=False):
        self.probs = probs or {"Effusion": 0.82, "Mass": 0.12, "No Finding": 0.05}
        self.modality, self.explain_fails, self.wrong_modality = modality, explain_fails, wrong_modality

    def classify(self, image, modality):
        m = "fracture" if self.wrong_modality else modality
        return ClassificationResult(modality=m, scores=[LabelScore(label=k, probability=v) for k, v in self.probs.items()])

    def explain(self, image, modality, label):
        if self.explain_fails:
            raise RuntimeError("shap exploded")
        return ShapResult(label=label, regions=[Region(bbox=(0.05, 0.6, 0.35, 0.95), shap_value=0.8),
                                                Region(bbox=(0.5, 0.1, 0.7, 0.3), shap_value=-0.2)])


class FakeLLM:
    def __init__(self, text):
        self.text = text

    def invoke(self, messages):
        return type("Msg", (), {"content": self.text})()


@pytest.fixture
def make_orch():
    def _make(backend=None, llm=None):
        return Orchestrator(Settings(), backend=backend or StubBackend(), llm=llm, use_llm=False)
    return _make
