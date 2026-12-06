import pytest
from pydantic import ValidationError

from xray_agent.schemas import ClassificationResult, LabelScore, Region


def test_bbox_must_be_normalised():
    with pytest.raises(ValidationError):
        Region(bbox=(0.5, 0.5, 0.4, 0.9), shap_value=1.0)
    with pytest.raises(ValidationError):
        Region(bbox=(0, 0, 1.2, 1), shap_value=1.0)
    assert Region(bbox=(0, 0, 1, 1), shap_value=-1).shap_value == -1


def test_probability_bounds():
    with pytest.raises(ValidationError):
        LabelScore(label="x", probability=1.5)
    with pytest.raises(ValidationError):
        ClassificationResult(modality="chest", scores=[])
