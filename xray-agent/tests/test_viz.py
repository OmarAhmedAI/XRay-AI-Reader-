from PIL import Image

from xray_agent.schemas import Region, ShapResult
from xray_agent.viz import overlay


def test_overlay_returns_same_size_rgb():
    img = Image.new("RGB", (200, 150), (90, 90, 90))
    shap = ShapResult(label="x", regions=[Region(bbox=(0.1, 0.1, 0.5, 0.5), shap_value=1.0),
                                          Region(bbox=(0.6, 0.6, 0.9, 0.9), shap_value=-0.5)])
    out = overlay(img, shap)
    assert out.size == img.size and out.mode == "RGB" and out.tobytes() != img.tobytes()
    assert overlay(img, None).tobytes() == img.tobytes()
