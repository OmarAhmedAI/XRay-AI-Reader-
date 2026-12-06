from xray_agent.agents.explainer import build_payload, describe_region, template_explanation
from xray_agent.safety import check_text
from xray_agent.schemas import Finding, LabelScore, Region, ShapResult


def _finding():
    shap = ShapResult(label="Effusion", regions=[Region(bbox=(0.05, 0.6, 0.35, 0.95), shap_value=0.75),
                                                 Region(bbox=(0.5, 0.1, 0.7, 0.3), shap_value=-0.25)])
    return Finding(label="Effusion", probability=0.82, shap=shap)


def test_describe_region():
    assert describe_region((0.05, 0.6, 0.35, 0.95))[0] == "lower-left area of the image"
    assert describe_region((0.4, 0.4, 0.6, 0.6))[0] == "centre of the image"
    assert describe_region((0.0, 0.0, 0.1, 0.1))[1] == "small"


def test_payload_shares_sum_to_100_and_sorted():
    p = build_payload([_finding()], [LabelScore(label="Effusion", probability=0.82)], False, "chest", "en")
    ev = p["findings"][0]["evidence"]
    assert [e["share_of_attribution_pct"] for e in ev] == [75, 25]
    assert ev[0]["direction"] == "supports" and ev[1]["direction"] == "argues against"


def test_template_passes_safety_guard():
    p = build_payload([_finding()], [LabelScore(label="Effusion", probability=0.82)], True, "chest", "en")
    ok, reasons = check_text(template_explanation(p), p)
    assert ok, reasons
    empty = build_payload([], [LabelScore(label="Mass", probability=0.3)], False, "chest", "en")
    assert check_text(template_explanation(empty), empty)[0]
