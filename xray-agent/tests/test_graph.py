import json

from conftest import FakeLLM, StubBackend

from xray_agent import Orchestrator, Settings
from xray_agent.backends import PrecomputedBackend


def nodes(report):
    return [t.node for t in report.trace]


def test_positive_path_end_to_end(make_orch, png_bytes):
    r = make_orch().run(png_bytes, "a.png", "chest")
    assert r.status == "ok" and r.findings[0].label == "Effusion" and r.findings[0].shap is not None
    assert nodes(r) == ["validate_input", "route_modality", "classify", "explain_xai", "explainer", "guard",
                        "compose_report"]
    assert r.disclaimer and r.explanation_source == "template" and not r.fallback_used


def test_no_finding_skips_xai(make_orch, png_bytes):
    r = make_orch(StubBackend(probs={"Mass": 0.2, "No Finding": 0.7})).run(png_bytes, "a.png", "chest")
    assert r.status == "no_finding" and "explain_xai" not in nodes(r) and r.disclaimer


def test_negative_label_never_reported_as_finding(make_orch, png_bytes):
    r = make_orch(StubBackend(probs={"fractured": 0.2, "non_fractured": 0.8}, modality="fracture")).run(
        png_bytes, "a.png", "fracture")
    assert r.status == "no_finding"


def test_uncertain_flag_near_threshold(make_orch, png_bytes):
    r = make_orch(StubBackend(probs={"Effusion": 0.54})).run(png_bytes, "a.png", "chest")
    assert r.uncertain and "uncertain" in r.explanation.lower()


def test_llm_text_used_when_faithful(make_orch, png_bytes):
    llm = FakeLLM("The model rated effusion at 82%, pointing to the lower-left area (80% of the attribution).")
    r = make_orch(llm=llm).run(png_bytes, "a.png", "chest")
    assert r.explanation_source == "llm" and not r.fallback_used


def test_hallucinating_llm_is_replaced(make_orch, png_bytes):
    r = make_orch(llm=FakeLLM("You have pneumonia, 99% certain.")).run(png_bytes, "a.png", "chest")
    assert r.fallback_used and r.explanation_source == "template" and "99%" not in r.explanation
    assert any(t.node == "guard" and t.status == "fallback" for t in r.trace)


def test_shap_failure_degrades_gracefully(make_orch, png_bytes):
    r = make_orch(StubBackend(explain_fails=True)).run(png_bytes, "a.png", "chest")
    assert r.status == "ok" and r.findings[0].shap is None
    assert any(t.node == "explain_xai" and t.status == "fallback" for t in r.trace)
    assert "No localisation" in r.explanation


def test_invalid_image_returns_error_report(make_orch):
    r = make_orch().run(b"not an image", "x.png", "chest")
    assert r.status == "error" and "readable image" in r.error and r.disclaimer


def test_auto_modality_unsupported_is_clean_error(make_orch, png_bytes):
    r = make_orch().run(png_bytes, "a.png", "auto")
    assert r.status == "error" and "choose it manually" in r.error


def test_backend_contract_violation_is_caught(make_orch, png_bytes):
    r = make_orch(StubBackend(wrong_modality=True)).run(png_bytes, "a.png", "chest")
    assert r.status == "error" and "modality" in r.error


def test_arabic_language_disclaimer(make_orch, png_bytes):
    assert "ليست تشخيصًا" in make_orch().run(png_bytes, "a.png", "chest", "ar").disclaimer


def test_mock_backend_smoke(png_bytes):
    r = Orchestrator(Settings(backend="mock"), use_llm=False).run(png_bytes, "a.png", "auto")
    assert r.status in ("ok", "no_finding") and r.disclaimer


def test_precomputed_backend(tmp_path, png_bytes):
    (tmp_path / "00000001_000.json").write_text(json.dumps({
        "classification": {"modality": "chest", "scores": [{"label": "Effusion", "probability": 0.9}]},
        "shap": {"Effusion": {"label": "Effusion", "regions": [{"bbox": [0.1, 0.5, 0.4, 0.9], "shap_value": 1.0}]}},
    }))
    orch = Orchestrator(Settings(), backend=PrecomputedBackend(str(tmp_path)), use_llm=False)
    r = orch.run(png_bytes, "00000001_000.png", "auto")
    assert r.status == "ok" and r.findings[0].shap.regions[0].shap_value == 1.0
    assert orch.run(png_bytes, "missing.png", "chest").status == "error"
