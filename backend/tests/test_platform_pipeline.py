"""Comprehensive tests for the unified XRay-AI-Reader platform."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from app.agents.explainer import build_payload, template_explanation
from app.agents.intake import IntakeAgent, IntakeStatus, SafetyFlagLevel
from app.agents.safeguards import validate_and_guard_response
from app.db import PlatformDB
from app.models_service import ChestPredictor, FracturePredictor
from app.orchestrator import PlatformOrchestrator
from app.rag import MedicalRAGRetriever


def test_bilingual_intake_en_ar_and_emergency():
    agent = IntakeAgent()

    # English multi-turn
    r1 = agent.process("I have cough and fever for 3 days")
    assert r1.status == IntakeStatus.COLLECTING
    assert r1.follow_up_question is not None
    r2 = agent.process("I am 45 years old, male, chest x-ray", existing_context=r1.patient_context)
    assert r2.status == IntakeStatus.READY
    assert r2.patient_context.age == 45
    assert r2.patient_context.scan_modality == "chest_xray"

    # Arabic with Arabic numerals + fracture
    r_ar = agent.process("عمري ٣٠ سنة، أنثى، وقعت على المعصم من يومين وعملت أشعة عظام")
    assert r_ar.detected_language == "ar"
    assert r_ar.patient_context.age == 30
    assert r_ar.patient_context.scan_modality == "bone_xray"
    assert r_ar.patient_context.scan_region == "wrist"

    # Emergency escalation vs negated emergency
    r_neg = agent.process("I have cough and fever, no chest pain, no shortness of breath")
    assert r_neg.status != IntakeStatus.SAFETY_ESCALATION

    r_urg = agent.process("I have severe chest pain and difficulty breathing")
    assert r_urg.status == IntakeStatus.SAFETY_ESCALATION
    assert any(f.level == SafetyFlagLevel.URGENT for f in r_urg.safety_flags)


def test_medical_rag_bilingual_and_frozen():
    rag = MedicalRAGRetriever("data/medical_kb")
    assert len(rag.chunks) >= 10

    res_en = rag.retrieve("pneumonia consolidation cough fever", modality="chest", top_k=3)
    assert len(res_en.evidence) == 3
    assert res_en.evidence[0].modality == "chest"

    res_ar = rag.retrieve("كسر في المعصم بعد السقوط", modality="fracture", top_k=2)
    assert len(res_ar.evidence) == 2
    assert res_ar.evidence[0].modality == "fracture"


def test_safeguards_block_hallucinations_and_forbidden_claims():
    rag = MedicalRAGRetriever("data/medical_kb")
    ev = rag.retrieve("pneumonia", modality="chest", top_k=2).evidence
    payload = build_payload([], [], False, "chest", "en", rag_evidence=ev)
    payload["findings"] = [
        {"finding": "Pneumonia", "raw_label": "Pneumonia", "probability_pct": 82, "evidence": [{"where": "lower-left area of the image", "size": "small", "direction": "supports", "share_of_attribution_pct": 75}]}
    ]

    bad_diag = validate_and_guard_response("You have confirmed pneumonia at 82%.", payload, ev)
    assert not bad_diag.is_valid
    assert "forbidden_diagnosis_or_treatment_language" in bad_diag.validation_errors

    bad_num = validate_and_guard_response("The model scored Pneumonia at 99%.", payload, ev)
    assert not bad_num.is_valid
    assert any(e.startswith("unsupported_percentage") for e in bad_num.validation_errors)

    bad_cite = validate_and_guard_response("The model scored Pneumonia at 82% [kb_fake_999].", payload, ev)
    assert not bad_cite.is_valid
    assert any(e.startswith("unverified_citations") for e in bad_cite.validation_errors)

    safe_text = template_explanation(payload)
    ok_res = validate_and_guard_response(safe_text, payload, ev)
    assert ok_res.is_valid, ok_res.validation_errors


def test_chest_and_fracture_orchestrator_end_to_end(tmp_path):
    fp = FracturePredictor(
        "models/fracture/swinv2_tiny_bfmrx_best.pth",
        "models/fracture/preprocess_config.json",
        "models/fracture/class_mapping.json",
        device="cpu",
    )
    cp = ChestPredictor(
        "models/chest/mobilenetv2_chest_best.pth",
        "models/chest/best_model.keras",
        "models/chest/run_info.json",
        device="cpu",
    )
    rag = MedicalRAGRetriever("data/medical_kb")
    orch = PlatformOrchestrator(fp, cp, rag)
    db = PlatformDB(tmp_path / "platform_test.db")

    raw = Path("tests/sample_xray.jpg").read_bytes()

    # Fracture pipeline (EN)
    rep_frac = orch.run(
        raw,
        "sample_xray.jpg",
        modality="fracture",
        language="en",
        clinical_text="32 male fell on wrist, bone x-ray",
    )
    assert rep_frac.status == "ok"
    assert rep_frac.modality == "fracture"
    assert rep_frac.overlay_image_base64 is not None
    assert len(rep_frac.rag_evidence) > 0
    assert len(rep_frac.trace) == 9

    saved = db.save_analysis(rep_frac)
    assert saved.analysis_id
    assert db.get_dashboard_stats()["total_analyses"] == 1

    # Chest pipeline (AR)
    rep_chest = orch.run(
        raw,
        "sample_xray.jpg",
        modality="chest",
        language="ar",
        clinical_text="عمري 50 سنة، ذكر، كحة وسخونية",
    )
    assert rep_chest.status in ("ok", "no_finding")
    assert rep_chest.modality == "chest"
    assert rep_chest.language == "ar"
    assert "ليست تشخيصاً" in rep_chest.disclaimer

    # Invalid image graceful error report
    rep_err = orch.run(b"corrupt", "bad.jpg", modality="chest")
    assert rep_err.status == "error"
    assert rep_err.error is not None
