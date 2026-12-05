"""Bilingual (English & Arabic) Explainer Agent combining ML predictions, XAI regions, PatientContext, and RAG evidence."""

from __future__ import annotations

import json
import logging
from typing import Any

from app.agents.intake.schemas import PatientContext
from app.orchestrator.schemas import Finding, LabelScore
from app.rag.schemas import MedicalEvidence

log = logging.getLogger(__name__)

EXPLAIN_SYSTEM = """You explain the output of an X-ray triage model, its spatial attribution (Grad-CAM / SHAP), and retrieved clinical reference snippets to a user.
Strict rules:
- Use ONLY numbers and findings from the provided JSON payload. Never invent percentages or findings.
- Do NOT diagnose, confirm disease, prescribe medication, or recommend surgery/treatment.
- 'left/right/upper/lower' refer to the image as displayed, not the patient's anatomical sides.
- If 'uncertain' is true, explicitly note that the score is close to the decision threshold.
- Briefly reference relevant clinical context from 'rag_evidence' using [evidence_id] tags when applicable.
- State clearly that highlighted heatmap regions reflect what influenced the model, not proof of pathology.
- Write 4 to 7 clear sentences in the language specified by 'language' ('English' or 'Arabic').
- Do NOT add a disclaimer footer (a deterministic safety disclaimer is appended separately)."""


_LABEL_AR: dict[str, str] = {
    "Pneumonia": "الالتهاب الرئوي",
    "No Finding": "عدم وجود مؤشرات إيجابية فوق العتبة",
    "Normal": "طبيعي",
    "fractured": "كسر محتمل",
    "not fractured": "عدم وجود كسر مرصود",
    "non_fractured": "عدم وجود كسر مرصود",
}

_WHERE_AR: dict[str, str] = {
    "centre of the image": "منتصف الصورة",
    "upper-left area of the image": "الجزء العلوي الأيسر من الصورة",
    "upper-central area of the image": "الجزء العلوي الأوسط من الصورة",
    "upper-right area of the image": "الجزء العلوي الأيمن من الصورة",
    "middle-left area of the image": "الجزء الأوسط الأيسر من الصورة",
    "middle-right area of the image": "الجزء الأوسط الأيمن من الصورة",
    "lower-left area of the image": "الجزء السفلي الأيسر من الصورة",
    "lower-central area of the image": "الجزء السفلي الأوسط من الصورة",
    "lower-right area of the image": "الجزء السفلي الأيمن من الصورة",
}

_SIZE_AR: dict[str, str] = {"small": "صغيرة", "medium": "متوسطة", "large": "كبيرة"}


def humanize(label: str) -> str:
    return label.replace("_", " ")


def describe_region(bbox: tuple[float, float, float, float]) -> tuple[str, str]:
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    h = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "central"
    v = "upper" if cy < 1 / 3 else "lower" if cy > 2 / 3 else "middle"
    where = "centre of the image" if (h == "central" and v == "middle") else f"{v}-{h} area of the image"
    area = (x1 - x0) * (y1 - y0)
    size = "small" if area < 0.05 else "medium" if area < 0.20 else "large"
    return where, size


def build_payload(
    findings: list[Finding],
    top_scores: list[LabelScore],
    uncertain: bool,
    modality: str,
    language: str,
    patient_context: PatientContext | None = None,
    rag_evidence: list[MedicalEvidence] | None = None,
) -> dict[str, Any]:
    out_findings = []
    for f in findings:
        regs = f.shap.regions if f.shap else []
        total = sum(abs(r.shap_value) for r in regs) or 1.0
        evidence = []
        for r in sorted(regs, key=lambda x: -abs(x.shap_value))[:3]:
            where, size = describe_region(r.bbox)
            evidence.append(
                {
                    "where": where,
                    "size": size,
                    "direction": "supports" if r.shap_value > 0 else "argues against",
                    "share_of_attribution_pct": round(100 * abs(r.shap_value) / total),
                }
            )
        out_findings.append(
            {
                "finding": humanize(f.label),
                "raw_label": f.label,
                "probability_pct": round(f.probability * 100),
                "evidence": evidence,
            }
        )

    cands = [
        {"finding": humanize(s.label), "raw_label": s.label, "probability_pct": round(s.probability * 100)}
        for s in top_scores[:3]
    ]

    ctx_summary: dict[str, Any] = {}
    if patient_context is not None:
        if patient_context.age is not None:
            ctx_summary["age"] = patient_context.age
        if patient_context.sex is not None:
            ctx_summary["sex"] = patient_context.sex.value
        if patient_context.symptoms:
            ctx_summary["symptoms"] = [s.name for s in patient_context.symptoms]
        if patient_context.symptom_duration_days is not None:
            ctx_summary["duration_days"] = patient_context.symptom_duration_days

    rag_list = [
        {
            "evidence_id": ev.evidence_id,
            "source_title": ev.source_title,
            "section": ev.section,
            "excerpt": ev.content[:260],
        }
        for ev in (rag_evidence or [])[:3]
    ]

    return {
        "language": "Arabic" if language == "ar" else "English",
        "lang_code": "ar" if language == "ar" else "en",
        "modality": modality,
        "uncertain": uncertain,
        "findings": out_findings,
        "top_candidates": cands,
        "patient_context": ctx_summary,
        "rag_evidence": rag_list,
    }


def template_explanation(payload: dict[str, Any]) -> str:
    """Deterministic bilingual explanation guaranteed to satisfy safety & number faithfulness rules."""
    is_ar = payload.get("lang_code") == "ar" or payload.get("language") == "Arabic"
    rag_items = payload.get("rag_evidence", [])
    cite_tag = f" [{rag_items[0]['evidence_id']}]" if rag_items else ""

    if is_ar:
        return _template_ar(payload, cite_tag)
    return _template_en(payload, cite_tag)


def _template_en(payload: dict[str, Any], cite_tag: str) -> str:
    parts: list[str] = []
    if not payload["findings"]:
        cands = ", ".join(f"{c['finding']} ({c['probability_pct']}%)" for c in payload["top_candidates"])
        parts.append(
            f"The {payload['modality']} model did not rate any positive finding above its decision threshold. "
            f"Highest-scoring candidates: {cands}."
        )
        if payload["uncertain"]:
            parts.append("The score is close to the decision threshold, so the result should be treated as uncertain.")
        parts.append(
            f"A low automated score does not rule out early or subtle abnormalities{cite_tag}; "
            "clinical correlation with a qualified physician is required."
        )
        return " ".join(parts)

    for f in payload["findings"]:
        s = f"The {payload['modality']} model scored '{f['finding']}' at {f['probability_pct']}%."
        if f["evidence"]:
            e0 = f["evidence"][0]
            s += (
                f" Visual attribution points primarily to the {e0['where']} "
                f"({e0['size']} region, {e0['share_of_attribution_pct']}% of attribution), "
                f"which {e0['direction']} this score."
            )
            for e in f["evidence"][1:]:
                s += (
                    f" A {e['size']} region in the {e['where']} {e['direction']} it "
                    f"({e['share_of_attribution_pct']}%)."
                )
        else:
            s += " No spatial localisation was available for this finding."
        parts.append(s)

    if payload.get("patient_context", {}).get("symptoms"):
        sym = ", ".join(payload["patient_context"]["symptoms"][:4])
        parts.append(f"Reported patient context ({sym}) should be reviewed alongside the radiograph{cite_tag}.")
    elif cite_tag:
        parts.append(f"Relevant clinical guidance is linked in the retrieved medical evidence{cite_tag}.")

    if payload["uncertain"]:
        parts.append("This score lies close to the decision threshold, so the output is flagged as uncertain.")

    parts.append("Highlighted regions show what influenced the model and do not confirm pathology.")
    return " ".join(parts)


def _template_ar(payload: dict[str, Any], cite_tag: str) -> str:
    parts: list[str] = []
    if not payload["findings"]:
        cands = "، ".join(
            f"{_LABEL_AR.get(c.get('raw_label', ''), c['finding'])} ({c['probability_pct']}%)"
            for c in payload["top_candidates"]
        )
        parts.append(f"لم يرصد نموذج الأشعة مؤشراً إيجابياً فوق عتبة القرار. أعلى النتائج المسجلة: {cands}.")
        if payload["uncertain"]:
            parts.append("الدرجة قريبة من عتبة القرار، لذا تُعد النتيجة غير مؤكدة وتحتاج مراجعة دقيقة.")
        parts.append(
            f"انخفاض درجة النموذج لا ينفي وجود تغيرات مبكرة أو خفية{cite_tag}، "
            "ويجب تقييم الحالة سريرياً بواسطة طبيب مختص."
        )
        return " ".join(parts)

    for f in payload["findings"]:
        ar_name = _LABEL_AR.get(f.get("raw_label", ""), f["finding"])
        s = f"سجّل النموذج احتمال '{ar_name}' بنسبة {f['probability_pct']}%."
        if f["evidence"]:
            e0 = f["evidence"][0]
            where_ar = _WHERE_AR.get(e0["where"], e0["where"])
            size_ar = _SIZE_AR.get(e0["size"], e0["size"])
            dir_ar = "يدعم" if e0["direction"] == "supports" else "يعارض"
            s += (
                f" يشير التفسير البصري بشكل رئيسي إلى {where_ar} "
                f"(منطقة {size_ar} بنسبة {e0['share_of_attribution_pct']}% من التأثير)، وهو ما {dir_ar} هذا التقييم."
            )
            for e in f["evidence"][1:]:
                w2 = _WHERE_AR.get(e["where"], e["where"])
                s2 = _SIZE_AR.get(e["size"], e["size"])
                d2 = "تدعم" if e["direction"] == "supports" else "تعارض"
                s += f" كما توجد منطقة {s2} في {w2} {d2} النتيجة ({e['share_of_attribution_pct']}%)."
        else:
            s += " لم تتوفر خريطة تحديد مكاني لهذه النتيجة."
        parts.append(s)

    if payload.get("patient_context", {}).get("symptoms"):
        sym = "، ".join(payload["patient_context"]["symptoms"][:4])
        parts.append(f"ينبغي ربط الأعراض المذكورة ({sym}) بصورة الأشعة والمصادر الطبية المرفقة{cite_tag}.")
    elif cite_tag:
        parts.append(f"تم ربط التفسير بالإرشادات السريرية المسترجعة من قاعدة المعرفة الطبية{cite_tag}.")

    if payload["uncertain"]:
        parts.append("هذه الدرجة قريبة من عتبة القرار، لذا تُصنّف النتيجة كحالة تتطلب تحققاً إضافياً.")

    parts.append("المناطق المظللة توضّح ما أثّر على قرار النموذج ولا تُعد دليلاً مؤكداً على مرض.")
    return " ".join(parts)


class ExplainerAgent:
    """Produces a structured explanation using optional LLM or deterministic bilingual template."""

    def __init__(self, llm=None) -> None:
        self.llm = llm

    def run(self, payload: dict[str, Any]) -> tuple[str, str]:
        if not payload["findings"] or self.llm is None:
            return template_explanation(payload), "template"
        try:
            text = self.llm.generate(EXPLAIN_SYSTEM, json.dumps(payload, ensure_ascii=False))
            return (text, "llm") if text else (template_explanation(payload), "template")
        except Exception as exc:  # noqa: BLE001
            log.warning("Explainer LLM failed (%s); falling back to template", type(exc).__name__)
            return template_explanation(payload), "template"
