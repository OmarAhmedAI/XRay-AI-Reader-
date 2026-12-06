"""Explainer Agent: turns the classifier output + Member 2's SHAP regions into a plain-language explanation.

The LLM receives ONLY the structured payload built here (never the image, never user free text), so there is
no prompt-injection surface and no way to invent findings. A deterministic template is the fallback.
"""
import json
import logging

from ..llm import text_of
from ..schemas import Finding, LabelScore

log = logging.getLogger("xray_agent")

EXPLAIN_SYSTEM = """You explain the output of an X-ray classification model and its SHAP attribution to a non-expert.
Rules:
- Use ONLY the JSON provided. Do not add medical facts, causes, diagnoses, prognosis, treatment or advice.
- Do not state any percentage that is not in the JSON.
- For each finding: say what the model rated and how likely (probability_pct), then describe where the attribution
  points (the 'evidence' list) and whether it supports or argues against the finding.
- 'left/right/upper/lower' refer to the image as displayed, not the patient's sides.
- If 'uncertain' is true, say the score is close to the decision threshold.
- State that highlighted regions show what influenced the model and do not prove disease.
- 4 to 7 sentences. Write in the language given by 'language'. Do not add a disclaimer (added separately)."""


def humanize(label: str) -> str:
    return label.replace("_", " ")


def describe_region(bbox):
    """Deterministic location words for a normalised bbox (so the LLM never guesses anatomy)."""
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    h = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "central"
    v = "upper" if cy < 1 / 3 else "lower" if cy > 2 / 3 else "middle"
    where = "centre of the image" if (h == "central" and v == "middle") else f"{v}-{h} area of the image"
    area = (x1 - x0) * (y1 - y0)
    size = "small" if area < 0.05 else "medium" if area < 0.20 else "large"
    return where, size


def build_payload(findings: list[Finding], top_scores: list[LabelScore], uncertain: bool, modality: str,
                  language: str) -> dict:
    out = []
    for f in findings:
        regs = f.shap.regions if f.shap else []
        total = sum(abs(r.shap_value) for r in regs) or 1.0
        evidence = []
        for r in sorted(regs, key=lambda r: -abs(r.shap_value))[:3]:
            where, size = describe_region(r.bbox)
            evidence.append({"where": where, "size": size,
                             "direction": "supports" if r.shap_value > 0 else "argues against",
                             "share_of_attribution_pct": round(100 * abs(r.shap_value) / total)})
        out.append({"finding": humanize(f.label), "probability_pct": round(f.probability * 100),
                    "evidence": evidence})
    cands = [{"finding": humanize(s.label), "probability_pct": round(s.probability * 100)} for s in top_scores[:3]]
    return {"language": "Arabic" if language == "ar" else "English", "modality": modality,
            "uncertain": uncertain, "findings": out, "top_candidates": cands}


def template_explanation(payload: dict) -> str:
    if not payload["findings"]:
        cands = ", ".join(f"{c['finding']} ({c['probability_pct']}%)" for c in payload["top_candidates"])
        return ("The model did not rate any finding above its decision threshold. "
                f"Highest-scoring candidates: {cands}. A low score does not rule out abnormalities.")
    parts = []
    for f in payload["findings"]:
        s = f"The model rated '{f['finding']}' at {f['probability_pct']}%."
        if f["evidence"]:
            e = f["evidence"][0]
            s += (f" Its SHAP attribution points mainly to the {e['where']} ({e['size']} region, "
                  f"{e['share_of_attribution_pct']}% of the attribution), which {e['direction']} this finding.")
            for e in f["evidence"][1:]:
                s += (f" A {e['size']} region in the {e['where']} {e['direction']} it "
                      f"({e['share_of_attribution_pct']}%).")
        else:
            s += " No localisation was available for this finding."
        parts.append(s)
    if payload["uncertain"]:
        parts.append("This score is close to the decision threshold, so the result is uncertain.")
    parts.append("Highlighted regions show what influenced the model and do not prove disease.")
    return " ".join(parts)


class ExplainerAgent:
    def __init__(self, llm=None):
        self.llm = llm

    def run(self, payload: dict) -> tuple[str, str]:
        """Returns (text, source) where source is 'llm' or 'template'."""
        if not payload["findings"] or self.llm is None:
            return template_explanation(payload), "template"
        try:
            msg = self.llm.invoke([("system", EXPLAIN_SYSTEM), ("human", json.dumps(payload, ensure_ascii=False))])
            text = text_of(msg).strip()
            return (text, "llm") if text else (template_explanation(payload), "template")
        except Exception as exc:  # noqa: BLE001
            log.error("explainer LLM failed: %s", type(exc).__name__)
            return template_explanation(payload), "template"
