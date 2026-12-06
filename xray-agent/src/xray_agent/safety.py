"""Deterministic safety layer. The LLM can never bypass it."""
import re

DISCLAIMERS = {
    "en": "⚠️ AI decision-support output for research/education. Not a diagnosis and not a substitute for a "
          "qualified radiologist or physician. Highlighted regions show what influenced the model, not "
          "confirmed pathology.",
    "ar": "⚠️ مخرجات ذكاء اصطناعي لدعم القرار لأغراض البحث والتعليم فقط. ليست تشخيصًا ولا تغني عن طبيب الأشعة "
          "أو الطبيب المختص. المناطق المظللة توضّح ما أثّر على النموذج وليست دليلًا مؤكدًا على مرض.",
}

FORBIDDEN = re.compile(
    r"\b(you have|diagnos\w*|definitely|certainly|confirmed|prescrib\w*|surgery|surgical|medication|"
    r"treatment|should (take|start|stop|undergo))\b|تشخيص|علاج|دواء|جراحة|أنت مصاب",
    re.IGNORECASE,
)
PCT = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def allowed_numbers(payload: dict) -> set:
    nums = set()
    for f in payload.get("findings", []):
        nums.add(str(f["probability_pct"]))
        nums.update(str(e["share_of_attribution_pct"]) for e in f["evidence"])
    nums.update(str(c["probability_pct"]) for c in payload.get("top_candidates", []))
    return nums


def check_text(text: str, payload: dict):
    """Return (ok, reasons). Faithfulness: every percentage must come from the payload."""
    reasons = []
    if not text.strip():
        reasons.append("empty")
    if FORBIDDEN.search(text):
        reasons.append("forbidden_language")
    allowed = allowed_numbers(payload)
    if any(m not in allowed for m in PCT.findall(text)):
        reasons.append("unsupported_number")
    return (not reasons), reasons
