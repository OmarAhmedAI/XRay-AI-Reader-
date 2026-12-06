from xray_agent.safety import DISCLAIMERS, check_text

PAYLOAD = {"findings": [{"probability_pct": 82, "evidence": [{"share_of_attribution_pct": 75}]}],
           "top_candidates": [{"probability_pct": 12}]}


def test_clean_text_passes():
    assert check_text("The model rated it at 82%, mostly from one region (75%).", PAYLOAD)[0]


def test_forbidden_language_blocked():
    for bad in ["You have pneumonia.", "This is a confirmed diagnosis.", "Surgery is advised.", "هذا تشخيص مؤكد"]:
        ok, reasons = check_text(bad, PAYLOAD)
        assert not ok and "forbidden_language" in reasons


def test_unsupported_number_blocked():
    ok, reasons = check_text("The model is 99% sure.", PAYLOAD)
    assert not ok and "unsupported_number" in reasons


def test_empty_blocked():
    assert not check_text("  ", PAYLOAD)[0]


def test_disclaimers_in_both_languages():
    assert set(DISCLAIMERS) == {"en", "ar"}
