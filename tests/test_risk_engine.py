import pytest

from app.risk_engine import (
    SCORE_EXPLANATION,
    assess_risk,
    calculate_hybrid_score,
    determine_category,
    generate_recommendations,
)


def test_calculate_hybrid_score_both_inputs_risk_conservative():
    # If M is high and U is low, the combined score is not diluted by U
    unrounded, final = calculate_hybrid_score(0.8, 0.2)
    assert unrounded == pytest.approx(80.0)
    assert final == 80.0

    # If U is high and M is low, the combined score is not diluted by M
    unrounded, final = calculate_hybrid_score(0.2, 0.9)
    assert unrounded == pytest.approx(90.0)
    assert final == 90.0

    # Equal values
    unrounded, final = calculate_hybrid_score(0.5, 0.5)
    assert unrounded == pytest.approx(50.0)
    assert final == 50.0


def test_calculate_hybrid_score_single_inputs():
    # Message only
    unrounded, final = calculate_hybrid_score(0.654, None)
    assert unrounded == pytest.approx(65.4)
    assert final == 65.4

    # URL only
    unrounded, final = calculate_hybrid_score(None, 0.351)
    assert unrounded == pytest.approx(35.1)
    assert final == 35.1

    # Neither provided
    with pytest.raises(ValueError, match="At least one score"):
        calculate_hybrid_score(None, None)


def test_determine_category_boundaries():
    # Low: 0 to <40.0
    assert determine_category(0.0) == "Low"
    assert determine_category(25.0) == "Low"
    assert determine_category(39.9) == "Low"
    assert determine_category(39.99) == "Low"

    # Medium: 40.0 to <70.0
    assert determine_category(40.0) == "Medium"
    assert determine_category(55.5) == "Medium"
    assert determine_category(69.9) == "Medium"
    assert determine_category(69.99) == "Medium"

    # High: 70.0 to 100.0
    assert determine_category(70.0) == "High"
    assert determine_category(85.0) == "High"
    assert determine_category(100.0) == "High"


def test_assess_risk_empty_or_whitespace_raises_value_error():
    with pytest.raises(ValueError, match="At least one non-empty field"):
        assess_risk(None, None)

    with pytest.raises(ValueError, match="At least one non-empty field"):
        assess_risk("", "   ")


def test_assess_risk_message_only():
    res = assess_risk(text="Your account is blocked. Update KYC immediately.")
    assert "message_analysis" in res
    assert "url_analysis" not in res
    assert 0.0 <= res["final_score"] <= 100.0
    assert res["category"] in ("Low", "Medium", "High")
    assert isinstance(res["reasons"], list) and len(res["reasons"]) > 0
    assert isinstance(res["recommendations"], list) and len(res["recommendations"]) > 0
    assert res["explanation"] == SCORE_EXPLANATION


def test_assess_risk_url_only():
    res = assess_risk(url="http://sbi-kyc-update.xyz/login")
    assert "url_analysis" in res
    assert "message_analysis" not in res
    assert 0.0 <= res["final_score"] <= 100.0
    assert res["category"] in ("Medium", "High")
    assert res["url_analysis"]["valid"] is True


def test_assess_risk_combined_conservative():
    # Safe message but highly suspicious phishing URL
    safe_text = "Dinner at 8 tonight? Mom is making biryani."
    phish_url = "http://sbi-kyc-update.xyz/login"

    res = assess_risk(text=safe_text, url=phish_url)
    assert "message_analysis" in res
    assert "url_analysis" in res

    m_score = res["message_analysis"]["message_score"]
    u_score = res["url_analysis"]["url_score"]

    # Final score must NOT be diluted below the dangerous URL score
    assert res["final_score"] >= round(u_score * 100, 1)
    assert any("sbi" in r.lower() or "xyz" in r.lower() or "login" in r.lower() for r in res["reasons"])


def test_assess_risk_digital_arrest_advice():
    text = "You are under digital arrest by CBI. Stay on this video call."
    res = assess_risk(text=text)
    assert res["category"] in ("Medium", "High")
    advice_blob = " ".join(res["recommendations"]).lower()
    assert "digital arrest" in advice_blob
    assert "1930" in advice_blob
    assert "cybercrime.gov.in" in advice_blob
