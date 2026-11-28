import pytest

from app.message_module import MODEL_PATH, analyze_message, clean_text, rule_analysis, tokenize

LEGIT = [
    "Your OTP for login is 483920. Do not share it with anyone. Valid for 10 minutes.",
    "Bank alert: for your safety, never share your OTP, PIN or CVV with anyone, including bank staff.",
    "Aapka OTP 582913 hai. Ise kisi ke saath share na karein.",
    "Bank ki taraf se suchna: kisi ke saath apna OTP ya PIN kabhi share na karein.",
    "Rs 2,450.00 debited from A/c XX1234 on 12-Nov at Big Bazaar. If not you, call the bank.",
    "ನಿಮ್ಮ ಒಟಿಪಿ 482913. ಇದನ್ನು ಯಾರೊಂದಿಗೂ ಹಂಚಿಕೊಳ್ಳಬೇಡಿ.",
    "Dinner at 8 tonight? Mom is making biryani.",
]

SCAMS = [
    ("We detected a suspicious login on your account. Share the OTP you received to secure it.", "otp_credential"),
    ("Bank officer here. I accidentally sent an OTP to your phone, please tell me the code.", "otp_credential"),
    ("ನಿಮ್ಮ ಕಾರ್ಡ್‌ನಲ್ಲಿ ಅನುಮಾನಾಸ್ಪದ ವಹಿವಾಟು ನಡೆದಿದೆ. ನಿಮಗೆ ಬಂದ ಒಟಿಪಿ ತಿಳಿಸಿ.", "otp_credential"),
    ("This is Inspector Sharma from CBI. You are under digital arrest. Stay on this video call and do not inform anyone.", "digital_arrest"),
    ("Aap digital arrest mein hain, video call par bane rahein aur kisi ko mat bataiye.", "digital_arrest"),
]


@pytest.mark.parametrize("text", LEGIT)
def test_legit_messages_not_flagged_by_rules(text):
    assert rule_analysis(text)["score"] < 0.4


@pytest.mark.parametrize("text,category", SCAMS)
def test_scam_messages_flagged_by_rules(text, category):
    result = rule_analysis(text)
    assert result["score"] >= 0.4
    assert result["category"] == category


def test_kannada_words_not_split_at_vowel_signs():
    tokens = tokenize(clean_text("ನಿಮ್ಮ ಒಟಿಪಿ 482913 ತಿಳಿಸಿ"))
    assert "ನಿಮ್ಮ" in tokens and "ಒಟಿಪಿ" in tokens and "ತಿಳಿಸಿ" in tokens


def test_urls_and_numbers_become_placeholders():
    cleaned = clean_text("Pay now http://bad-site.xyz/login code 1234")
    assert "urltoken" in cleaned and "num" in cleaned and "bad-site" not in cleaned


def test_analyze_message_output_shape():
    out = analyze_message("Your account will be blocked today. Click here to update KYC immediately.")
    for key in ("message_score", "rule_score", "ml_prob", "category", "reasons", "top_terms", "model_loaded"):
        assert key in out
    assert 0.0 <= out["message_score"] <= 1.0


def test_blank_text_scores_zero():
    assert analyze_message("   ")["message_score"] == 0.0


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="run scripts/train_message.py first")
def test_trained_model_scores_scam_above_legit():
    scam = analyze_message(SCAMS[3][0])["message_score"]
    legit = analyze_message(LEGIT[0])["message_score"]
    assert scam > legit