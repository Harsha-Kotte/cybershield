import pytest

from app.url_module import (URL_MODEL_PATH, analyze_url, domain_features, parse_url, registered_domain,
                            url_rules)

FLAGGED = [  # (url, expected phrase in a reason)
    ("http://sbi-kyc-update.xyz/login", "SBI"),
    ("http://192.168.10.5/verify/account", "IP address"),
    ("http://paypal.com@evil-site.top/signin", "'@'"),
    ("https://hdfcbank-secure-login-482.top/verify", "HDFC Bank"),
    ("https://www.google.com.account-check.xyz/signin", "Google"),
]

NOT_FLAGGED = [  # rules score must stay below 0.40
    "https://www.google.com/",
    "https://mail.google.com/mail/u/0/",
    "https://accounts.google.com/signin",
    "https://www.sbi.co.in/web/personal-banking",
    "https://onlinesbi.sbi",
    "https://www.incometax.gov.in/iec/foportal/",
    "https://www.amazon.in/gp/your-account",
    "https://vtu.ac.in/en/",
    "https://bit.ly/3abcXYZ",
    "example.com/path",
]


@pytest.mark.parametrize("url,phrase", FLAGGED)
def test_suspicious_urls_flagged_by_rules(url, phrase):
    p = parse_url(url)
    result = url_rules(p)
    assert result["score"] >= 0.4
    assert any(phrase in h["reason"] for h in result["hits"])


@pytest.mark.parametrize("url", NOT_FLAGGED)
def test_legit_urls_not_flagged_by_rules(url):
    assert url_rules(parse_url(url))["score"] < 0.4


@pytest.mark.parametrize("bad", ["", "   ", "hello", "not a url with spaces", "javascript:alert(1)", None])
def test_invalid_input_is_handled(bad):
    out = analyze_url(bad)
    assert out["valid"] is False and out["url_score"] == 0.0


def test_registered_domain_handles_indian_suffixes():
    assert registered_domain("www.sbi.co.in") == "sbi.co.in"
    assert registered_domain("eportal.incometax.gov.in") == "incometax.gov.in"
    assert registered_domain("mail.google.com") == "google.com"
    assert registered_domain("evil.xyz") == "evil.xyz"


def test_parse_url_without_scheme_and_with_www():
    p = parse_url("WWW.Example.com/Path?a=1")
    assert p["host"] == "example.com" and p["registered"] == "example.com" and p["scheme"] == ""


def test_shortener_alone_is_not_enough_to_flag():
    out = url_rules(parse_url("https://bit.ly/abc"))
    assert 0 < out["score"] < 0.4
    assert any("hides the real destination" in h["reason"] for h in out["hits"])


def test_domain_features_length_matches_names():
    from app.url_module import FEATURE_NAMES
    assert len(domain_features("sbi-kyc-update.xyz")) == len(FEATURE_NAMES)


def test_analyze_url_output_shape():
    out = analyze_url("http://sbi-kyc-update.xyz/login")
    for key in ("valid", "url_score", "ml_prob", "rule_score", "registered_domain", "reasons",
                "domain_features", "model_loaded"):
        assert key in out
    assert out["valid"] is True and 0.0 <= out["url_score"] <= 1.0


@pytest.mark.skipif(not URL_MODEL_PATH.exists(), reason="run scripts/train_url.py first")
def test_trained_model_rates_odd_domain_above_well_known_domain():
    odd = analyze_url("http://secure-login-verify-882.xyz")["ml_prob"]
    known = analyze_url("https://google.com")["ml_prob"]
    assert odd > known
