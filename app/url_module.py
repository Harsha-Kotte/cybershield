"""CyberShield Lite - URL analysis module (domain-name ML + rule heuristics).

IMPORTANT: this module never opens, fetches or resolves a URL. It only reads the text of the address.

Design: the ML model sees ONLY the registered domain (e.g. "sbi-kyc-update.xyz"), because the legit
training data (Tranco) contains bare domains while the phishing data (PhishTank) contains full URLs.
Path/subdomain/scheme signals are handled by the rules instead, so the model cannot cheat by learning
"has a path = phishing".
"""
import math
import re
from pathlib import Path
from urllib.parse import urlsplit

import joblib

URL_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "url_model.joblib"

SECOND_LEVEL = {"co", "com", "org", "net", "gov", "ac", "edu", "nic", "res", "firm", "gen", "ind"}
SUSPICIOUS_TLDS = {"xyz", "top", "club", "click", "icu", "buzz", "gq", "cf", "tk", "ml", "ga", "cfd",
                   "sbs", "rest", "monster", "online", "site", "work", "support", "loan", "zip", "mov"}
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "cutt.ly", "rb.gy", "shorturl.at",
              "ow.ly", "tiny.cc", "t.ly", "buff.ly"}

IPV4_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.\-]*://", re.I)
KEYWORD_RE = re.compile(r"login|log-in|signin|sign-in|verify|verification|update|secure|account|kyc|otp|"
                        r"bonus|reward|claim|refund|suspend|unlock|wallet", re.I)

# (display name, substring keywords, whole-token keywords, official domains)
# Starter list only: extend it. A host ending in ".gov.in" or ".nic.in" cannot be registered by the public.
_GOV = ["gov.in", "nic.in"]
BRANDS = [
    ("SBI", ["onlinesbi", "statebankofindia"], ["sbi", "yono"], ["sbi.co.in", "onlinesbi.com", "onlinesbi.sbi", "sbi"]),
    ("HDFC Bank", ["hdfcbank"], ["hdfc"], ["hdfcbank.com", "hdfc.com"]),
    ("ICICI Bank", ["icici"], [], ["icicibank.com", "icici.com", "icicidirect.com", "icicilombard.com", "iciciprulife.com", "icicipruamc.com", "icicisecurities.com"]),
    ("Axis Bank", ["axisbank"], [], ["axisbank.com"]),
    ("Kotak", ["kotak"], [], ["kotak.com", "kotaksecurities.com"]),
    ("Paytm", ["paytm"], [], ["paytm.com", "paytmbank.com", "paytmmall.com"]),
    ("PhonePe", ["phonepe"], [], ["phonepe.com"]),
    ("Google", ["google"], [], ["google.com", "google.co.in", "googleusercontent.com", "googleapis.com", "gstatic.com", "googlemail.com", "googletagmanager.com", "googlesyndication.com", "googleadservices.com"]),
    ("Amazon", ["amazon"], [], ["amazon.in", "amazon.com", "amazon.co.in", "amazonaws.com", "amazon.co.uk", "amazonpay.in", "amazon.jobs"]),
    ("Flipkart", ["flipkart"], [], ["flipkart.com"]),
    ("IRCTC", ["irctc"], [], ["irctc.co.in", "irctctourism.com"]),
    ("UIDAI / Aadhaar", ["uidai", "aadhaar", "aadhar"], [], ["uidai.gov.in"] + _GOV),
    ("Income Tax Department", ["incometax"], [], ["incometax.gov.in", "incometaxindia.gov.in"] + _GOV),
    ("India Post", ["indiapost"], [], ["indiapost.gov.in"] + _GOV),
    ("NPCI / UPI", ["npci"], [], ["npci.org.in"]),
    ("FedEx", ["fedex"], [], ["fedex.com"]),
    ("DHL", [], ["dhl"], ["dhl.com"]),
    ("WhatsApp", ["whatsapp"], [], ["whatsapp.com", "whatsapp.net"]),
    ("Netflix", ["netflix"], [], ["netflix.com"]),
    ("PayPal", ["paypal"], [], ["paypal.com"]),
    ("Microsoft", ["microsoft"], [], ["microsoft.com", "live.com", "office.com", "office365.com", "microsoftonline.com"]),
    ("Apple", [], ["apple", "icloud"], ["apple.com", "icloud.com"]),
    ("an Indian government agency", [], ["cbi", "trai", "ncb", "police", "customs", "rbi"], ["rbi.org.in"] + _GOV),
]


# ------------------------------------------------------------------ parsing
def registered_domain(host: str, is_ip: bool = False) -> str:
    """Approximate registered domain (no public-suffix list): last 2 labels, or 3 for co.in-style suffixes."""
    if is_ip:
        return host
    labels = host.split(".")
    if len(labels) >= 3 and labels[-2] in SECOND_LEVEL and len(labels[-1]) == 2:
        return ".".join(labels[-3:])
    if len(labels) >= 2:
        return ".".join(labels[-2:])
    return host


def parse_url(raw):
    """Return a dict describing the address, or None if no usable web address is found. Never fetches."""
    if raw is None:
        return None
    s = str(raw).strip().strip("<>\"'")
    if not s or any(c.isspace() for c in s):
        return None
    explicit = bool(SCHEME_RE.match(s))
    try:
        parts = urlsplit(s if explicit else "//" + s)
        host = (parts.hostname or "").lower().rstrip(".")
    except ValueError:
        return None
    if explicit and parts.scheme.lower() not in ("http", "https", "ftp"):
        return None
    is_ip = bool(IPV4_RE.match(host)) or ":" in host or host.isdigit()
    if not host or not (is_ip or "." in host):
        return None
    if host.startswith("www.") and not is_ip:
        host = host[4:]
    netloc = parts.netloc
    userinfo = netloc.rsplit("@", 1)[0] if "@" in netloc else ""
    return {
        "scheme": parts.scheme.lower() if explicit else "",
        "host": host,
        "registered": registered_domain(host, is_ip),
        "is_ip": is_ip,
        "userinfo": userinfo.lower(),
        "has_userinfo": "@" in netloc,
        "path_query": (parts.path + ("?" + parts.query if parts.query else "")).lower(),
        "length": len(s),
    }


# ------------------------------------------------------- ML: domain features
FEATURE_NAMES = ["domain_length", "num_hyphens", "num_digits", "digit_ratio", "is_ip", "is_punycode",
                 "suspicious_tld", "longest_label", "entropy", "tld_length"]


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in (s.count(ch) for ch in set(s)))


def domain_features(reg: str, is_ip: bool = False) -> list:
    """10 numeric features computed from the registered domain only."""
    labels = reg.split(".")
    tld = labels[-1]
    compact = reg.replace(".", "")
    digits = sum(ch.isdigit() for ch in reg)
    return [
        float(len(reg)),
        float(reg.replace("xn--", "").count("-")),
        float(digits),
        digits / len(reg) if reg else 0.0,
        1.0 if is_ip else 0.0,
        1.0 if "xn--" in reg else 0.0,
        1.0 if tld in SUSPICIOUS_TLDS else 0.0,
        float(max(len(x) for x in labels)),
        _entropy(compact),
        float(len(tld)),
    ]


# ------------------------------------------------------------- rule engine
def _is_official(p: dict, official) -> bool:
    return any(p["registered"] == d or p["host"] == d or p["host"].endswith("." + d) for d in official)


def url_rules(p: dict) -> dict:
    """Return {'score': 0-1, 'hits': [{weight, reason}]} for a parsed URL."""
    hits = []

    def add(weight, reason):
        hits.append({"weight": weight, "reason": reason})

    host, reg = p["host"], p["registered"]
    if p["has_userinfo"]:
        add(0.35, "Contains '@' before the real site name; the browser goes to the part AFTER the '@'")
    if p["is_ip"]:
        add(0.30, "Uses a raw IP address instead of a normal website name")
    if "xn--" in host:
        add(0.20, "Uses look-alike (punycode) characters that can imitate a real site")
    if reg in SHORTENERS:
        add(0.20, "Shortened link that hides the real destination (not automatically malicious)")
    if reg.rsplit(".", 1)[-1] in SUSPICIOUS_TLDS and not p["is_ip"]:
        add(0.15, "Uses a domain ending often seen in scam sites")
    if p["scheme"] == "http":
        add(0.10, "Not encrypted (HTTP). Note: HTTPS alone does not prove a site is safe")
    if reg.replace("xn--", "").count("-") >= 3:
        add(0.15, "Domain name stuffed with hyphens")
    if len(host.split(".")) - len(reg.split(".")) >= 3:
        add(0.15, "Unusually many sub-domains")
    if p["length"] > 75:
        add(0.10, "Very long web address")
    if re.search(r"https?(://|%3a%2f%2f)", p["path_query"]):
        add(0.15, "Contains another web address inside the link (possible redirect)")
    haystack = host + " " + p["userinfo"]
    tokens = set(re.split(r"[^a-z0-9]+", haystack))
    for name, subs, toks, official in BRANDS:
        if (any(k in haystack for k in subs) or any(t in tokens for t in toks)) and not _is_official(p, official):
            add(0.45, f"Looks like {name} but is not its official domain")
            break
    if KEYWORD_RE.search(host + p["path_query"]):
        add(0.20, "Contains words like login, verify, update, KYC or account")
    return {"score": min(1.0, sum(h["weight"] for h in hits)), "hits": hits}


# ------------------------------------------------------------------- ML model
_BUNDLE = None


def _load_model():
    """Load the trained RandomForest once. A missing model is NOT cached, so training can happen later."""
    global _BUNDLE
    if _BUNDLE is None and URL_MODEL_PATH.exists():
        _BUNDLE = joblib.load(URL_MODEL_PATH)
    return _BUNDLE


def ml_analysis(p: dict):
    bundle = _load_model()
    if bundle is None:
        return None
    model = bundle["model"]
    feats = domain_features(p["registered"], p["is_ip"])
    prob = float(model.predict_proba([feats])[0][list(model.classes_).index(1)])
    return {"prob": prob, "features": dict(zip(FEATURE_NAMES, [round(f, 3) for f in feats]))}


# Initial design weights, not calibrated. Same values as the message module on purpose.
URL_ML_WEIGHT, URL_RULE_WEIGHT = 0.6, 0.4


def analyze_url(url: str) -> dict:
    p = parse_url(url)
    if p is None:
        return {"valid": False, "url_score": 0.0, "ml_prob": None, "rule_score": 0.0,
                "registered_domain": None, "reasons": ["No valid web address found in this input"],
                "domain_features": {}, "model_loaded": _load_model() is not None}
    rules = url_rules(p)
    ml = ml_analysis(p)
    score = rules["score"] if ml is None else URL_ML_WEIGHT * ml["prob"] + URL_RULE_WEIGHT * rules["score"]
    return {
        "valid": True,
        "url_score": round(score, 4),
        "ml_prob": None if ml is None else round(ml["prob"], 4),
        "rule_score": round(rules["score"], 4),
        "registered_domain": p["registered"],
        "reasons": [h["reason"] for h in rules["hits"]],
        "domain_features": {} if ml is None else ml["features"],
        "model_loaded": ml is not None,
    }
