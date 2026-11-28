"""CyberShield Lite - message analysis module (rules + TF-IDF/Logistic Regression)."""
import re
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "message_model.joblib"

URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b[a-z0-9-]+\.(?:xyz|top|club|online|site|click|info)\b\S*|bit\.ly/\S+)", re.I)
NUM_RE = re.compile(r"\d+")
# \w alone splits Kannada/Hindi words at vowel signs, so Devanagari and Kannada ranges are added.
TOKEN_RE = re.compile(r"[\w\u0900-\u097F\u0C80-\u0CFF]+")


def clean_text(text: str) -> str:
    """Lowercase, replace URLs and numbers with placeholder tokens."""
    text = str(text).lower()
    text = URL_RE.sub(" urltoken ", text)
    text = NUM_RE.sub(" num ", text)
    return text


def tokenize(text: str):
    return TOKEN_RE.findall(text)


# ---------------------------------------------------------------- rule engine
# (category, regex, weight, human-readable reason). English, Hinglish, Hindi, Kannada.
_RULES_RAW = [
    ("digital_arrest", r"digital arrest|ಡಿಜಿಟಲ್ ಅರೆಸ್ಟ್|डिजिटल अरेस्ट", 0.6,
     "Mentions a 'digital arrest', which is not a real legal procedure in India"),
    ("digital_arrest", r"arrest warrant|will be arrested|you are (being )?(arrested|investigated)|gireftar|giraftar|गिरफ्तार|ಬಂಧ", 0.35,
     "Threatens arrest or legal action"),
    ("digital_arrest", r"\b(cbi|narcotics|ncb|enforcement directorate|cyber ?crime (cell|officer|branch)|customs|trai|supreme court)\b", 0.2,
     "Claims to be from a government or law-enforcement agency"),
    ("digital_arrest", r"money laundering|hawala|illegal drugs|drugs mile|मादक|ಮಾದಕ|illegal activity", 0.25,
     "Accuses you of a serious crime"),
    ("digital_arrest", r"(stay|remain|join|continue).{0,20}video call|video call (par|pe)|ವೀಡಿಯೊ ಕರೆ|do not (disconnect|inform|tell)|kisi ko mat bata|ಯಾರಿಗೂ ಹೇಳಬೇಡಿ|stay on camera", 0.35,
     "Tells you to stay on a video call and keep it secret"),
    ("digital_arrest", r"(safe|secure|government) account|rbi safe", 0.35,
     "Asks you to move money to a 'safe' or 'government' account"),
    ("otp_credential", r"\bkyc\b.{0,40}(update|verify|expire|pending)|update.{0,20}\bkyc\b|ಕೆವೈಸಿ", 0.3,
     "Pushes an urgent KYC update"),
    ("otp_credential", r"(account|card|netbanking|sim|number|aadhaar|pan).{0,40}(blocked|suspended|deactivated|disconnected|freeze|band ho|block ho|ನಿರ್ಬಂಧ|ಬ್ಲಾಕ್)", 0.3,
     "Threatens to block or suspend an account, card or number"),
    ("urgency", r"\b(immediately|urgent(ly)?|within \d+ ?(hours|hrs|mins?)|turant)\b|ತಕ್ಷಣ|ಈಗಲೇ|तुरंत", 0.15,
     "Creates time pressure"),
    ("fake_job", r"(work from home|ghar baithe|part[- ]time job|data entry job|ಮನೆಯಿಂದಲೇ).{0,80}(earn|kamayein|per day|daily|roz|ಗಳಿಸಿ|selected)|earn.{0,25}(per day|daily)", 0.3,
     "Promises easy daily income"),
    ("fake_job", r"(registration|processing|security|joining|training|id card).{0,25}(fee|fees|deposit|kit)|(fee|fees|deposit).{0,25}(registration|refundable|processing)|ನೋಂದಣಿ ಶುಲ್ಕ|ಪ್ರಕ್ರಿಯೆ ಶುಲ್ಕ|processing fee", 0.4,
     "Asks you to pay a fee to get a job"),
    ("parcel_delivery", r"(parcel|courier|package|shipment|delivery|ಪಾರ್ಸೆಲ್).{0,70}(held|seized|stuck|customs|redeliver|incomplete address|address galat|ruka|failed|ವಿಳಾಸ)", 0.35,
     "Claims a parcel problem that needs a payment or click"),
    ("investment_lottery", r"lottery|lucky draw|you have (won|jeeti)|aapne .{0,20}jeeti|ಲಾಟರಿ|ಬಹುಮಾನ ಪಡೆಯಲು|claim (your )?prize|prize money", 0.35,
     "Claims you won a prize you never entered for"),
    ("investment_lottery", r"guaranteed (returns|profit)|double your (money|crypto)|stock tips|vip group|\busdt\b|\bcrypto(currency)?\b", 0.35,
     "Promises guaranteed or doubled returns"),
    ("upi_payment", r"upi pin|यूपीआई पिन|ಯುಪಿಐ ಪಿನ್|collect request|approve the (collect )?request|wrong payment|sent to you by mistake", 0.4,
     "Asks for your UPI PIN or an approval to receive money (you never need a PIN to receive money)"),
    ("upi_payment", r"anydesk|teamviewer|quicksupport|screen ?share", 0.45,
     "Asks you to install a remote-access app"),
    ("link_request", r"\b(click|tap|open|visit)\b.{0,30}\b(link|here|below)\b|click here|is link par|ಈ ಲಿಂಕ್|https?://|www\.|bit\.ly/|\b[a-z0-9-]+\.(?:xyz|top|club|online|click)\b", 0.15,
     "Pushes you to click, or contains, a link"),
    ("payment_demand", r"\b(pay|transfer|deposit|send)\b.{0,30}(rs\.?|inr|₹|rupaye|rupees|fee|fees|deposit|fine|tax|duty)|(rs\.?|₹).{0,15}(fee|tax|duty|deposit)|bhejein|ಪಾವತಿಸಿ|ಶುಲ್ಕ", 0.2,
     "Demands an upfront payment or transfer"),
]
# Phrases that tell people NOT to share secrets (legit bank awareness notices). They are removed
# before checking for "share your OTP" so that safety advice is not flagged as a scam.
NEGATED_SHARE = re.compile(
    r"(?:do not|don't|never|kabhi|mat)\s+(?:\w+\s+){0,4}?(?:share|send|tell|give|forward|batayein|bhejein)\b"
    r"|\b(?:share|send|tell|give|bhejein|batayein)\s+(?:\w+\s+){0,3}?na\s+(?:karein|kare|kijiye)\b"
    r"|ಹಂಚಿಕೊಳ್ಳಬೇಡಿ|ಹೇಳಬೇಡಿ|ಕೊಡಬೇಡಿ",
    re.I,
)
OTP_SHARE = re.compile(
    r"\botp\b.{0,40}\b(?:share|send|tell|give|forward|bhejein|bhejiye|batayein|bataiye)\b"
    r"|\b(?:share|send|tell|give|forward)\b.{0,25}\b(?:otp|cvv|upi pin)\b"
    r"|ಒಟಿಪಿ.{0,30}(?:ಕಳುಹಿಸಿ|ತಿಳಿಸಿ)"
    r"|\b(?:otp|cvv|pin)\b.{0,15}\b(?:batayein|bhejein|bataiye)\b",
    re.I | re.S,
)
OTP_SHARE_WEIGHT = 0.4
OTP_SHARE_REASON = "Asks you to hand over an OTP, PIN or CVV"

RULES = [(cat, re.compile(pat, re.I | re.S), w, why) for cat, pat, w, why in _RULES_RAW]


def rule_analysis(text: str) -> dict:
    """Return {'score': 0-1, 'category': str|None, 'hits': [{category, weight, reason}]}."""
    hits, cat_scores = [], {}
    if OTP_SHARE.search(NEGATED_SHARE.sub(" ", text)):
        hits.append({"category": "otp_credential", "weight": OTP_SHARE_WEIGHT, "reason": OTP_SHARE_REASON})
        cat_scores["otp_credential"] = OTP_SHARE_WEIGHT
    for cat, rx, w, why in RULES:
        if rx.search(text):
            hits.append({"category": cat, "weight": w, "reason": why})
            cat_scores[cat] = cat_scores.get(cat, 0.0) + w
    score = min(1.0, sum(h["weight"] for h in hits))
    # generic helper categories should not name the scam type on their own
    named = {c: s for c, s in cat_scores.items() if c not in ("urgency", "link_request", "payment_demand")}
    category = max(named, key=named.get) if named else None
    return {"score": score, "category": category, "hits": hits}


# ------------------------------------------------------------------ ML model
_MODEL = None
_INV_VOCAB = None
_STOP = {"a", "an", "the", "to", "in", "of", "on", "is", "it", "this", "and", "or", "for",
         "you", "your", "are", "be", "at", "by", "we", "i", "me", "my"}


def _load_model():
    """Load the trained pipeline once. A missing model is NOT cached, so training can happen later."""
    global _MODEL, _INV_VOCAB
    if _MODEL is None and MODEL_PATH.exists():
        _MODEL = joblib.load(MODEL_PATH)
        word_vec = _MODEL.named_steps["features"].transformer_list[0][1]
        _INV_VOCAB = {i: t for t, i in word_vec.vocabulary_.items()}
    return _MODEL


def ml_analysis(text: str, top_k: int = 5):
    """Return {'prob': float, 'top_terms': [...]} or None if no trained model exists."""
    model = _load_model()
    if model is None:
        return None
    prob = float(model.predict_proba([text])[0][1])
    word_vec = model.named_steps["features"].transformer_list[0][1]
    n_word = len(word_vec.vocabulary_)
    coefs = model.named_steps["clf"].coef_[0][:n_word]
    row = word_vec.transform([text])
    contribs = [(_INV_VOCAB[i], float(v * coefs[i])) for i, v in zip(row.indices, row.data)]
    contribs = [(t, c) for t, c in contribs
                if c > 0 and t not in ("num", "urltoken") and not all(w in _STOP for w in t.split())]
    contribs.sort(key=lambda x: x[1], reverse=True)
    return {"prob": prob, "top_terms": [t for t, _ in contribs[:top_k]]}


# Initial design weights, not calibrated. Revisit after evaluation.
ML_WEIGHT, RULE_WEIGHT = 0.6, 0.4


def analyze_message(text: str) -> dict:
    if not text or not text.strip():  # an empty message must not pick up the model's baseline score
        return {"message_score": 0.0, "ml_prob": None, "rule_score": 0.0, "category": None,
                "reasons": [], "top_terms": [], "model_loaded": _load_model() is not None}
    rules = rule_analysis(text)
    ml = ml_analysis(text)
    if ml is None:
        message_score = rules["score"]
    else:
        message_score = ML_WEIGHT * ml["prob"] + RULE_WEIGHT * rules["score"]
    return {
        "message_score": round(message_score, 4),
        "ml_prob": None if ml is None else round(ml["prob"], 4),
        "rule_score": round(rules["score"], 4),
        "category": rules["category"],
        "reasons": [h["reason"] for h in rules["hits"]],
        "top_terms": [] if ml is None else ml["top_terms"],
        "model_loaded": ml is not None,
    }