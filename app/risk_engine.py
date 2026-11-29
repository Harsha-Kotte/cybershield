"""CyberShield Lite - Hybrid Risk Engine.

Combines message analysis and URL analysis outputs into a unified 0–100 risk score,
risk category (Low, Medium, High), evidence reasons, and actionable safety recommendations.
"""
from typing import Optional

from app.message_module import analyze_message
from app.url_module import analyze_url

THRESHOLD_MEDIUM = 40.0
THRESHOLD_HIGH = 70.0

SCORE_EXPLANATION = (
    "The final risk score is a heuristic risk indicator (0–100) combining message and URL "
    "signals and heuristic rules. It is a decision-support metric, not a statistical probability "
    "that an input is malicious."
)

HELPLINE_RECOMMENDATION = (
    "If you suspect fraud or have lost money, report immediately to the National Cyber Crime "
    "Reporting Portal (https://cybercrime.gov.in) or call the national helpline 1930."
)


def calculate_hybrid_score(
    message_score: Optional[float],
    url_score: Optional[float],
) -> tuple[float, float]:
    """Calculate unrounded score (0-100) and rounded final_score (0-100).

    Formula (Option C: Risk-Conservative):
    - When both provided:
        weighted = 0.5 * M + 0.5 * U
        unrounded = max(weighted, M, U) * 100.0
        final_score = round(unrounded, 1)
    - Message only:
        unrounded = M * 100.0
        final_score = round(unrounded, 1)
    - URL only:
        unrounded = U * 100.0
        final_score = round(unrounded, 1)
    """
    if message_score is None and url_score is None:
        raise ValueError("At least one score (message_score or url_score) must be provided.")

    if message_score is not None and url_score is not None:
        weighted = 0.5 * message_score + 0.5 * url_score
        unrounded = max(weighted, message_score, url_score) * 100.0
    elif message_score is not None:
        unrounded = message_score * 100.0
    else:
        unrounded = url_score * 100.0

    # Clamp to [0.0, 100.0]
    unrounded = max(0.0, min(100.0, unrounded))
    final_score = round(unrounded, 1)
    return unrounded, final_score


def determine_category(unrounded_score: float) -> str:
    """Determine risk category using unrounded score to avoid boundary rounding errors:

    - Low: 0 to <40.0 (0–39.9)
    - Medium: 40.0 to <70.0 (40–69.9)
    - High: 70.0 to 100.0
    """
    if unrounded_score < THRESHOLD_MEDIUM:
        return "Low"
    elif unrounded_score < THRESHOLD_HIGH:
        return "Medium"
    else:
        return "High"


def generate_recommendations(
    category: str,
    msg_analysis: Optional[dict] = None,
    url_analysis: Optional[dict] = None,
) -> list[str]:
    """Generate structured, deduplicated safety recommendations."""
    recs = []

    # 1. Primary action advice based on risk level
    if category == "High":
        recs.append("Do not respond to the sender, click links, or proceed with any requested actions.")
        recs.append("Never share OTPs, passwords, UPI PINs, bank details, or personal identity documents.")
    elif category == "Medium":
        recs.append("Exercise caution. Verify the sender's identity through official, independent contact channels.")
    else:
        recs.append("No immediate threat detected. Always verify unsolicited messages before sharing information.")

    # 2. Specific advice from message category and triggers
    if msg_analysis:
        cat = msg_analysis.get("category")
        reasons_text = " ".join(msg_analysis.get("reasons", [])).lower()

        if cat == "digital_arrest" or "digital arrest" in reasons_text or "video call" in reasons_text:
            recs.append(
                "There is NO legal concept of 'digital arrest' in India. Police, CBI, ED, and customs officials "
                "never place citizens under arrest or conduct interrogations over Skype, WhatsApp, or video call."
            )
        if cat == "otp_credential" or "otp" in reasons_text:
            recs.append("Banks and legitimate services will NEVER ask you for an OTP, PIN, or CVV to unblock or verify an account.")
        if cat == "fake_job":
            recs.append("Legitimate employers never demand a registration fee, training fee, or deposit for job offers.")
        if cat == "upi_payment" or "upi" in reasons_text:
            recs.append("You NEVER need to enter your UPI PIN to receive money. Do not install screen-sharing software (AnyDesk, TeamViewer).")
        if cat == "parcel_delivery":
            recs.append("Track shipments only on the official courier website or app, never via links sent in SMS.")
        if cat == "investment_lottery":
            recs.append("Avoid schemes offering guaranteed daily profits, high returns on crypto, or lottery prizes for unentered contests.")

    # 3. Specific advice from URL findings
    if url_analysis:
        if not url_analysis.get("valid", True):
            recs.append("The submitted web address appears malformed. Do not attempt to browse to it.")
        else:
            url_reasons = " ".join(url_analysis.get("reasons", [])).lower()
            if "looks like" in url_reasons or "not its official domain" in url_reasons:
                recs.append("The web address imitates a recognized brand or government service. Navigate to the official domain directly.")
            if "punycode" in url_reasons or "raw ip" in url_reasons or "shortened link" in url_reasons:
                recs.append("The web address uses obfuscation (such as raw IP, punycode, or link shortening) to disguise the destination.")

    # 4. Official reporting channels
    if category in ("Medium", "High"):
        recs.append(HELPLINE_RECOMMENDATION)
    else:
        recs.append("For cyber fraud assistance or queries, call 1930 or visit https://cybercrime.gov.in.")

    # Deduplicate while preserving insertion order
    seen = set()
    deduped = []
    for r in recs:
        if r not in seen:
            seen.add(r)
            deduped.append(r)
    return deduped


def assess_risk(text: Optional[str] = None, url: Optional[str] = None) -> dict:
    """Perform unified risk evaluation on message text, URL, or both.

    Raises:
        ValueError: If neither text nor url contains non-whitespace content.
    """
    clean_text = text.strip() if text and text.strip() else None
    clean_url = url.strip() if url and url.strip() else None

    if not clean_text and not clean_url:
        raise ValueError("At least one non-empty field ('text' or 'url') must be provided.")

    msg_res = analyze_message(clean_text) if clean_text else None
    url_res = analyze_url(clean_url) if clean_url else None

    m_score = msg_res["message_score"] if msg_res else None
    u_score = url_res["url_score"] if url_res else None

    unrounded, final_score = calculate_hybrid_score(m_score, u_score)
    category = determine_category(unrounded)

    # Collect and deduplicate reasons
    reasons = []
    if msg_res:
        reasons.extend(msg_res.get("reasons", []))
    if url_res:
        reasons.extend(url_res.get("reasons", []))

    seen_reasons = set()
    deduped_reasons = []
    for r in reasons:
        if r not in seen_reasons:
            seen_reasons.add(r)
            deduped_reasons.append(r)

    if not deduped_reasons:
        deduped_reasons = ["No suspicious indicators flagged."]

    recommendations = generate_recommendations(category, msg_res, url_res)

    result = {
        "final_score": final_score,
        "category": category,
        "reasons": deduped_reasons,
        "recommendations": recommendations,
        "explanation": SCORE_EXPLANATION,
    }

    if msg_res is not None:
        result["message_analysis"] = msg_res
    if url_res is not None:
        result["url_analysis"] = url_res

    return result
