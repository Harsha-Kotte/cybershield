"""CyberShield Lite - Holdout Preparation and Validation Tools.

Provides utilities for:
- Validating the independent holdout dataset schema, category distribution, and verification records.
- Generating the holdout CSV template for 100 legitimate and 50 phishing domains.
- Documenting the PhiUSIIL UCI dataset schema and safe offline ingestion protocol.
Never visits or fetches live URLs.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from app.url_module import parse_url

HOLDOUT_REQUIRED_COLUMNS = [
    "domain",
    "url",
    "label",
    "category",
    "source",
    "source_page",
    "verification_date",
    "verification_status",
    "notes",
]

PROPOSED_LEGIT_DISTRIBUTION = {
    "Colleges/polytechnics": 25,
    "Schools/coaching": 15,
    "Clinics/hospitals": 15,
    "Small businesses": 20,
    "Government/panchayat/municipal": 15,
    "NGOs/trusts": 10,
}

TARGET_PHISH_COUNT = 50


def validate_holdout_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate an independent holdout DataFrame against methodological guidelines.

    Ensures:
    - Required columns exist
    - Labels are binary (0 or 1)
    - Registered domains are valid
    - No duplicate domains
    - Category distribution tracks targets
    - Verification metadata is recorded
    """
    errors: List[str] = []
    warnings: List[str] = []

    # 1. Column presence
    missing_cols = [c for c in HOLDOUT_REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        return {
            "valid": False,
            "errors": [f"Missing required columns: {missing_cols}"],
            "warnings": [],
            "counts": {},
            "category_counts": {},
        }

    # 2. Row count checks
    n_total = len(df)
    if n_total == 0:
        return {
            "valid": False,
            "errors": ["Holdout DataFrame is empty"],
            "warnings": [],
            "counts": {},
            "category_counts": {},
        }

    # 3. Label validation
    invalid_labels = df[~df["label"].astype(str).str.strip().isin(["0", "1"])]
    if len(invalid_labels) > 0:
        errors.append(f"Found {len(invalid_labels)} rows with invalid label (must be 0 or 1)")

    # 4. Domain parsing & duplication
    parsed_domains = []
    for idx, row in df.iterrows():
        raw_d = str(row["domain"]).strip()
        p = parse_url(raw_d if "://" in raw_d else "https://" + raw_d)
        if not p or not p["registered"]:
            errors.append(f"Row {idx}: Invalid domain string '{raw_d}'")
        else:
            parsed_domains.append(p["registered"])

    duplicates = pd.Series(parsed_domains).value_counts()
    dupe_keys = duplicates[duplicates > 1].index.tolist()
    if dupe_keys:
        errors.append(f"Found duplicate registered domains in holdout: {dupe_keys}")

    # 5. Counts & Categories
    legit_df = df[df["label"].astype(str).str.strip() == "0"]
    phish_df = df[df["label"].astype(str).str.strip() == "1"]

    n_legit = len(legit_df)
    n_phish = len(phish_df)

    category_counts = legit_df["category"].value_counts().to_dict()

    for expected_cat, target_n in PROPOSED_LEGIT_DISTRIBUTION.items():
        actual_n = category_counts.get(expected_cat, 0)
        if actual_n < target_n:
            warnings.append(
                f"Category '{expected_cat}': current count {actual_n} is below target {target_n}"
            )

    # 6. Verification metadata completeness
    unverified = df[df["verification_status"].astype(str).str.strip().str.lower().isin(["", "unverified", "none", "nan"])]
    if len(unverified) > 0:
        warnings.append(f"{len(unverified)} rows lack completed verification_status")

    missing_source = df[df["source"].isna() | (df["source"].astype(str).str.strip() == "")]
    if len(missing_source) > 0:
        warnings.append(f"{len(missing_source)} rows lack source attribution")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "counts": {
            "total": n_total,
            "legitimate": n_legit,
            "phishing": n_phish,
        },
        "category_counts": category_counts,
    }


def generate_holdout_template_csv(output_path: Union[str, Path]) -> Path:
    """Generate the blank/template holdout CSV file matching the approved schema and quotas."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    # Legitimate domain quota templates
    for cat, count in PROPOSED_LEGIT_DISTRIBUTION.items():
        for i in range(1, count + 1):
            rows.append({
                "domain": f"[insert-legit-{cat.split('/')[0].lower().replace(' ', '-')}-{i:02d}.in]",
                "url": "",
                "label": 0,
                "category": cat,
                "source": "State Gov Directory / Official Board",
                "source_page": "https://example.gov.in/directory",
                "verification_date": "2026-11-29",
                "verification_status": "Template",
                "notes": f"Quota slot for {cat}",
            })

    # Phishing domain quota templates
    for i in range(1, TARGET_PHISH_COUNT + 1):
        rows.append({
            "domain": f"[insert-phish-{i:02d}.xyz]",
            "url": "",
            "label": 1,
            "category": "Independent Phishing",
            "source": "External Incident / Cert-In Alert / PhishTank Independent",
            "source_page": "Offline feed",
            "verification_date": "2026-11-29",
            "verification_status": "Template",
            "notes": "Quota slot for independent phishing holdout",
        })

    df = pd.DataFrame(rows, columns=HOLDOUT_REQUIRED_COLUMNS)
    df.to_csv(out_file, index=False, encoding="utf-8")
    return out_file
