"""CyberShield Lite - URL Evaluation Library.

Provides modular evaluation routines, statistical metrics, confidence intervals,
domain skeleton grouping, chronological splitting, and ranking analyses for URL detection.
Preserves existing production modules without modification.
"""
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from app.url_module import (
    FEATURE_NAMES,
    SECOND_LEVEL,
    URL_ML_WEIGHT,
    URL_RULE_WEIGHT,
    domain_features,
    parse_url,
    url_rules,
)


# -------------------------------------------------------------------------
# 1. Domain Skeleton Grouping (P1)
# -------------------------------------------------------------------------
def domain_skeleton(domain: str) -> str:
    """Compute domain-name skeleton to group campaigns and prevent template leakage.

    Rules:
    - Extracts registered domain / base hostname without TLD/suffix.
    - Replaces all digit runs with '0'.
    - Collapses consecutive duplicate characters (e.g., 'ggoogle' -> 'gogle', '--' -> '-').
    - Removes punctuation edges.
    """
    if not domain or not isinstance(domain, str):
        return ""

    d = domain.lower().strip().rstrip(".")
    # Separate host if a full URL was accidentally passed
    if "://" in d:
        p = parse_url(d)
        d = p["registered"] if p else d

    labels = d.split(".")
    # Remove public second-level / TLD suffix
    if len(labels) >= 3 and labels[-2] in SECOND_LEVEL and len(labels[-1]) == 2:
        base = ".".join(labels[:-2])
    elif len(labels) >= 2:
        base = ".".join(labels[:-1])
    else:
        base = d

    # 1. Replace all digit runs with '0'
    s = re.sub(r"\d+", "0", base)
    # 2. Collapse consecutive duplicate characters (including hyphens and letters)
    s = re.sub(r"(.)\1+", r"\1", s)
    return s.strip("-.")


# -------------------------------------------------------------------------
# 2. Statistical Metrics & Confidence Intervals
# -------------------------------------------------------------------------
def wilson_score_interval(
    successes: int, total: int, confidence: float = 0.95
) -> Tuple[float, float]:
    """Calculate the Wilson score confidence interval for a binomial proportion.

    Used for reporting 95% confidence intervals on Precision, Recall, and FPR.
    """
    if total <= 0:
        return (0.0, 0.0)

    # Normal critical value for two-sided confidence interval
    # 95% -> z = 1.959963984540054
    if confidence == 0.95:
        z = 1.95996398454
    elif confidence == 0.99:
        z = 2.57582930355
    elif confidence == 0.90:
        z = 1.64485362695
    else:
        # Generic approximation
        z = math.sqrt(2.0) * 1.3859

    p_hat = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    centre = (p_hat + z2 / (2.0 * total)) / denom
    spread = z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total) / denom

    lower = max(0.0, centre - spread)
    upper = min(1.0, centre + spread)
    return (round(lower, 4), round(upper, 4))


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Calculate comprehensive evaluation metrics including confusion matrix and 95% CIs."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    # 95% Wilson Confidence Intervals
    prec_ci = wilson_score_interval(int(tp), int(tp + fp))
    rec_ci = wilson_score_interval(int(tp), int(tp + fn))
    fpr_ci = wilson_score_interval(int(fp), int(fp + tn))

    res: Dict[str, Any] = {
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f1), 4),
        "fpr": round(fpr, 4),
        "n": int(len(y_true)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "confidence_intervals_95": {
            "precision": list(prec_ci),
            "recall": list(rec_ci),
            "fpr": list(fpr_ci),
        },
    }

    if y_score is not None:
        y_score = np.asarray(y_score, dtype=float)
        # Check if both classes exist in y_true
        if len(np.unique(y_true)) > 1:
            res["roc_auc"] = round(float(roc_auc_score(y_true, y_score)), 4)
            res["pr_auc"] = round(float(average_precision_score(y_true, y_score)), 4)
        else:
            res["roc_auc"] = None
            res["pr_auc"] = None

    return res


def recall_at_fpr_thresholds(
    y_true: np.ndarray, y_score: np.ndarray, target_fprs: Tuple[float, ...] = (0.01, 0.02, 0.05)
) -> Dict[str, Dict[str, float]]:
    """Determine recall achievable at fixed False Positive Rate operating points (1%, 2%, 5%)."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)

    if len(np.unique(y_true)) < 2:
        return {f"{int(t*100)}%": {"recall": 0.0, "threshold": 1.0} for t in target_fprs}

    fprs, tprs, thresholds = roc_curve(y_true, y_score)
    out = {}
    for target in target_fprs:
        # Find indices where empirical FPR is <= target
        valid_idx = np.where(fprs <= target)[0]
        if len(valid_idx) > 0:
            best_idx = valid_idx[-1]
            out[f"{int(target * 100)}%"] = {
                "recall": round(float(tprs[best_idx]), 4),
                "threshold": round(float(thresholds[best_idx]), 4) if best_idx < len(thresholds) else 1.0,
                "achieved_fpr": round(float(fprs[best_idx]), 4),
            }
        else:
            out[f"{int(target * 100)}%"] = {"recall": 0.0, "threshold": 1.0, "achieved_fpr": 0.0}
    return out


def score_distribution_percentiles(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, Any]:
    """Compute score distributions and percentiles for legitimate and phishing classes."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)

    phish_scores = y_score[y_true == 1]
    legit_scores = y_score[y_true == 0]

    def _summary(arr):
        if len(arr) == 0:
            return {}
        return {
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr)), 4),
            "p25": round(float(np.percentile(arr, 25)), 4),
            "median": round(float(np.median(arr)), 4),
            "p75": round(float(np.percentile(arr, 75)), 4),
            "p90": round(float(np.percentile(arr, 90)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "p99": round(float(np.percentile(arr, 99)), 4),
        }

    return {
        "phishing": _summary(phish_scores),
        "legitimate": _summary(legit_scores),
    }


# -------------------------------------------------------------------------
# 3. Clean-Looking Phishing Domain Analysis
# -------------------------------------------------------------------------
def is_clean_looking_phishing(reg: str, is_ip: bool = False) -> bool:
    """Define clean-looking phishing domains:

    Criteria:
    - No hyphen in registered domain
    - No digit in registered domain
    - No domain-level heuristic rule hit (evaluated on bare domain 'https://' + reg)
    """
    if is_ip or not reg:
        return False
    if "-" in reg:
        return False
    if any(ch.isdigit() for ch in reg):
        return False
    p = parse_url("https://" + reg)
    if not p:
        return False
    rules = url_rules(p)
    return len(rules["hits"]) == 0


# -------------------------------------------------------------------------
# 4. Per-Rule Activation Analysis
# -------------------------------------------------------------------------
def evaluate_rule_activations(
    urls: List[str], labels: List[int]
) -> List[Dict[str, Any]]:
    """Measure the exact trigger rate of each heuristic rule on legitimate vs phishing samples."""
    RULE_DEFINITIONS = [
        ("has_userinfo", "Contains '@' userinfo redirect", 0.35),
        ("is_ip", "Raw IP address host", 0.30),
        ("punycode", "Look-alike punycode (xn--)", 0.20),
        ("shortener", "Shortened link (bit.ly, etc.)", 0.20),
        ("suspicious_tld", "Suspicious TLD (.xyz, .top, etc.)", 0.15),
        ("http_scheme", "Unencrypted HTTP scheme", 0.10),
        ("hyphen_stuffed", "Domain with 3+ hyphens", 0.15),
        ("many_subdomains", "3+ subdomains", 0.15),
        ("long_url", "URL length > 75 characters", 0.10),
        ("redirect_in_path", "Embedded redirect URL in path/query", 0.15),
        ("brand_imitation", "Imitates recognized brand (SBI, HDFC, Google, etc.)", 0.45),
        ("suspicious_keywords", "Login/KYC/verify keywords", 0.20),
    ]

    total_phish = sum(1 for y in labels if y == 1)
    total_legit = sum(1 for y in labels if y == 0)

    stats = {
        desc: {"phish_hits": 0, "legit_hits": 0, "weight": w, "key": key}
        for key, desc, w in RULE_DEFINITIONS
    }

    for u, y in zip(urls, labels):
        p = parse_url(u)
        if not p:
            continue
        hits = url_rules(p)["hits"]
        hit_reasons = " ".join(h["reason"] for h in hits).lower()

        # Map to specific rule definitions
        if p["has_userinfo"]:
            stats["Contains '@' userinfo redirect"]["phish_hits" if y == 1 else "legit_hits"] += 1
        if p["is_ip"]:
            stats["Raw IP address host"]["phish_hits" if y == 1 else "legit_hits"] += 1
        if "xn--" in p["host"]:
            stats["Look-alike punycode (xn--)"]["phish_hits" if y == 1 else "legit_hits"] += 1
        if p["registered"] in {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "cutt.ly", "rb.gy", "shorturl.at", "ow.ly", "tiny.cc", "t.ly", "buff.ly"}:
            stats["Shortened link (bit.ly, etc.)"]["phish_hits" if y == 1 else "legit_hits"] += 1
        if "domain ending" in hit_reasons:
            stats["Suspicious TLD (.xyz, .top, etc.)"]["phish_hits" if y == 1 else "legit_hits"] += 1
        if p["scheme"] == "http":
            stats["Unencrypted HTTP scheme"]["phish_hits" if y == 1 else "legit_hits"] += 1
        if p["registered"].replace("xn--", "").count("-") >= 3:
            stats["Domain with 3+ hyphens"]["phish_hits" if y == 1 else "legit_hits"] += 1
        if len(p["host"].split(".")) - len(p["registered"].split(".")) >= 3:
            stats["3+ subdomains"]["phish_hits" if y == 1 else "legit_hits"] += 1
        if p["length"] > 75:
            stats["URL length > 75 characters"]["phish_hits" if y == 1 else "legit_hits"] += 1
        if "redirect" in hit_reasons or "another web address inside" in hit_reasons:
            stats["Embedded redirect URL in path/query"]["phish_hits" if y == 1 else "legit_hits"] += 1
        if "looks like" in hit_reasons:
            stats["Imitates recognized brand (SBI, HDFC, Google, etc.)"]["phish_hits" if y == 1 else "legit_hits"] += 1
        if "words like login" in hit_reasons:
            stats["Login/KYC/verify keywords"]["phish_hits" if y == 1 else "legit_hits"] += 1

    report = []
    for desc, d in stats.items():
        phish_rate = d["phish_hits"] / total_phish if total_phish > 0 else 0.0
        legit_rate = d["legit_hits"] / total_legit if total_legit > 0 else 0.0
        report.append({
            "rule": desc,
            "weight": d["weight"],
            "phishing_hits": d["phish_hits"],
            "phishing_rate": round(phish_rate, 4),
            "legitimate_hits": d["legit_hits"],
            "legitimate_rate": round(legit_rate, 4),
        })

    report.sort(key=lambda x: -x["phishing_rate"])
    return report


# -------------------------------------------------------------------------
# 5. Tranco Legitimate-Domain Rank Buckets (Section 4)
# -------------------------------------------------------------------------
def sample_tranco_rank_buckets(
    tranco_series: pd.Series,
    exclude_domains: set,
    sample_size_per_bucket: int = 1000,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Sample approximately 1,000 legitimate domains from each Tranco rank bucket:

    - 1–1,000 (Global Top)
    - 1,001–10,000 (Very Popular)
    - 10,001–100,000 (Mid-tier Popular)
    - 100,001–1,000,000 (Long-tail)
    """
    rng = np.random.default_rng(seed)
    buckets = {
        "1-1,000 (Top popular)": (0, 1000),
        "1,001-10,000 (Very popular)": (1000, 10000),
        "10,001-100,000 (Mid-tier)": (10000, 100000),
        "100,001-1,000,000 (Long-tail)": (100000, min(1000000, len(tranco_series))),
    }

    out = {}
    for name, (start, end) in buckets.items():
        slice_domains = tranco_series.iloc[start:end]
        valid_domains = []
        for d in slice_domains:
            p = parse_url(d)
            if p and p["registered"] not in exclude_domains:
                valid_domains.append(p["registered"])

        # Deduplicate while preserving order
        unique_valid = list(dict.fromkeys(valid_domains))
        n_sample = min(len(unique_valid), sample_size_per_bucket)
        perm = rng.permutation(len(unique_valid))[:n_sample]
        out[name] = [unique_valid[i] for i in perm]

    return out


# -------------------------------------------------------------------------
# 6. Suffix & TLD Slicing
# -------------------------------------------------------------------------
def evaluate_tld_slices(
    test_df: pd.DataFrame,
    y_pred: np.ndarray,
    min_samples: int = 25,
) -> List[Dict[str, Any]]:
    """Evaluate performance across major TLD / suffix groups."""
    tlds = []
    for r in test_df["reg"]:
        parts = r.split(".")
        if len(parts) >= 3 and parts[-2] in SECOND_LEVEL and len(parts[-1]) == 2:
            tlds.append("." + ".".join(parts[-2:]))
        elif len(parts) >= 2:
            tlds.append("." + parts[-1])
        else:
            tlds.append(".other")

    df_tld = test_df.copy()
    df_tld["tld"] = tlds
    df_tld["pred"] = y_pred

    slices = []
    for tld, group in df_tld.groupby("tld"):
        if len(group) >= min_samples:
            m = calculate_metrics(group["label"].values, group["pred"].values)
            m["tld"] = tld
            m["n_phish"] = int((group["label"] == 1).sum())
            m["n_legit"] = int((group["label"] == 0).sum())
            slices.append(m)

    slices.sort(key=lambda x: -x["n"])
    return slices


# -------------------------------------------------------------------------
# 7. Phishing Target Brand Slicing
# -------------------------------------------------------------------------
def evaluate_brand_slices(
    phish_df: pd.DataFrame,
    preds: np.ndarray,
    min_samples: int = 30,
) -> List[Dict[str, Any]]:
    """Evaluate recall for major phishing target brands with >= min_samples rows.

    `preds` must be aligned with the ROWS of `phish_df` (same order, same length).
    Positions are used for indexing `preds`; the original DataFrame index labels are not.
    """
    if "target" not in phish_df.columns:
        return []

    preds = np.asarray(preds)
    if len(preds) != len(phish_df):
        raise ValueError(f"preds length {len(preds)} does not match phishing rows {len(phish_df)}")

    # Replace arbitrary index labels with 0..n-1 so group.index holds POSITIONS into preds.
    phish_df = phish_df.reset_index(drop=True)

    results = []
    for target, group in phish_df.groupby("target"):
        target = str(target)
        if target.lower() in ("other", "unknown") or len(group) < min_samples:
            continue
        target_preds = preds[group.index.to_numpy()]
        detected = int((target_preds == 1).sum())
        results.append({
            "brand": target,
            "sample_size": int(len(group)),
            "detected": detected,
            "recall": round(detected / len(group), 4),
        })

    results.sort(key=lambda x: -x["sample_size"])
    return results