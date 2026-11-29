import numpy as np
import pandas as pd
import pytest

from scripts.url_eval_lib import (
    calculate_metrics,
    domain_skeleton,
    evaluate_rule_activations,
    is_clean_looking_phishing,
    recall_at_fpr_thresholds,
    sample_tranco_rank_buckets,
    score_distribution_percentiles,
    wilson_score_interval,
)


def test_domain_skeleton_collapses_digits_and_repeats():
    assert domain_skeleton("sbi-kyc-update482.xyz") == "sbi-kyc-update0"
    assert domain_skeleton("sbi-kyc-update999.top") == "sbi-kyc-update0"
    # Same skeleton across different campaign numbers and TLDs
    assert domain_skeleton("sbi-kyc-update482.xyz") == domain_skeleton("sbi-kyc-update999.top")

    # Character collapse
    assert domain_skeleton("ggoogle.com") == "gogle"
    assert domain_skeleton("paypal--login---verify.com") == "paypal-login-verify"
    assert domain_skeleton("googlee.co.in") == "gogle"


def test_wilson_score_interval_properties():
    # Zero total returns (0, 0)
    assert wilson_score_interval(0, 0) == (0.0, 0.0)

    # 10 successes out of 100
    low, high = wilson_score_interval(10, 100, confidence=0.95)
    assert 0.0 < low < 0.10 < high < 1.0
    assert low < high

    # 100% successes
    low_1, high_1 = wilson_score_interval(50, 50, confidence=0.95)
    assert high_1 == 1.0
    assert low_1 > 0.90


def test_calculate_metrics_correctness():
    y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    y_pred = np.array([1, 1, 0, 1, 0, 0, 0, 0])
    y_score = np.array([0.9, 0.8, 0.4, 0.6, 0.1, 0.2, 0.3, 0.05])

    res = calculate_metrics(y_true, y_pred, y_score)
    # TP=2, FP=1, TN=4, FN=1
    assert res["tp"] == 2
    assert res["fp"] == 1
    assert res["tn"] == 4
    assert res["fn"] == 1
    assert res["precision"] == pytest.approx(2 / 3, abs=1e-3)
    assert res["recall"] == pytest.approx(2 / 3, abs=1e-3)
    assert res["fpr"] == pytest.approx(1 / 5, abs=1e-3)
    assert res["roc_auc"] is not None
    assert res["pr_auc"] is not None
    assert "confidence_intervals_95" in res


def test_recall_at_fpr_monotonicity():
    y_true = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    y_score = np.array([0.95, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10])

    res = recall_at_fpr_thresholds(y_true, y_score, target_fprs=(0.01, 0.02, 0.05))
    assert res["1%"]["recall"] <= res["2%"]["recall"] <= res["5%"]["recall"]


def test_score_distribution_percentiles():
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_score = np.array([0.8, 0.85, 0.9, 0.1, 0.15, 0.2])

    dist = score_distribution_percentiles(y_true, y_score)
    assert dist["phishing"]["median"] == pytest.approx(0.85)
    assert dist["legitimate"]["median"] == pytest.approx(0.15)


def test_is_clean_looking_phishing_definition():
    # Contains hyphen -> False
    assert is_clean_looking_phishing("paypal-update.xyz", False) is False

    # Contains digits -> False
    assert is_clean_looking_phishing("account482.com", False) is False

    # Raw IP -> False
    assert is_clean_looking_phishing("192.168.1.1", True) is False

    # Brand heuristic hit -> False (e.g. sbi in registered domain)
    assert is_clean_looking_phishing("sbilogin.com", False) is False

    # Normal domain without digits, hyphens or heuristic hits -> True
    assert is_clean_looking_phishing("randombenignlookingword.com", False) is True


def test_sample_tranco_rank_buckets():
    tranco_mock = pd.Series([f"domain{i}.com" for i in range(200000)])
    exclude = {"domain5.com", "domain1500.com"}

    samples = sample_tranco_rank_buckets(tranco_mock, exclude_domains=exclude, sample_size_per_bucket=10, seed=42)
    assert len(samples) == 4
    for b_name, domain_list in samples.items():
        assert len(domain_list) == 10
        assert not any(d in exclude for d in domain_list)

def test_brand_slices_handle_non_positional_index_labels():
    import numpy as np
    import pandas as pd
    from scripts.url_eval_lib import evaluate_brand_slices

    # Index labels deliberately far outside 0..n-1, like test_df after a split.
    phish_df = pd.DataFrame(
        {"target": ["PayPal", "PayPal", "PayPal", "Amazon", "Amazon", "Other"]},
        index=[1757, 1758, 1759, 4000, 4001, 4002],
    )
    preds = np.array([1, 0, 1, 1, 1, 0])  # aligned by ROW POSITION with phish_df

    res = evaluate_brand_slices(phish_df, preds, min_samples=3)
    by_brand = {r["brand"]: r for r in res}

    assert set(by_brand) == {"PayPal"}          # Amazon has only 2 rows, Other is excluded
    assert by_brand["PayPal"]["sample_size"] == 3
    assert by_brand["PayPal"]["detected"] == 2
    assert by_brand["PayPal"]["recall"] == 0.6667