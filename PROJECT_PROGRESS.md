# CyberShield Lite — Project Progress

**Project:** CyberShield Lite  
**Status:** Working Prototype Complete  
**Version:** 1.0  
**Last Updated:** 30 November 2026

---

## 1. Project Overview

CyberShield Lite is a lightweight cybersecurity awareness and phishing detection platform designed to help users identify suspicious messages and URLs and understand common online scams.

The project focuses on three major threats:

1. Phishing and fraudulent messages.
2. Digital arrest scams and social engineering.
3. Malicious applications and unsafe APK installations.

The platform combines rule-based detection, machine learning, and a hybrid risk assessment engine to provide understandable risk scores, explanations, and safety recommendations.

**Important scope note:** The current prototype provides awareness and prevention guidance for malicious applications. It does not perform automated APK scanning.

---

## 2. Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Message detection | TF-IDF, Logistic Regression |
| URL detection | Random Forest |
| Risk assessment | Hybrid rule-based scoring |
| Data processing | Pandas, NumPy |
| Model persistence | Joblib |
| Testing | Pytest |
| Message dataset | UCI SMS Spam Collection + custom pilot examples |
| URL datasets | PhishTank and Tranco |

---

## 3. Implemented Modules

### 3.1 Message Detection Module

**Status: Complete and locally tested**

Implemented in:
- `app/message_module.py`
- `scripts/make_scam_dataset.py`
- `scripts/train_message.py`
- `tests/test_message_module.py`

Features:
- Rule-based suspicious-message detection.
- TF-IDF feature extraction using word and character features.
- Logistic Regression classification.
- Detection patterns for OTP theft, credential requests, account suspension threats, and common scam messages.
- Explanation of suspicious patterns detected.

The training data combines the UCI SMS Spam Collection with a small set of manually written scam examples.

The manually written examples are intended as supplementary pilot data, not as a large independently validated dataset.

### 3.2 URL Detection Module

**Status: Complete and locally tested**

Implemented in:
- `app/url_module.py`
- `scripts/train_url.py`
- `tests/test_url_module.py`

Features:
- Random Forest classification.
- Approximately 10 handcrafted domain features.
- Detection of suspicious domain structures and URL patterns.
- Full-URL rule-based checks.
- Detection of suspicious TLDs, IP-based hosts, punycode, URL shorteners, suspicious keywords, and possible brand impersonation.

**Important design decision:**

The machine learning model uses registered-domain features rather than the complete URL. This reduces the risk of learning misleading shortcuts from URL paths.

Rule-based detection examines the full URL.

Training data:
- Tranco popular domains for legitimate examples.
- PhishTank verified phishing URLs for phishing examples.

The training pipeline samples legitimate domains, removes overlapping phishing domains, and uses a stratified train/test split.

### 3.3 Hybrid Risk Assessment Engine

**Status: Complete and tested**

Implemented in:
- `app/risk_engine.py`

The hybrid engine combines message and URL risk scores.

For combined analysis:

`weighted_score = 0.5 × message_score + 0.5 × url_score`

`final_score = max(weighted_score, message_score, url_score) × 100`

For single-input analysis, the available module's score is used directly.

Risk categories:

| Score | Category |
|---|---|
| 0–39.9 | Low |
| 40–69.9 | Medium |
| 70–100 | High |

The engine also provides:
- Explanations of detected risks.
- Plain-language recommendations.
- Individual message and URL analysis results.

The final score is a heuristic risk indicator, not a calibrated probability that an input is malicious.

### 3.4 FastAPI Backend

**Status: Complete and tested**

Implemented in:
- `app/main.py`

Available endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /` | Serves the frontend |
| `GET /health` | Health check |
| `POST /analyze/message` | Message analysis |
| `POST /analyze/url` | URL analysis |
| `POST /analyze` | Combined risk analysis |

The API validates inputs and returns structured analysis results.

### 3.5 Frontend

**Status: Complete**

Implemented in:
- `app/static/index.html`

Features:
- Responsive dark-themed interface.
- Message, URL, and combined analysis modes.
- Sample inputs for demonstration.
- Character counter and input validation.
- Animated risk score indicator.
- Risk category display.
- Detection reasons and recommendations.
- Loading, error, and reset states.
- Cybersecurity awareness section.

The frontend communicates with the FastAPI backend.

### 3.6 Cybersecurity Awareness Section

**Status: Complete**

The awareness section covers:

- Digital arrest scams.
- Phishing and smishing.
- Malicious APKs and unsafe app installations.
- OTP, UPI, and banking fraud.
- Reporting cybercrime in India.

It includes:
- Common scam techniques.
- Warning signs.
- Prevention steps.
- Recommended actions for victims.
- Indian cybercrime reporting channels, including **1930** and **cybercrime.gov.in**.

The content clarifies that legitimate remote-support applications can be misused by scammers and that CyberShield Lite does not scan APK binaries.

---

## 4. URL Model Evaluation

**Status: Evaluation framework implemented and executed**

Evaluation files:
- `scripts/evaluate_url.py`
- `scripts/url_eval_lib.py`
- `scripts/holdout_tools.py`
- `tests/test_url_eval_lib.py`
- `tests/test_holdout_tools.py`

Generated reports:
- `reports/url_eval.json`
- `reports/url_eval.md`

### 4.1 Baseline Evaluation

The baseline experiment was reproduced successfully.

Dataset:
- 4,628 phishing domains.
- 4,628 legitimate domains.
- 9,256 total domains.
- 1,852 test samples.

| Model | Precision | Recall | F1-score | FPR |
|---|---:|---:|---:|---:|
| ML-only | 0.728 | 0.596 | 0.656 | 0.223 |
| Rules-only (domain-only) | 0.667 | 0.002 | 0.004 | 0.001 |
| Combined (domain-only) | 0.910 | 0.351 | 0.507 | 0.035 |
| Rules-only (full URL) | 0.955 | 0.023 | 0.044 | 0.001 |

**Evaluation note:** The full-URL rules-only result is biased and is not directly comparable with the domain-only results. The legitimate Tranco samples contain bare domains, while the PhishTank samples contain full URLs.

The combined model achieved higher precision and lower false-positive rate than the ML-only model on this test set, but its recall was lower.

The reported 0.910 precision must not be described as 91% accuracy.

### 4.2 Grouped Evaluation

A five-fold grouped evaluation was implemented using URL skeleton groups to reduce the risk of related URL patterns appearing across training and validation data.

Results varied across folds:

- ML-only F1-score: approximately 0.629–0.651.
- Combined F1-score: approximately 0.459–0.518.

This provides an additional evaluation protocol beyond the original random split.

### 4.3 Chronological Evaluation

A time-ordered phishing evaluation was also executed.

- Training phishing samples: 3,702.
- Training date range: 12 March 2017 – 16 November 2026.
- Testing phishing samples: 926.
- Testing date range: 16 November 2026 – 28 November 2026.

Combined model results:

| Metric | Result |
|---|---:|
| Precision | 0.9508 |
| Recall | 0.5421 |
| F1-score | 0.6905 |

This is a separate evaluation protocol and should not be directly compared with the baseline or grouped results without accounting for differences in dataset construction and sampling.

### 4.4 Legitimate-Domain Evaluation

Additional legitimate domains were evaluated across Tranco rank buckets.

| Tranco rank bucket | Sample count | Combined FPR |
|---|---:|---:|
| 1–1,000 | 997 | 0.015 |
| 1,001–10,000 | 1,000 | 0.019 |
| 10,001–100,000 | 1,000 | 0.025 |
| 100,001–1,000,000 | 1,000 | 0.022 |

### 4.5 Important Evaluation Finding

The clean-looking phishing analysis identified 444 out of 926 phishing test samples as clean-looking domains.

For this subset:
- ML-only recall: 0.2815.
- Combined recall: 0.0315.

This highlights an important limitation: the current conservative hybrid scoring strategy can miss phishing domains that do not exhibit obvious suspicious characteristics.

This limitation is documented rather than hidden or corrected by changing the evaluation results.

---

## 5. Automated Testing

**Status: Complete**

The project includes unit tests and API integration tests for:

- Message detection.
- URL detection.
- Hybrid risk scoring.
- API endpoints.
- URL evaluation utilities.
- Holdout dataset validation utilities.

Latest full test result:

**76 tests passed, 1 warning.**

The warning relates to a Starlette/httpx test-client deprecation notice and does not represent a failing test.

---

## 6. Project Structure

```text
cybershield/
│
├── app/
│   ├── main.py
│   ├── message_module.py
│   ├── url_module.py
│   ├── risk_engine.py
│   └── static/
│       └── index.html
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── holdout/
│
├── models/
│   ├── message_model.joblib
│   ├── url_model.joblib
│   └── url_metrics.json
│
├── scripts/
│   ├── __init__.py
│   ├── make_scam_dataset.py
│   ├── train_message.py
│   ├── train_url.py
│   ├── evaluate_url.py
│   ├── url_eval_lib.py
│   └── holdout_tools.py
│
├── reports/
│   ├── url_eval.json
│   └── url_eval.md
│
├── tests/
│   ├── test_api.py
│   ├── test_message_module.py
│   ├── test_url_module.py
│   ├── test_risk_engine.py
│   ├── test_url_eval_lib.py
│   └── test_holdout_tools.py
│
├── requirements.txt
├── .gitignore
└── PROJECT_PROGRESS.md
```

---

## 7. Known Limitations

1. The URL dataset is balanced for the baseline experiment and does not represent real-world phishing prevalence.
2. Evaluation on random splits does not establish performance on completely unseen future phishing campaigns.
3. PhishTank data may contain related or near-duplicate phishing campaigns.
4. The URL model relies on domain-level features and may miss phishing hosted on compromised or shared legitimate domains.
5. The rule-based system may produce false positives and false negatives.
6. The current brand-impersonation checks use a limited set of brand patterns.
7. Message classification is limited by the size and language coverage of the training data.
8. The hybrid score is heuristic and is not a calibrated probability.
9. The current prototype does not automatically scan APK files.
10. No independent, user-collected external holdout benchmark has been completed.

---

## 8. Security and Data Handling

- Raw training datasets are excluded from Git.
- Private holdout data is excluded from Git.
- Row-level evaluation predictions are excluded from Git.
- Model artifacts and evaluation summaries are maintained separately from raw datasets.
- User-submitted URLs are analyzed as input strings; the application does not automatically visit or execute them.

---

## 9. Pending Work

The following tasks are optional future improvements and are not required for the current working prototype:

- Collect and evaluate an independent external URL holdout dataset.
- Improve detection of clean-looking phishing domains.
- Calibrate risk scores using a separate validation procedure.
- Expand message examples across additional languages.
- Add automated APK analysis in a future version.
- Add further performance and deployment safeguards.

No independent holdout results or APK scanning capabilities are claimed in Version 1.0.

---

## 10. Final Project Status

| Area | Status |
|---|---|
| Backend implementation | Complete |
| Message detection | Complete |
| URL detection | Complete |
| Hybrid risk engine | Complete |
| Frontend | Complete |
| Awareness section | Complete |
| URL evaluation framework | Complete |
| Evaluation reports | Generated |
| Automated tests | 76 passed |
| GitHub synchronization | Clean working tree confirmed |
| Independent external holdout | Pending |
| Production deployment | Not included in current scope |

**Conclusion:** CyberShield Lite Version 1.0 has a functioning end-to-end prototype with message detection, URL detection, hybrid risk assessment, a web interface, cybersecurity awareness content, automated tests, and documented URL evaluation experiments.

The project is ready for final demonstration and documentation review. Further improvements can be considered as future work rather than prerequisites for completing the current prototype.
