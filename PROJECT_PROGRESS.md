# PROJECT_PROGRESS.md: CyberShield Lite
Last updated: 2026-11-29 | Course: VTU 1BCP308 Community Project, problem statement 19

## Goal
Explainable scam/phishing detector (message + URL), hybrid risk score 0-100, awareness guidance.
Fixed 24-hour scope. Do NOT add features outside the scope below.

## Fixed scope (CyberShield Lite)
- FastAPI backend + single HTML page, scikit-learn only, no database (nothing stored).
- Message module: rules + TF-IDF (word + char n-grams) + Logistic Regression. Data: UCI SMS Spam +
  self-written scam set (English/Hinglish/Kannada).
- URL module: ~10 handcrafted features + Random Forest + rule heuristics (NOT STARTED).
- Hybrid risk engine: weighted combination, 0-100 score, category, reasons, actions (NOT STARTED).
- Explanations: rule hits + logistic regression word contributions (no SHAP/LIME).
- Awareness page: scam scripts, what to do, 1930 helpline, cybercrime.gov.in (NOT STARTED).
- Evaluation: precision/recall/F1/FPR for rules-only vs ML-only vs hybrid.
- OUT OF SCOPE: APK analysis, XLM-RoBERTa, React, PostgreSQL, accounts, SHAP/LIME, calibration.

## Assumptions (unconfirmed)
Solo developer, ~24h, demo + report needed. Deadline/team size never confirmed.

## Current phase
Phase 2: message module. Pre-handoff review DONE. Awaiting user's local test results.
DO NOT start the URL module until the user confirms local message-module tests pass.

## Completed modules (verified)
- Phase 1 skeleton (user confirmed /health works, datasets downloaded).

## Implemented, NOT yet verified on user's machine
Message module (6 files, reviewed). Claude-sandbox checks only: rules/tokenizer/analyze logic, UCI-style
loader on a MOCK file (BOM, CRLF, malformed lines), save/load round trip in a fresh process,
missing-model-not-cached, 16/16 tests via a pytest STAND-IN (1 skipped). NOT verified: real UCI data,
real pytest, FastAPI endpoint (tests/test_api.py never executed).

## Files (all in cybershield/)
app/__init__.py (empty), app/message_module.py, app/main.py (GET /health, POST /analyze/message),
scripts/make_scam_dataset.py (83 rows: 47 scam / 36 legit), scripts/train_message.py,
tests/test_message_module.py (17 tests), tests/test_api.py (3 tests), requirements.txt (unchanged).

## Review fixes applied (2026-11-29)
Missing model no longer cached; link rule now matches raw URLs; "crypto" and bare "prize" narrowed;
UCI loader tolerates BOM/CRLF/malformed lines and .txt names, prints row counts; blank text scores 0;
explanation stop-words filtered; earlier: negation-aware OTP rule, weak urgency words removed.

## Key decisions
- Word TF-IDF features FIRST in the FeatureUnion (explanations depend on it).
- message_score = 0.6*ml_prob + 0.4*rule_score (0-1 scale, uncalibrated); risk engine will scale to 0-100.
- Thresholds fixed in advance: rules >= 0.40, ML/combined >= 0.50. Split 80/20 stratified by source+label, seed 42,
  exact duplicates removed before splitting.
- No database; nothing stored. Run everything from the project root; use `python -m pytest`.

## Datasets
UCI SMS Spam Collection, Tranco, PhishTank in data/raw (user-downloaded). Custom set from script.
URL data preprocessing: not started (need filenames + first 3 lines of PhishTank and Tranco files).

## Dependencies
requirements.txt: fastapi, uvicorn[standard], scikit-learn, pandas, numpy, joblib, pytest, httpx
Python 3.10-3.12 recommended. Windows: PowerShell may need Set-ExecutionPolicy -Scope Process RemoteSigned.
Do not edit scam_messages.csv in Excel (Kannada corruption); regenerate via script instead.

## Known limitations (for report)
Small pilot dataset (~17 custom test rows); rules written while viewing custom data (optimistic custom
results); translated scenarios leak across split; UCI results inflated by template repetition and UCI spam
is promo spam not phishing; Kannada/Hinglish examples need native-speaker review; borderline legit
messages (0.30-0.35): "you have won the debate", fee reminder with link, "card blocked as requested";
no calibration, no cross-validation; no auth/rate limiting on API.

## Test results
Sandbox only (see above). User-machine results: none yet.

## Errors / unresolved
None reported.

## Exact next task
User runs checklist: make_scam_dataset.py -> train_message.py -> python -m pytest -v (target 20 passed)
-> uvicorn + /docs manual check, then pastes training table, pytest summary, errors, and the first 3 lines +
filenames of PhishTank and Tranco files. Only after user confirms: build URL module.