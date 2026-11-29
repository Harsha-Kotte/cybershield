# CyberShield Lite — Independent Holdout Evaluation Protocol

## 1. Overview
The independent holdout evaluation assesses model generalization on an out-of-distribution dataset collected separately from the primary Tranco and PhishTank training pipelines.

This prevents:
1. Synthetic over-performance caused by repeated templates in the primary datasets.
2. Training/test overlap.
3. Overfitting to specific top-level domains or registrar conventions.

---

## 2. Quota & Category Distribution

The target holdout sample consists of **100 independently verified legitimate domains** and **50 independent phishing domains**.

### Legitimate Domain Quotas (Total: 100)
| Category | Target Count | Verification Source Guideline |
| :--- | :---: | :--- |
| **Colleges & Polytechnics** | 25 | State Directorate of Technical Education, UGC / AICTE recognized lists |
| **Schools & Coaching** | 15 | State Education Boards (CBSE/ICSE/State Board affiliate portals) |
| **Clinics & Hospitals** | 15 | State Medical Councils, PMJAY empanelled hospital directories |
| **Small Businesses & Local Enterprises** | 20 | District Industrial Centres, MSME registries, verified local trade portals |
| **Government, Panchayat & Municipal** | 15 | District administration portals (`.gov.in`, `.nic.in`), municipal corporations |
| **NGOs & Charitable Trusts** | 10 | Darpan NGO portal (NITI Aayog), registered charity portals |

### Phishing Domain Quota (Total: 50)
| Category | Target Count | Verification Source Guideline |
| :--- | :---: | :--- |
| **Independent Phishing** | 50 | Verified reports from CERT-In advisories, verified abuse feeds |

### Suffix Diversity Targets
The legitimate set must represent genuine Indian web diversity, targeting:
- Academic & Research: `.ac.in`, `.edu.in`, `.res.in`
- Official Administration: `.gov.in`, `.nic.in`
- Organizations & Commerce: `.org.in`, `.co.in`, `.in`, `.com`, `.org`

---

## 3. Safe Verification Procedure

> **CRITICAL SAFETY DIRECTIVE:**
> **NEVER** visit, click, or resolve suspected phishing URLs in a web browser. Live interaction exposes testing environments to drive-by exploits, credential harvesting, or active tracking.

### Verification Protocol:
1. **Legitimate Domains:**
   - Locate the domain on an authentic directory (e.g., University affiliation list, National Portal of India).
   - Confirm the domain matches the entity's public record.
   - Record the exact directory URL in `source_page`.
   - Record the date of verification in `verification_date`.
   - Set `verification_status` to `Verified Legitimate`.

2. **Phishing Domains:**
   - Extract raw text URLs from incident reports or security bulletins.
   - Parse offline using `app.url_module.parse_url`.
   - Record the source entity in `source`.
   - Set `verification_status` to `Verified Phishing`.

---

## 4. Planned External Source: PhiUSIIL Phishing Dataset (UCI)

The **PhiUSIIL Phishing URL Dataset** (University of California Irvine ML Repository) is the designated external benchmark dataset.

### Ingestion Specifications:
- **Location:** When downloaded, place the raw CSV under `data/raw/` (e.g. `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv`).
- **Schema Requirements:**
  - Raw URL column: `URL` (or `url`)
  - Target label column: `label` (1 = phishing, 0 = legitimate)
- **Feature Extraction Rule:**
  - **Do NOT** use PhiUSIIL's 54 pre-computed feature columns.
  - Pass the raw URL through CyberShield Lite's own `app.url_module.domain_features` and `app.url_module.url_rules` to evaluate our specific model and rule heuristics.

---

## 5. File Formats & Git Boundaries
- **Template:** `data/holdout/holdout_template.csv` provides pre-allocated rows for the 150 items.
- **Privacy & Integrity:** In accordance with repository restrictions, raw unverified candidate datasets and private holdout CSVs must not be committed to Git.
