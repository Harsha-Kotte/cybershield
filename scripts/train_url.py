"""Train and evaluate the CyberShield Lite URL classifier.

Run from the project root:  python scripts/train_url.py
Inputs : a Tranco list (rank,domain CSV, e.g. top-1m.csv) and a PhishTank list (verified_online .csv/.json)
         anywhere under data/raw/
Outputs: models/url_model.joblib, models/url_metrics.json
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.url_module import (FEATURE_NAMES, URL_ML_WEIGHT, URL_RULE_WEIGHT, analyze_url,  # noqa: E402
                            domain_features, parse_url, url_rules)

RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models"
SEED = 42
MAX_PER_CLASS = 20000      # keep the classes balanced and training fast
POPULAR_TOP_N = 100000     # phishing hosted on domains this popular cannot be learned at domain level


def list_candidates(*keywords, suffixes):
    out = []
    for p in sorted(RAW.rglob("*")):
        n = p.name.lower()
        if p.is_file() and any(k in n for k in keywords) and any(n.endswith(s) for s in suffixes):
            out.append(p)
    return out


def find_file(label, keywords, suffixes):
    found = list_candidates(*keywords, suffixes=suffixes)
    if not found:
        present = [str(p.relative_to(RAW)) for p in sorted(RAW.rglob("*")) if p.is_file()]
        raise FileNotFoundError(f"No {label} file found under data/raw. Files present: {present}")
    print(f"{label} file: {found[0].relative_to(RAW)}" + (f"  (ignoring {len(found) - 1} other candidate(s))" if len(found) > 1 else ""))
    return found[0]


def load_tranco() -> pd.Series:
    path = find_file("Tranco", ["tranco", "top-1m"], [".csv", ".csv.gz", ".csv.bz2", ".txt"])
    df = pd.read_csv(path, header=None, dtype=str, on_bad_lines="skip")
    # rank,domain  (or domain only). Drop a header row if present.
    col = df.iloc[:, 1] if df.shape[1] >= 2 else df.iloc[:, 0]
    col = col.dropna().astype(str).str.strip().str.lower()
    col = col[~col.isin(["domain", "hostname"])]
    print(f"Tranco: {len(col)} domains (first: {col.iloc[0]!r})")
    return col.reset_index(drop=True)


def load_phishtank() -> pd.Series:
    path = find_file("PhishTank", ["verified_online", "online-valid", "online_valid", "phishtank", "phish"], [".csv", ".json", ".csv.bz2", ".json.bz2"])
    if ".json" in path.name.lower():
        df = pd.read_json(path)
    else:
        df = pd.read_csv(path, dtype=str, on_bad_lines="skip")
    cols = {c.lower(): c for c in df.columns}
    if "url" not in cols:
        raise ValueError(f"PhishTank file has no 'url' column. Columns found: {list(df.columns)}")
    urls = df[cols["url"]].dropna().astype(str)
    print(f"PhishTank: {len(urls)} URLs (first: {urls.iloc[0][:80]!r})")
    return urls.reset_index(drop=True)


def metrics(y_true, y_pred) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
            "fpr": round(fp / (fp + tn) if (fp + tn) else 0.0, 4), "n": int(len(y_true)),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}


def main():
    tranco = load_tranco()
    phish_urls = load_phishtank()

    # ---- phishing rows: one row per registered domain
    phish_rows, unparseable = {}, 0
    for u in phish_urls:
        p = parse_url(u)
        if p is None:
            unparseable += 1
            continue
        phish_rows.setdefault(p["registered"], (p, u))
    # ---- phishing hosted on very popular domains (sites.google.com, etc.) is invisible to a domain-level model
    popular = set()
    for d in tranco.iloc[:POPULAR_TOP_N]:
        p = parse_url(d)
        if p:
            popular.add(p["registered"])
    removed = [r for r in phish_rows if r in popular]
    for r in removed:
        del phish_rows[r]
    print(f"Phishing: {len(phish_rows)} unique domains kept; {unparseable} unparseable URLs dropped; "
          f"{len(removed)} domains removed because they are also popular legit domains "
          f"(shared hosting / compromised big sites: NOT detectable by the domain model)")

    n_each = min(len(phish_rows), MAX_PER_CLASS)
    rng = np.random.default_rng(SEED)
    phish_keys = list(phish_rows)
    phish_keys = [phish_keys[i] for i in rng.permutation(len(phish_keys))[:n_each]]

    # ---- legit rows: random sample over the WHOLE list (not only the head) to include lesser-known domains
    benign_rows = {}
    for d in tranco.iloc[rng.permutation(len(tranco))]:
        p = parse_url(d)
        if p and p["registered"] not in benign_rows and p["registered"] not in phish_rows:
            benign_rows[p["registered"]] = p
        if len(benign_rows) >= n_each:
            break

    rows = []
    for reg in phish_keys:
        p, u = phish_rows[reg]
        rows.append((reg, 1, p["is_ip"], u))
    for reg, p in benign_rows.items():
        rows.append((reg, 0, p["is_ip"], "https://" + reg))
    df = pd.DataFrame(rows, columns=["reg", "label", "is_ip", "full_url"])
    print(f"Dataset: {len(df)} domains ({int(df['label'].sum())} phishing / {int((df['label'] == 0).sum())} legit)")

    train, test = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
    X_train = [domain_features(r, ip) for r, ip in zip(train["reg"], train["is_ip"])]
    X_test = [domain_features(r, ip) for r, ip in zip(test["reg"], test["is_ip"])]

    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=SEED)
    model.fit(X_train, train["label"])
    ml_prob = model.predict_proba(X_test)[:, list(model.classes_).index(1)]

    def rule_score(url):
        p = parse_url(url)
        return url_rules(p)["score"] if p else 0.0

    # Fair comparison: rules see the same information as the ML model (the bare domain only).
    rules_domain = np.array([rule_score("https://" + r) for r in test["reg"]])
    # Biased comparison: legit rows are bare domains, phishing rows are full URLs with paths.
    rules_full = np.array([rule_score(u) for u in test["full_url"]])
    systems = {
        "ml_only (prob>=0.50)": (ml_prob >= 0.50).astype(int),
        "rules_only, domain only (>=0.40)": (rules_domain >= 0.40).astype(int),
        "combined, domain only (0.6ml+0.4rules>=0.50)": ((URL_ML_WEIGHT * ml_prob + URL_RULE_WEIGHT * rules_domain) >= 0.50).astype(int),
        "rules_only, FULL URL (BIASED: see note)": (rules_full >= 0.40).astype(int),
    }
    y = test["label"].values
    print(f"\n=== Test set (n={len(test)}) ===")
    print(f"{'system':46s} {'prec':>6s} {'rec':>6s} {'f1':>6s} {'fpr':>6s}")
    results = {"train_size": int(len(train)), "test_size": int(len(test)), "systems": {}}
    for name, pred in systems.items():
        m = metrics(y, pred)
        results["systems"][name] = m
        print(f"{name:46s} {m['precision']:6.3f} {m['recall']:6.3f} {m['f1']:6.3f} {m['fpr']:6.3f}")
    print("NOTE: the FULL URL row is biased because legit test rows have no path/query while phishing rows do.")

    print("\nFeature importances:")
    for n, imp in sorted(zip(FEATURE_NAMES, model.feature_importances_), key=lambda x: -x[1]):
        print(f"  {n:16s} {imp:.3f}")

    MODELS.mkdir(exist_ok=True)
    joblib.dump({"model": model, "feature_names": FEATURE_NAMES, "sklearn_version": sklearn.__version__},
                MODELS / "url_model.joblib")
    results["phishing_domains_removed_popular"] = len(removed)
    (MODELS / "url_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved model to {MODELS / 'url_model.joblib'}")

    print("\nSanity check on example URLs (ML prob / rules / final score):")
    samples = [
        "https://www.google.com/", "https://mail.google.com/mail/u/0/", "https://www.sbi.co.in/web/personal-banking",
        "https://onlinesbi.sbi", "https://www.amazon.in/gp/your-account", "https://vtu.ac.in/en/",
        "http://sbi-kyc-update.xyz/login", "http://192.168.10.5/verify/account",
        "http://paypal.com@evil-site.top/signin", "https://hdfcbank-secure-login-482.top/verify",
        "https://bit.ly/3abcXYZ", "https://xn--pple-43d.com/id",
    ]
    for s in samples:
        r = analyze_url(s)
        ml = "n/a" if r["ml_prob"] is None else f"{r['ml_prob']:.2f}"
        print(f"  ml={ml:>4s} rules={r['rule_score']:.2f} score={r['url_score']:.2f}  {s}")


if __name__ == "__main__":
    main()
