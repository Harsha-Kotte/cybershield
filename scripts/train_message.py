"""Train and evaluate the CyberShield Lite message classifier.

Run from the project root:  python scripts/train_message.py
Inputs : data/raw/<UCI SMSSpamCollection file> and data/raw/scam_messages.csv
Outputs: models/message_model.joblib, models/message_metrics.json
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.message_module import ML_WEIGHT, RULE_WEIGHT, clean_text, rule_analysis, tokenize  # noqa: E402

RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models"
SEED = 42


def find_uci_file() -> Path:
    for p in sorted(RAW.rglob("*")):
        if (p.is_file() and p.name.lower().startswith("smsspamcollection")
                and p.suffix.lower() in ("", ".txt", ".tsv")):
            return p
    raise FileNotFoundError(
        "UCI SMS Spam Collection file not found under data/raw "
        "(expected a file named SMSSpamCollection, with or without .txt)."
    )


def load_uci() -> pd.DataFrame:
    path = find_uci_file()
    rows, skipped = [], 0
    # utf-8-sig tolerates a BOM; rstrip("\r\n") tolerates Windows line endings
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            label, sep, text = line.partition("\t")
            if sep and label in ("ham", "spam") and text.strip():
                rows.append((text, 1 if label == "spam" else 0))
            elif line.strip():
                skipped += 1
    df = pd.DataFrame(rows, columns=["text", "label"])
    df["source"] = "uci"
    print(f"UCI file: {path.name} -> {len(df)} rows read, {skipped} malformed lines skipped "
          f"({int(df['label'].sum())} spam / {int((df['label'] == 0).sum())} ham)")
    return df


def load_custom() -> pd.DataFrame:
    df = pd.read_csv(RAW / "scam_messages.csv", encoding="utf-8-sig")
    df = df[["text", "label"]].copy()
    df["source"] = "custom"
    return df


def build_pipeline() -> Pipeline:
    features = FeatureUnion([
        # word features come FIRST: the explanation code in message_module relies on this order
        ("word", TfidfVectorizer(preprocessor=clean_text, tokenizer=tokenize, token_pattern=None,
                                 ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=clean_text, analyzer="char_wb",
                                 ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])
    clf = LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced")
    return Pipeline([("features", features), ("clf", clf)])


def metrics(y_true, y_pred) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
            "fpr": round(fpr, 4), "n": int(len(y_true)), "tp": int(tp), "fp": int(fp),
            "tn": int(tn), "fn": int(fn)}


def main():
    df = pd.concat([load_uci(), load_custom()], ignore_index=True).drop_duplicates(subset="text")
    print(f"Loaded {len(df)} messages:")
    print(df.groupby(["source", "label"]).size().to_string())

    strat = df["source"] + "_" + df["label"].astype(str)
    train, test = train_test_split(df, test_size=0.2, stratify=strat, random_state=SEED)

    model = build_pipeline()
    model.fit(train["text"], train["label"])

    ml_prob = model.predict_proba(test["text"])[:, 1]
    rule_score = np.array([rule_analysis(t)["score"] for t in test["text"]])
    systems = {
        "rules_only (score>=0.40)": (rule_score >= 0.40).astype(int),
        "ml_only (prob>=0.50)": (ml_prob >= 0.50).astype(int),
        "combined (0.6*ml+0.4*rules>=0.50)": ((ML_WEIGHT * ml_prob + RULE_WEIGHT * rule_score) >= 0.50).astype(int),
    }

    results = {"train_size": int(len(train)), "test_size": int(len(test)), "systems": {}}
    for subset_name, mask in [("all", np.ones(len(test), bool)),
                              ("custom_only", (test["source"] == "custom").values),
                              ("uci_only", (test["source"] == "uci").values)]:
        print(f"\n=== Test subset: {subset_name} (n={int(mask.sum())}) ===")
        print(f"{'system':40s} {'prec':>6s} {'rec':>6s} {'f1':>6s} {'fpr':>6s}")
        for name, pred in systems.items():
            m = metrics(test["label"].values[mask], pred[mask])
            results["systems"].setdefault(name, {})[subset_name] = m
            print(f"{name:40s} {m['precision']:6.3f} {m['recall']:6.3f} {m['f1']:6.3f} {m['fpr']:6.3f}")

    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / "message_model.joblib")
    (MODELS / "message_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved model to {MODELS / 'message_model.joblib'}")


if __name__ == "__main__":
    main()