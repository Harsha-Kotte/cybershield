from pathlib import Path
import pandas as pd
import pytest

from scripts.holdout_tools import (
    HOLDOUT_REQUIRED_COLUMNS,
    PROPOSED_LEGIT_DISTRIBUTION,
    generate_holdout_template_csv,
    validate_holdout_dataframe,
)


def test_holdout_template_generation_and_shape(tmp_path):
    template_file = tmp_path / "test_template.csv"
    generated_path = generate_holdout_template_csv(template_file)
    assert generated_path.exists()

    df = pd.read_csv(generated_path)
    assert list(df.columns) == HOLDOUT_REQUIRED_COLUMNS
    # 100 legitimate + 50 phishing = 150 rows
    assert len(df) == 150

    legit_df = df[df["label"] == 0]
    phish_df = df[df["label"] == 1]
    assert len(legit_df) == 100
    assert len(phish_df) == 50

    # Verify categories match exact quotas
    cat_counts = legit_df["category"].value_counts().to_dict()
    for cat, expected in PROPOSED_LEGIT_DISTRIBUTION.items():
        assert cat_counts[cat] == expected


def test_validate_holdout_missing_columns():
    df_bad = pd.DataFrame([{"domain": "example.com", "label": 0}])
    res = validate_holdout_dataframe(df_bad)
    assert res["valid"] is False
    assert any("Missing required columns" in err for err in res["errors"])


def test_validate_holdout_invalid_labels():
    data = [{col: "test" for col in HOLDOUT_REQUIRED_COLUMNS}]
    data[0]["domain"] = "example.com"
    data[0]["label"] = "invalid_label"
    res = validate_holdout_dataframe(pd.DataFrame(data))
    assert res["valid"] is False
    assert any("invalid label" in err for err in res["errors"])


def test_validate_holdout_duplicate_domains():
    row1 = {col: "test" for col in HOLDOUT_REQUIRED_COLUMNS}
    row1["domain"] = "example.com"
    row1["label"] = 0
    row2 = {col: "test" for col in HOLDOUT_REQUIRED_COLUMNS}
    row2["domain"] = "example.com"
    row2["label"] = 0

    res = validate_holdout_dataframe(pd.DataFrame([row1, row2]))
    assert res["valid"] is False
    assert any("duplicate registered domains" in err for err in res["errors"])
