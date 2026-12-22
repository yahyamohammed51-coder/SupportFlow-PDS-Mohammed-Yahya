"""Validate CSV schema, remove duplicate normalized text and protect holdout."""

import re
import hashlib
import pandas as pd
from src.utils.config import ROOT


def normalize(text):
    """Normalize whitespace and redact common identifiers before modelling."""
    text = str(text).strip().lower()
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}", "[email]", text)
    text = re.sub(r"\b(?:\d[ -]?){7,19}\b", "[number]", text)
    return " ".join(text.split())


def validate(df):
    """Return valid records and a quality report; reject wrong schema."""
    if not {"text", "category"}.issubset(df.columns):
        raise ValueError("CSV must contain text and category")
    d = df[["text", "category"]].copy()
    before = len(d)
    missing = d.isna().sum().to_dict()
    d = d.dropna()
    d["text"] = d.text.map(normalize)
    d["category"] = d.category.astype(str).str.strip()
    d = d[(d.text.str.len().between(2, 2000)) & (d.category.str.len().between(1, 100))]
    conflict = d.groupby("text").category.nunique()
    d = d[~d.text.isin(conflict[conflict > 1].index)]
    duplicate = int(d.duplicated("text").sum())
    d = d.drop_duplicates("text").reset_index(drop=True)
    return d, {
        "before": before,
        "after": len(d),
        "missing": {k: int(v) for k, v in missing.items()},
        "duplicate_text_removed": duplicate,
        "conflicting_texts": int((conflict > 1).sum()),
    }


def load():
    """Load official splits, retaining the independent test set with no duplicate training texts."""
    raw = ROOT / "data/raw"
    train, a = validate(pd.read_csv(raw / "train.csv"))
    test, b = validate(pd.read_csv(raw / "test.csv"))
    overlap = int(train.text.isin(test.text).sum())
    train = train[~train.text.isin(test.text)].reset_index(drop=True)
    return (
        train,
        test,
        {
            "train": a,
            "test": b,
            "train_holdout_overlap_removed": overlap,
            "train_final": len(train),
            "test_final": len(test),
            "sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (raw / "train.csv", raw / "test.csv")
            },
        },
    )
