"""Loading, inspecting and normalising the review dataset.

The loader accepts CSV / TSV / Excel / JSON files, detects the review-text,
label and (optional) company columns, and maps any common label scheme to the
project's target: +1 (positive) / -1 (negative).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

POSITIVE_WORDS = {"positive", "pos", "p", "good", "1", "+1", "true", "yes", "positif"}
NEGATIVE_WORDS = {"negative", "neg", "n", "bad", "-1", "0", "false", "no", "negatif", "négatif"}
NEUTRAL_WORDS = {"neutral", "neu", "neutre", "mixed"}


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
def read_table(path: str | Path) -> pd.DataFrame:
    """Read a tabular file, choosing the reader from the file extension."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".json":
        try:
            return pd.read_json(path)
        except ValueError:
            return pd.read_json(path, lines=True)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    # CSV / TSV / TXT: let pandas sniff the separator, fall back on latin-1.
    for encoding in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, sep=None, engine="python", encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode {path}")


# --------------------------------------------------------------------------- #
# Column detection
# --------------------------------------------------------------------------- #
def _normalise(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def _find_by_name(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lookup = {_normalise(c): c for c in df.columns}
    for cand in candidates:
        if cand in lookup:
            return lookup[cand]
    # Partial match, e.g. "customer_review" contains "review".
    for cand in candidates:
        for norm, original in lookup.items():
            if len(cand) > 2 and cand in norm:
                return original
    return None


def detect_text_column(df: pd.DataFrame) -> str:
    col = _find_by_name(df, config.TEXT_COLUMN_CANDIDATES)
    if col is not None:
        return col
    # Fallback: the object column with the longest average string length.
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    if len(obj_cols) == 0:
        raise ValueError("No text column found in the dataset.")
    return max(obj_cols, key=lambda c: df[c].astype(str).str.len().mean())


def detect_label_column(df: pd.DataFrame, text_col: str) -> str:
    col = _find_by_name(df.drop(columns=[text_col]), config.LABEL_COLUMN_CANDIDATES)
    if col is not None:
        return col
    # Fallback: a low-cardinality column (2 to 10 distinct values).
    for c in df.columns:
        if c != text_col and 2 <= df[c].nunique(dropna=True) <= 10:
            return c
    raise ValueError("No label column found. Pass --label-col explicitly.")


def detect_company_column(df: pd.DataFrame, exclude: list[str]) -> str | None:
    return _find_by_name(df.drop(columns=exclude), config.COMPANY_COLUMN_CANDIDATES)


# --------------------------------------------------------------------------- #
# Label mapping
# --------------------------------------------------------------------------- #
def map_labels(series: pd.Series) -> pd.Series:
    """Map raw labels to +1 / -1. Neutral or unknown values become NaN (dropped).

    Supported schemes: {+1,-1}, {1,0}, {positive,negative}, {pos,neg},
    and star ratings 1-5 / 1-10 (low = negative, high = positive, middle dropped).
    """
    s = series.dropna()
    numeric = pd.to_numeric(s, errors="coerce")

    if numeric.notna().all():
        values = set(np.unique(numeric))
        if values <= {-1, 1} or values <= {0, 1}:
            mapped = numeric.map(lambda v: config.POSITIVE if v == 1 else config.NEGATIVE)
        elif values <= {-1, 0, 1}:
            mapped = numeric.map({1: config.POSITIVE, -1: config.NEGATIVE, 0: np.nan})
        else:  # Treat as a rating scale.
            lo, hi = numeric.min(), numeric.max()
            mid = (lo + hi) / 2
            mapped = numeric.map(
                lambda v: config.POSITIVE if v > mid else (config.NEGATIVE if v < mid else np.nan)
            )
        return mapped.reindex(series.index)

    def _word(v):
        w = str(v).strip().lower()
        if w in POSITIVE_WORDS:
            return config.POSITIVE
        if w in NEGATIVE_WORDS:
            return config.NEGATIVE
        return np.nan

    return series.map(_word)


# --------------------------------------------------------------------------- #
# Inspection
# --------------------------------------------------------------------------- #
def profile_dataset(df: pd.DataFrame, text_col: str, label_col: str,
                    company_col: str | None) -> dict:
    """Return a JSON-serialisable summary of the raw dataset."""
    lengths = df[text_col].astype(str).str.split().str.len()
    profile = {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "columns": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(v) for c, v in df.isna().sum().items()},
        "duplicate_texts": int(df[text_col].duplicated().sum()),
        "detected": {"text": text_col, "label": label_col, "company": company_col},
        "raw_label_distribution": {str(k): int(v) for k, v in
                                   df[label_col].value_counts(dropna=False).items()},
        "words_per_review": {
            "mean": round(float(lengths.mean()), 1),
            "median": float(lengths.median()),
            "min": int(lengths.min()),
            "max": int(lengths.max()),
        },
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 2),
    }
    if company_col:
        profile["n_companies"] = int(df[company_col].nunique())
        profile["top_companies"] = {str(k): int(v) for k, v in
                                    df[company_col].value_counts().head(10).items()}
    return profile


def print_profile(profile: dict, df: pd.DataFrame, text_col: str) -> None:
    print("=" * 70)
    print("DATASET INSPECTION")
    print("=" * 70)
    print(f"Rows: {profile['n_rows']:,}   Columns: {profile['n_columns']}   "
          f"Memory: {profile['memory_mb']} MB")
    print("\nColumns and dtypes:")
    for c, t in profile["columns"].items():
        print(f"  - {c:<25} {t:<10} missing={profile['missing_values'][c]}")
    print(f"\nDetected columns: {profile['detected']}")
    print(f"Duplicate review texts: {profile['duplicate_texts']}")
    print(f"\nRaw label distribution: {profile['raw_label_distribution']}")
    print(f"Words per review: {profile['words_per_review']}")
    if "n_companies" in profile:
        print(f"\nCompanies: {profile['n_companies']}  (top: {profile['top_companies']})")
    print("\nSample rows:")
    with pd.option_context("display.max_colwidth", 80, "display.width", 140):
        print(df.head(5).to_string())
    print("=" * 70)


# --------------------------------------------------------------------------- #
# Main entry point used by training and the dashboard
# --------------------------------------------------------------------------- #
def load_dataset(path: str | Path, text_col: str | None = None,
                 label_col: str | None = None, company_col: str | None = None,
                 verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """Load, inspect and clean the dataset.

    Returns a DataFrame with columns ``text``, ``label`` (+1/-1) and,
    when available, ``company``, plus the profile dictionary.
    """
    raw = read_table(path)
    raw.columns = [str(c).strip() for c in raw.columns]

    text_col = text_col or detect_text_column(raw)
    label_col = label_col or detect_label_column(raw, text_col)
    if company_col is None:
        company_col = detect_company_column(raw, [text_col, label_col])

    profile = profile_dataset(raw, text_col, label_col, company_col)
    if verbose:
        print_profile(profile, raw, text_col)

    df = pd.DataFrame({"text": raw[text_col].astype("string"),
                       "label": map_labels(raw[label_col])})
    if company_col:
        df["company"] = raw[company_col].astype("string").str.strip()

    before = len(df)
    df = df.dropna(subset=["text", "label"])
    df = df[df["text"].str.strip().str.len() > 0]
    df = df.drop_duplicates(subset=["text"])
    df["label"] = df["label"].astype(np.int8)  # tiny dtype, saves memory
    df = df.reset_index(drop=True)

    profile["clean_rows"] = int(len(df))
    profile["dropped_rows"] = int(before - len(df))
    profile["label_distribution"] = {config.LABEL_NAMES[int(k)]: int(v)
                                     for k, v in df["label"].value_counts().items()}
    if verbose:
        print(f"After cleaning: {len(df):,} rows kept, {before - len(df):,} dropped "
              f"(missing, neutral or duplicate). Labels: {profile['label_distribution']}")
    if df["label"].nunique() < 2:
        raise ValueError("Need both positive and negative reviews to train.")
    return df, profile


def save_profile(profile: dict, path: Path = config.DATA_PROFILE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, indent=2, ensure_ascii=False))
