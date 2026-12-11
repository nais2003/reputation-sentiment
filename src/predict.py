"""Load the saved model and predict sentiment for new reviews.

Usage:
    python -m src.predict "The support team was fantastic"
    python -m src.predict --file new_reviews.csv --out predictions.csv
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config


@lru_cache(maxsize=1)
def load_model(path: str | Path = config.BEST_MODEL_PATH):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model at {path}. Run `python -m src.train --data <file>` first.")
    return joblib.load(path)


def predict(texts, model=None, batch_size: int = 5_000) -> pd.DataFrame:
    """Return a DataFrame with the prediction (+1/-1), label and confidence.

    Texts are processed in batches so very large files never sit in memory
    as one giant TF-IDF matrix.
    """
    model = model or load_model()
    texts = [str(t) for t in texts]
    classes = list(model.classes_)
    pos_idx = classes.index(config.POSITIVE)
    preds, pos_probs = [], []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        proba = model.predict_proba(batch)
        pos_probs.append(proba[:, pos_idx])
        preds.append(np.where(proba[:, pos_idx] >= 0.5, config.POSITIVE, config.NEGATIVE))
    p_pos = np.concatenate(pos_probs) if pos_probs else np.array([])
    pred = np.concatenate(preds) if preds else np.array([], dtype=int)
    return pd.DataFrame({
        "text": texts,
        "prediction": pred.astype(int),
        "sentiment": [config.LABEL_NAMES[int(p)] for p in pred],
        "prob_positive": p_pos.round(4),
        "confidence": np.maximum(p_pos, 1 - p_pos).round(4),
    })


def main():
    ap = argparse.ArgumentParser(description="Predict review sentiment.")
    ap.add_argument("text", nargs="*", help="One or more reviews")
    ap.add_argument("--file", help="CSV/Excel file with reviews")
    ap.add_argument("--text-col", help="Text column in --file (auto-detected)")
    ap.add_argument("--out", help="Where to write predictions (CSV)")
    args = ap.parse_args()

    if args.file:
        from .data_loader import detect_text_column, read_table
        df = read_table(args.file)
        col = args.text_col or detect_text_column(df)
        res = predict(df[col].fillna("").tolist()).drop(columns="text")
        # Prefixed names so an existing label column in the input is never clashed with.
        res = res.rename(columns={"prediction": "predicted_label",
                                  "sentiment": "predicted_sentiment",
                                  "prob_positive": "predicted_prob_positive",
                                  "confidence": "predicted_confidence"})
        df = pd.concat([df.reset_index(drop=True), res], axis=1)
        out = args.out or "predictions.csv"
        df.to_csv(out, index=False)
        print(f"Wrote {len(df):,} predictions to {out}")
        print(df["predicted_sentiment"].value_counts().to_string())
    elif args.text:
        for _, r in predict(args.text).iterrows():
            print(f"{r.prediction:+d}  {r.sentiment:<8} ({r.confidence:.1%})  {r.text}")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
