"""Company-level reputation metrics built on top of review predictions."""
from __future__ import annotations

import pandas as pd

from . import config


def reputation_table(df: pd.DataFrame, company_col: str = "company",
                     sentiment_col: str = "prediction", min_reviews: int = 1) -> pd.DataFrame:
    """Aggregate +1/-1 sentiment per company.

    Reputation score (Net Sentiment Score) = (%positive - %negative) * 100,
    ranging from -100 (all negative) to +100 (all positive).
    """
    g = df.groupby(company_col)[sentiment_col]
    table = pd.DataFrame({
        "reviews": g.size(),
        "positive": g.apply(lambda s: int((s == config.POSITIVE).sum())),
        "negative": g.apply(lambda s: int((s == config.NEGATIVE).sum())),
    })
    table["positive_pct"] = (table["positive"] / table["reviews"] * 100).round(1)
    table["negative_pct"] = (table["negative"] / table["reviews"] * 100).round(1)
    table["reputation_score"] = (table["positive_pct"] - table["negative_pct"]).round(1)
    table["reputation"] = table["reputation_score"].map(reputation_band)
    table = table[table["reviews"] >= min_reviews]
    return table.sort_values(["reputation_score", "reviews"], ascending=False).reset_index()


def reputation_band(score: float) -> str:
    if score >= 50:
        return "Excellent"
    if score >= 20:
        return "Good"
    if score > -20:
        return "Mixed"
    if score > -50:
        return "Poor"
    return "Critical"


def overall_summary(predictions: pd.Series) -> dict:
    n = len(predictions)
    pos = int((predictions == config.POSITIVE).sum())
    neg = n - pos
    score = round((pos - neg) / n * 100, 1) if n else 0.0
    return {"reviews": n, "positive": pos, "negative": neg,
            "reputation_score": score, "reputation": reputation_band(score)}
