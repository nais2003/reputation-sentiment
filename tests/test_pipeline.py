"""Fast smoke tests:  python -m pytest -q"""
import pandas as pd

from src import config
from src.data_loader import map_labels
from src.preprocessing import clean_text
from src.reputation import reputation_table


def test_clean_text_keeps_negations_and_strips_noise():
    out = clean_text("I didn't like it!! See https://x.com <b>bad</b>")
    assert "not" in out.split()
    assert "http" not in out and "<b>" not in out


def test_label_mapping_schemes():
    assert map_labels(pd.Series([1, 0])).tolist() == [1, -1]
    assert map_labels(pd.Series([1, -1])).tolist() == [1, -1]
    assert map_labels(pd.Series(["Positive", "negative"])).tolist() == [1, -1]
    stars = map_labels(pd.Series([5, 1, 3]))
    assert stars.iloc[0] == 1 and stars.iloc[1] == -1 and pd.isna(stars.iloc[2])


def test_reputation_score():
    df = pd.DataFrame({"company": ["A"] * 4 + ["B"] * 2,
                       "prediction": [1, 1, 1, -1, -1, -1]})
    t = reputation_table(df).set_index("company")
    assert t.loc["A", "reputation_score"] == 50.0
    assert t.loc["B", "reputation_score"] == -100.0
    assert config.POSITIVE == 1
