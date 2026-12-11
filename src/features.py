"""TF-IDF feature extraction."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config


def build_vectorizer(**overrides) -> TfidfVectorizer:
    """TF-IDF vectorizer tuned for memory efficiency.

    * ``max_features`` caps the vocabulary so the matrix width is bounded.
    * ``min_df``/``max_df`` drop very rare and very common terms.
    * ``dtype=float32`` halves memory versus the float64 default.
    * Output is a SciPy sparse matrix: only non-zero values are stored.
    """
    params = {**config.TFIDF_PARAMS, **overrides}
    return TfidfVectorizer(dtype=np.float32, **params)


def top_terms(vectorizer: TfidfVectorizer, classifier, n: int = 20) -> dict | None:
    """Most positive / negative terms for linear models (for interpretability)."""
    if hasattr(classifier, "calibrated_classifiers_"):
        classifier = classifier.calibrated_classifiers_[0].estimator
    if hasattr(classifier, "coef_"):
        weights = np.asarray(classifier.coef_).ravel()
    elif hasattr(classifier, "feature_log_prob_"):
        weights = classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
    else:
        return None
    vocab = vectorizer.get_feature_names_out()
    order = np.argsort(weights)
    return {
        "positive": [(vocab[i], round(float(weights[i]), 3)) for i in order[::-1][:n]],
        "negative": [(vocab[i], round(float(weights[i]), 3)) for i in order[:n]],
    }
