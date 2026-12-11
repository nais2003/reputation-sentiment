"""The four classifiers compared in this project (all CPU-only scikit-learn)."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from . import config


# scikit-learn 1.10 renamed LogisticRegression's C to alpha (alpha = 1 / C).
# Detect which one this installation uses so the code runs on old and new versions.
_LR_USES_ALPHA = "alpha" in LogisticRegression().get_params()


def _lr_strength(C: float) -> dict:
    return {"alpha": 1.0 / C} if _LR_USES_ALPHA else {"C": C}


def get_models(n_jobs: int = -1) -> dict:
    """Return fresh, untrained estimators keyed by display name.

    ``class_weight='balanced'`` compensates for unequal positive/negative counts.
    Random Forest is kept modest (200 shallow-ish trees) to bound RAM and time.
    """
    return {
        "Logistic Regression": LogisticRegression(
            **_lr_strength(4.0), solver="lbfgs", class_weight="balanced",
            max_iter=1000, random_state=config.RANDOM_STATE),
        "Naive Bayes": MultinomialNB(alpha=0.3),
        "Linear SVM": LinearSVC(
            C=0.5, class_weight="balanced", random_state=config.RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_features="sqrt", min_samples_leaf=2,
            class_weight="balanced_subsample", n_jobs=n_jobs,
            random_state=config.RANDOM_STATE),
    }


# Small grids used only with `train.py --tune` (keys are Pipeline parameter names).
PARAM_GRIDS = {
    "Logistic Regression": ({"clf__alpha": [1.0, 0.25, 0.1]} if _LR_USES_ALPHA
                            else {"clf__C": [1.0, 4.0, 10.0]}),
    "Naive Bayes": {"clf__alpha": [0.1, 0.3, 1.0]},
    "Linear SVM": {"clf__C": [0.1, 0.5, 1.0]},
    "Random Forest": {"clf__n_estimators": [200, 400], "clf__min_samples_leaf": [1, 2]},
}
