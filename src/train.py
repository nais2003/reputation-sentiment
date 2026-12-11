"""Train, compare and save sentiment models.

Usage:
    python -m src.train --data data/reviews.csv
    python -m src.train --data data/reviews.csv --tune --sample 100000

Pipeline:
    1. Load + inspect the dataset, map labels to +1 / -1
    2. Clean text ONCE (the slowest step) and reuse it for every model
    3. Stratified train/test split (80/20)
    4. For each model: k-fold cross-validated F1 on the training set,
       then fit on the full training set and score on the held-out test set
    5. Pick the model with the best mean CV F1 (test set stays untouched
       for selection, so the reported test scores are honest)
    6. Save the best full pipeline (preprocessing + TF-IDF + model) with joblib
"""
from __future__ import annotations

import argparse
import gc
import json
import time

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from . import config
from .data_loader import load_dataset, save_profile
from .evaluate import compute_metrics, format_table, plot_confusion_matrix, plot_model_comparison
from .features import build_vectorizer, top_terms
from .models import PARAM_GRIDS, get_models
from .preprocessing import TextPreprocessor


def parse_args():
    p = argparse.ArgumentParser(description="Train sentiment models (CPU only).")
    p.add_argument("--data", required=True, help="Path to CSV / Excel / JSON dataset")
    p.add_argument("--text-col", help="Review text column (auto-detected if omitted)")
    p.add_argument("--label-col", help="Label column (auto-detected if omitted)")
    p.add_argument("--company-col", help="Company column (auto-detected if omitted)")
    p.add_argument("--language", default="english", choices=["english", "french"])
    p.add_argument("--no-stem", action="store_true", help="Disable stemming")
    p.add_argument("--sample", type=int, help="Use at most N rows (saves RAM/time)")
    p.add_argument("--cv", type=int, default=config.CV_FOLDS, help="Cross-validation folds")
    p.add_argument("--tune", action="store_true", help="Small grid search per model")
    p.add_argument("--max-features", type=int, default=config.TFIDF_PARAMS["max_features"])
    p.add_argument("--n-jobs", type=int, default=-1, help="CPU cores to use (-1 = all)")
    return p.parse_args()


def main():
    args = parse_args()
    for d in (config.MODELS_DIR, config.REPORTS_DIR, config.FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Load and inspect ---------------------------------------------------
    df, profile = load_dataset(args.data, args.text_col, args.label_col, args.company_col)
    if args.sample and len(df) > args.sample:
        df, _ = train_test_split(df, train_size=args.sample, stratify=df["label"],
                                 random_state=config.RANDOM_STATE)
        print(f"Sampled {len(df):,} rows (stratified).")
    save_profile(profile)

    # 2. Preprocess once ----------------------------------------------------
    t0 = time.perf_counter()
    prep = TextPreprocessor(language=args.language, stem=not args.no_stem)
    X = np.array(prep.transform(df["text"].tolist()), dtype=object)
    y = df["label"].to_numpy()
    print(f"\nPreprocessed {len(X):,} reviews in {time.perf_counter() - t0:.1f}s")
    print(f"Example:\n  raw:   {df['text'].iloc[0][:120]!r}\n  clean: {X[0][:120]!r}")
    del df
    gc.collect()

    # 3. Split ----------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
    print(f"Train: {len(X_train):,}  Test: {len(X_test):,}\n")

    # 4. Compare models ------------------------------------------------------
    cv = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=config.RANDOM_STATE)
    results, fitted = {}, {}
    for name, clf in get_models(args.n_jobs).items():
        print(f"--> {name}")
        pipe = Pipeline([("tfidf", build_vectorizer(max_features=args.max_features)),
                         ("clf", clf)])
        start = time.perf_counter()
        if args.tune:
            search = GridSearchCV(pipe, PARAM_GRIDS[name], scoring="f1_macro", cv=cv,
                                  n_jobs=1 if name == "Random Forest" else args.n_jobs)
            search.fit(X_train, y_train)
            pipe = search.best_estimator_
            idx = search.best_index_
            cv_mean = float(search.cv_results_["mean_test_score"][idx])
            cv_std = float(search.cv_results_["std_test_score"][idx])
            best_params = search.best_params_
            print(f"    best params: {best_params}")
        else:
            # RF already uses all cores internally, so CV folds run sequentially.
            scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro",
                                     n_jobs=1 if name == "Random Forest" else args.n_jobs)
            cv_mean, cv_std, best_params = float(scores.mean()), float(scores.std()), {}
            pipe.fit(X_train, y_train)
        train_seconds = time.perf_counter() - start

        y_pred = pipe.predict(X_test)
        metrics = compute_metrics(y_test, y_pred)
        results[name] = {"cv_f1_mean": cv_mean, "cv_f1_std": cv_std,
                         "best_params": best_params, "train_seconds": train_seconds,
                         "test": metrics}
        fitted[name] = pipe
        slug = name.lower().replace(" ", "_")
        plot_confusion_matrix(metrics["confusion_matrix"], f"{name}",
                              config.FIGURES_DIR / f"cm_{slug}.png")
        print(f"    CV macro-F1 {cv_mean:.4f} ± {cv_std:.4f} | test acc "
              f"{metrics['accuracy']:.4f} | test F1 {metrics['f1']:.4f} | {train_seconds:.1f}s")

    # 5. Select ---------------------------------------------------------------
    best_name = max(results, key=lambda n: (results[n]["cv_f1_mean"],
                                            results[n]["test"]["f1_macro"]))
    print("\n" + format_table(results))
    print(f"\nBest model: {best_name}")
    plot_model_comparison(results, config.FIGURES_DIR / "model_comparison.png")

    # Free the models we are not keeping.
    best_pipe = fitted.pop(best_name)
    fitted.clear()
    gc.collect()

    # 6. Save -----------------------------------------------------------------
    tfidf, clf = best_pipe.named_steps["tfidf"], best_pipe.named_steps["clf"]
    if not hasattr(clf, "predict_proba"):
        # Linear SVM has no probabilities: calibrate it so the dashboard can
        # show a confidence score. Refit on the training data.
        print("Calibrating Linear SVM for probability outputs...")
        clf = CalibratedClassifierCV(clf, cv=3).fit(tfidf.transform(X_train), y_train)

    final_model = Pipeline([("preprocess", prep), ("tfidf", tfidf), ("clf", clf)])
    joblib.dump(final_model, config.BEST_MODEL_PATH, compress=3)

    terms = top_terms(tfidf, clf)
    summary = {
        "best_model": best_name,
        "selection_metric": "mean cross-validated macro F1 on the training set",
        "language": args.language,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "vocabulary_size": int(len(tfidf.vocabulary_)),
        "models": results,
        "top_terms": terms,
    }
    config.METRICS_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    size_mb = config.BEST_MODEL_PATH.stat().st_size / 1e6
    print(f"Saved {config.BEST_MODEL_PATH} ({size_mb:.1f} MB) and {config.METRICS_PATH}")


if __name__ == "__main__":
    main()
