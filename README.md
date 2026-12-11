# Company Reputation Analysis: Sentiment Classification of Customer Reviews

A complete, CPU-only machine-learning project that classifies customer reviews as
**+1 (Positive)** or **-1 (Negative)**, compares four classical models, saves the best
one, and turns the predictions into **company reputation scores** in an interactive
Streamlit dashboard.

* **Stack:** Python, scikit-learn, pandas, NLTK (stemmer only), Streamlit, Altair
* **Hardware:** any standard laptop. No GPU, no CUDA, no deep-learning framework.
* **Models compared:** Logistic Regression, Multinomial Naive Bayes, Linear SVM, Random Forest
* **Metrics:** accuracy, precision, recall, F1-score, confusion matrices, cross-validated F1

## Results at a glance

**Dataset:** *Twitter US Airline Sentiment* (`data/Tweets.csv`): 14,640 tweets about 6 US airlines.
Source: [Kaggle / Figure Eight](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment), licence CC BY-NC-SA 4.0.
After removing neutral tweets, duplicates and empty rows, **11,381 reviews** remain
(9,083 negative / 2,298 positive, so about 80% are negative). The data was split 80/20 with stratification:
9,104 reviews for training and 2,277 for testing.

| Model | CV macro-F1 | Accuracy | Precision (+1) | Recall (+1) | F1 (+1) |
|---|---|---|---|---|---|
| **Logistic Regression (selected)** | **0.864** | **0.911** | 0.765 | **0.807** | **0.785** |
| Linear SVM | 0.863 | 0.909 | 0.763 | 0.798 | 0.780 |
| Random Forest | 0.851 | 0.882 | 0.700 | 0.730 | 0.715 |
| Multinomial Naive Bayes | 0.796 | 0.891 | 0.931 | 0.496 | 0.647 |

* **Best model: Logistic Regression.** Test macro-F1 is 0.864. Negative class: precision 0.95, recall 0.94.
  Confusion matrix (rows = true, columns = predicted, order -1/+1): `[[1703, 114], [89, 371]]`.
* **Why not judge by accuracy alone:** a model that always predicts "negative" would already reach about 80%.
  Naive Bayes shows the risk: it scores 89% accuracy but misses half of the positive reviews (recall 0.50).
  That is why the models are ranked by macro-F1 and use `class_weight="balanced"`.
* **Most influential words:** *thank, great, love, awesome, can't wait, best, amazing, kudos* push towards +1;
  *not, hour, delay, no, worst, hold, nothing, rude, stuck, bag* push towards -1.

**Reputation by company** (Net Sentiment Score, from -100 to +100):

| Airline | Reviews | Score (true labels) | Score (model predictions) | Reputation |
|---|---|---|---|---|
| Virgin America | 332 | -9.0 | -7.8 | Mixed |
| Delta | 1,488 | -28.4 | -24.6 | Poor |
| Southwest | 1,751 | -35.4 | -32.2 | Poor |
| United | 3,112 | -69.2 | -64.4 | Critical |
| American | 2,172 | -72.0 | -68.6 | Critical |
| US Airways | 2,526 | -79.0 | -75.0 | Critical |

The model's predictions put the airlines in exactly the same order as the true labels.
(The predicted scores are computed on all cleaned reviews, training reviews included.)

---

## 1. Project structure

```
reputation-sentiment/
├── app.py                   # Streamlit dashboard
├── requirements.txt
├── README.md
├── data/                    # put your dataset here
├── models/                  # best_model.joblib is written here
├── reports/
│   ├── data_profile.json    # dataset inspection summary
│   ├── metrics.json         # all model scores + selected model
│   └── figures/             # confusion matrices + model comparison chart
├── scripts/
│   └── make_sample_data.py  # synthetic demo dataset (for testing only)
├── src/
│   ├── config.py            # paths, hyperparameters, column-name candidates
│   ├── data_loader.py       # read, inspect, auto-detect columns, map labels to +1/-1
│   ├── inspect_data.py      # CLI: inspect a dataset before training
│   ├── preprocessing.py     # NLP cleaning (sklearn transformer)
│   ├── features.py          # memory-efficient TF-IDF
│   ├── models.py            # the 4 classifiers + small tuning grids
│   ├── evaluate.py          # metrics and plots
│   ├── train.py             # CLI: full training / comparison / selection pipeline
│   ├── predict.py           # CLI + function: predict new reviews
│   └── reputation.py        # company-level reputation scores
└── tests/
    └── test_pipeline.py     # fast smoke tests
```

## 2. Installation (CPU only)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Nothing in the requirements pulls in CUDA, PyTorch or TensorFlow. Python 3.10+ is recommended.

## 3. Quick start

```bash
# 1) Inspect your dataset first (structure, detected columns, labels, lengths)
python -m src.inspect_data --data data/Tweets.csv

# 2) Train and compare the four models, save the best one
python -m src.train --data data/Tweets.csv

# 3) Launch the dashboard
streamlit run app.py
```

No dataset yet? Generate a synthetic demo file and run the same commands on it:

```bash
python scripts/make_sample_data.py --out data/sample_reviews.csv
python -m src.train --data data/sample_reviews.csv
```

The demo reviews are template-generated, so their scores are much higher than on real reviews.
Use them only to check that everything runs.

### Useful training options

| Option | Purpose |
|---|---|
| `--text-col`, `--label-col`, `--company-col` | Override column auto-detection |
| `--language french` | French stop words and stemmer |
| `--tune` | Small grid search for each model (slower, usually +0.5 to 2 F1 points) |
| `--sample 100000` | Train on a stratified subset of a very large dataset |
| `--max-features 20000` | Smaller vocabulary: less RAM, faster |
| `--cv 3` | Fewer cross-validation folds: faster |
| `--n-jobs 2` | Limit CPU cores used |
| `--no-stem` | Disable stemming |

### Predicting from the command line

```bash
python -m src.predict "Great service, fast delivery" "Rude staff, never again"
python -m src.predict --file new_reviews.csv --out predictions.csv
```

## 4. Dataset format

Any CSV, TSV, Excel or JSON file with at least a **review text** column and a **label** column.
An optional **company** column enables per-company reputation analysis.

Columns are detected by name (`review`, `text`, `comment`, `sentiment`, `label`, `rating`,
`company`, `brand`...) and by content as a fallback. Labels are mapped automatically:

| Raw labels in your file | Mapped to |
|---|---|
| `1` / `-1` | +1 / -1 |
| `1` / `0` | +1 / -1 |
| `positive` / `negative`, `pos` / `neg` | +1 / -1 |
| Star ratings (1 to 5, 1 to 10) | high = +1, low = -1, middle (e.g. 3 stars) dropped |
| `neutral` | dropped |

Rows with empty text or unknown labels, and duplicate reviews, are removed and reported.

## 5. How it works (main steps)

### Step 1: Data inspection (`data_loader.py`)
Prints and saves (`reports/data_profile.json`) the number of rows and columns, dtypes, missing
values, duplicates, the raw label distribution, review length statistics, top companies and
memory usage. This is where you check class balance and data quality before modelling.

### Step 2: NLP preprocessing (`preprocessing.py`)
1. lower-casing; removal of HTML tags, URLs, e-mails and @mentions
2. contraction expansion (`didn't` becomes `did not`)
3. keeping letters only (accented letters are kept for French)
4. stop-word removal **that keeps negations** (`not`, `no`, `never`...), since
   "not good" must not become "good"
5. Snowball stemming (`disappointing` becomes `disappoint`), cached so every word is stemmed once

The preprocessor is a scikit-learn transformer and is saved **inside** the model pipeline, so
raw text goes straight into `predict`. It is pure Python and needs no NLTK data download.

### Step 3: TF-IDF vectorization (`features.py`)
Unigrams and bigrams (bigrams capture "not good", "never again"), sub-linear TF scaling,
`min_df=2`, `max_df=0.95`.

### Step 4: Model comparison (`models.py`, `train.py`)
Stratified 80/20 train/test split. Each model is a `Pipeline(TF-IDF, classifier)`:

| Model | Why it is a good candidate |
|---|---|
| Logistic Regression | Strong linear baseline, gives probabilities, interpretable weights |
| Multinomial Naive Bayes | Very fast, works well on word counts and small datasets |
| Linear SVM | Often the most accurate on sparse, high-dimensional text |
| Random Forest | Non-linear ensemble, useful as a contrast to the linear models |

Class imbalance is handled with `class_weight="balanced"`.

### Step 5: Evaluation and selection (`evaluate.py`)
For each model: k-fold **cross-validated macro F1** on the training set, then accuracy,
precision, recall, F1-score and a confusion matrix on the held-out test set.
The best model is chosen by **cross-validated F1**, not by test score, so the test results
remain an honest estimate of real-world performance.

### Step 6: Saving (`train.py`)
The winning pipeline (preprocessing + TF-IDF + classifier) is saved to
`models/best_model.joblib`. If the Linear SVM wins, it is wrapped in
`CalibratedClassifierCV` so the dashboard can show a confidence percentage.
All scores go to `reports/metrics.json` and the figures to `reports/figures/`.

### Step 7: Reputation analysis (`reputation.py`)
For each company: share of positive and negative reviews, and a
**Reputation score = %positive - %negative** (from -100 to +100), banded as
Excellent (50 or more), Good (20 to 50), Mixed (-20 to 20), Poor (-50 to -20) or Critical (below -50).

## 6. Dashboard

`streamlit run app.py` opens three tabs:

1. **Predict a review:** type or paste reviews (one per line) and get +1/-1 with a confidence score.
2. **Company reputation:** upload a file of reviews, pick the text and company columns, and get
   KPI tiles, a positive/negative bar per company, the reputation table, the most negative
   reviews, and a CSV download of all predictions.
3. **Model performance:** the comparison table and chart, the four confusion matrices, and the
   words that push most towards positive or negative.

## 7. Memory and CPU efficiency

* TF-IDF stored as a **sparse float32** matrix, with a capped vocabulary (`max_features`)
* Text is cleaned **once** and reused by all four models
* Labels stored as `int8`; unused models are freed after selection (`gc.collect()`)
* Batched prediction (5,000 reviews per batch) for large files
* Random Forest limited to 200 trees; its CV folds run one at a time since the forest already uses every core
* `--sample` and `--max-features` let you trade a little accuracy for RAM on very large datasets
* The dashboard caches the model and scored files and caps uploads at 200,000 rows

## 8. Tests

```bash
python -m pytest -q
```

## 9. Possible extensions

* Add a neutral class (multi-class) if the data has 3-star reviews
* Character n-grams for noisy or misspelled text
* Time-based reputation trends if reviews have dates
* A transformer model (e.g. DistilBERT) for higher accuracy, at the cost of a GPU or much slower CPU inference
