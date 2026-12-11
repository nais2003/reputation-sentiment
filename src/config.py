"""Central configuration: paths and hyperparameters in one place."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"
DATA_PROFILE_PATH = REPORTS_DIR / "data_profile.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Labels used everywhere in the project.
POSITIVE, NEGATIVE = 1, -1
LABEL_NAMES = {POSITIVE: "Positive", NEGATIVE: "Negative"}

# TF-IDF settings chosen to keep memory bounded on a laptop:
# a vocabulary cap, rare/overly common term pruning and float32 storage.
TFIDF_PARAMS = dict(
    max_features=50_000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True,
    strip_accents="unicode",
)

# Candidate column names used by the auto-detection in data_loader.py.
TEXT_COLUMN_CANDIDATES = [
    "review", "reviews", "text", "review_text", "reviewtext", "comment", "comments",
    "content", "body", "feedback", "sentence", "message", "opinion", "avis", "commentaire",
]
LABEL_COLUMN_CANDIDATES = [
    "sentiment", "label", "labels", "polarity", "target", "class", "y",
    "rating", "ratings", "score", "stars", "star_rating", "note",
]
COMPANY_COLUMN_CANDIDATES = [
    "company", "company_name", "brand", "business", "business_name", "organization",
    "organisation", "firm", "employer", "entreprise", "societe", "product", "product_name",
    "airline", "hotel", "restaurant", "store", "merchant", "vendor",
]
