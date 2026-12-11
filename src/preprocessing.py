"""NLP text preprocessing.

Steps applied to every review (training and prediction use the same code):
    1. lower-case and strip HTML tags, URLs, e-mails and @mentions
    2. expand English contractions ("don't" -> "do not")
    3. keep letters only (accents kept, digits/punctuation removed)
    4. remove stop words, but KEEP negations ("not", "no", "never"...),
       because they flip sentiment
    5. Snowball stemming ("disappointing" -> "disappoint")

Everything here is pure Python / regex. NLTK is only used for its stemmer,
which needs no corpus download, so the project works fully offline.
"""
from __future__ import annotations

import re
from functools import lru_cache

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

try:
    from nltk.stem.snowball import SnowballStemmer
except ImportError:  # stemming is optional
    SnowballStemmer = None

NEGATIONS = {
    "no", "not", "nor", "never", "none", "nobody", "nothing", "nowhere", "neither",
    "cannot", "without", "ne", "pas", "jamais", "rien", "aucun",
}

FRENCH_STOP_WORDS = {
    "au", "aux", "avec", "ce", "ces", "dans", "de", "des", "du", "elle", "en", "et",
    "eux", "il", "je", "la", "le", "les", "leur", "lui", "ma", "mais", "me", "meme",
    "mes", "moi", "mon", "nos", "notre", "nous", "on", "ou", "par", "pour", "qu",
    "que", "qui", "sa", "se", "ses", "son", "sur", "ta", "te", "tes", "toi", "ton",
    "tu", "un", "une", "vos", "votre", "vous", "c", "d", "j", "l", "m", "n", "s",
    "t", "y", "est", "sont", "ete", "etre", "avoir", "ai", "a", "cette", "cet",
}

STOP_WORDS = {
    "english": set(ENGLISH_STOP_WORDS) - NEGATIONS,
    "french": FRENCH_STOP_WORDS - NEGATIONS,
}

CONTRACTIONS = [
    (r"won't", "will not"), (r"can't", "can not"), (r"n't\b", " not"),
    (r"'re\b", " are"), (r"'s\b", " "), (r"'d\b", " would"),
    (r"'ll\b", " will"), (r"'ve\b", " have"), (r"'m\b", " am"),
]

_HTML = re.compile(r"<[^>]+>")
_URL = re.compile(r"https?://\S+|www\.\S+")
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_MENTION = re.compile(r"[@#]\w+")
_NON_LETTER = re.compile(r"[^a-zàâäçéèêëîïôöùûüÿœæ\s]")
_SPACES = re.compile(r"\s+")
_CONTRACTIONS = [(re.compile(p), r) for p, r in CONTRACTIONS]


def clean_text(text: str, language: str = "english", stem: bool = True) -> str:
    """Apply the full preprocessing chain to a single string."""
    text = str(text).lower().replace("’", "'")
    text = _HTML.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    if language == "english":
        for pattern, repl in _CONTRACTIONS:
            text = pattern.sub(repl, text)
    text = _NON_LETTER.sub(" ", text)
    stops = STOP_WORDS.get(language, set())
    tokens = [t for t in _SPACES.split(text)
              if t in NEGATIONS or (len(t) > 1 and t not in stops)]
    if stem and SnowballStemmer is not None:
        stemmer = _get_stemmer(language)
        tokens = [stemmer(t) for t in tokens]
    return " ".join(tokens)


@lru_cache(maxsize=4)
def _get_stemmer(language: str):
    stemmer = SnowballStemmer(language)

    @lru_cache(maxsize=200_000)  # each distinct word is stemmed once
    def _stem(word: str) -> str:
        return stemmer.stem(word)

    return _stem


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer wrapping :func:`clean_text`.

    Being a pipeline step means the saved model contains its own
    preprocessing, so raw text can be passed straight to ``predict``.
    """

    def __init__(self, language: str = "english", stem: bool = True):
        self.language = language
        self.stem = stem

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # A generator-friendly list comprehension; no intermediate DataFrames.
        return [clean_text(x, self.language, self.stem) for x in X]
