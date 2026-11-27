"""
features.py

TF-IDF feature extraction for Logistic Regression models.

- Trained ONLY on training data (no leakage)
- Reused for validation, test, and real-world evaluation
- Shared across all 4 classification tasks
"""

import joblib
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from .config import TFIDF_PARAMS, LOGREG_DIR


# -----------------------------------------------------------------------------
# TF-IDF Wrapper Class
# -----------------------------------------------------------------------------

class TfidfFeatureExtractor:
    """
    Encapsulates TF-IDF vectorizer training and reuse.
    """

    def __init__(self):
        self.vectorizer = TfidfVectorizer(**TFIDF_PARAMS)

    # -----------------------------------------------------------------------------

    def fit(self, texts):
        """
        Fit TF-IDF on TRAINING data only.
        """
        self.vectorizer.fit(texts)
        return self

    # -----------------------------------------------------------------------------

    def transform(self, texts):
        """
        Transform any dataset using trained vectorizer.
        """
        return self.vectorizer.transform(texts)

    # -----------------------------------------------------------------------------

    def fit_transform(self, texts):
        """
        Fit + transform (ONLY for training set).
        """
        return self.vectorizer.fit_transform(texts)

    # -----------------------------------------------------------------------------

    def save(self, path):
        """
        Save trained vectorizer.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, path)

    # -----------------------------------------------------------------------------

    def load(self, path):
        """
        Load trained vectorizer.
        """
        self.vectorizer = joblib.load(path)
        return self


# -----------------------------------------------------------------------------
# Helper functions (clean API for training scripts)
# -----------------------------------------------------------------------------

def train_vectorizer(train_texts, save_path=None):
    """
    Fit TF-IDF on training data.
    Optionally save it.
    """

    extractor = TfidfFeatureExtractor()
    X_train = extractor.fit_transform(train_texts)

    if save_path:
        extractor.save(save_path)

    return extractor, X_train


def load_vectorizer(path):
    """
    Load pre-trained TF-IDF vectorizer.
    """

    extractor = TfidfFeatureExtractor()
    extractor.load(path)
    return extractor


def transform_texts(extractor, texts):
    """
    Transform dataset using trained TF-IDF.
    """

    return extractor.transform(texts)


# -----------------------------------------------------------------------------
# Default save path
# -----------------------------------------------------------------------------

TFIDF_PATH = Path(LOGREG_DIR) / "tfidf_vectorizer.joblib"
