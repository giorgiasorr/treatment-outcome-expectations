"""
train_logreg.py

Trains Logistic Regression classifiers for 4 tasks:
- outcome_type
- certainty
- temporal
- source

Pipeline:
1. Load synthetic dataset splits
2. Train TF-IDF on train split only
3. Train one LR model per task
4. Evaluate on validation split
5. Save models, vectorizer, and validation results
"""

import json
import joblib
import random
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score




from src.classification.config import (  
    SEED,
    TASKS,
    LOGREG_PARAMS,
    LOGREG_DIR,
    SPLIT_DIR,
)

from src.classification.features import train_vectorizer, transform_texts, TFIDF_PATH  # noqa: E402

# -----------------------------------------------------------------------------
# Reproducibility
# -----------------------------------------------------------------------------

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)


set_seed(SEED)


# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------

TRAIN_PATH = SPLIT_DIR / "train.csv"
VAL_PATH = SPLIT_DIR / "val.csv"


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------

def compute_metrics(y_true, y_pred):
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def evaluate_model(model, X, y):
    preds = model.predict(X)
    return compute_metrics(y, preds)


# -----------------------------------------------------------------------------
# Load data
# -----------------------------------------------------------------------------

def load_splits():
    train = pd.read_csv(TRAIN_PATH)
    val = pd.read_csv(VAL_PATH)
    return train, val


# -----------------------------------------------------------------------------
# Train single classifier
# -----------------------------------------------------------------------------

def train_classifier(X_train, y_train):
    model = LogisticRegression(**LOGREG_PARAMS)
    model.fit(X_train, y_train)
    return model


# -----------------------------------------------------------------------------
# Train all tasks
# -----------------------------------------------------------------------------

def train_all_models(X_train, train_df, val_df, vectorizer):

    models = {}
    val_scores = {}

    X_val = transform_texts(vectorizer, val_df["input_text"])

    for task in TASKS:

        print(f"\nTraining model for: {task}")

        y_train = train_df[task]
        y_val = val_df[task]

        model = train_classifier(X_train, y_train)

        val_metrics = evaluate_model(model, X_val, y_val)

        print(f"Validation results for {task}: {val_metrics}")

        models[task] = model
        val_scores[task] = val_metrics

    return models, val_scores


# -----------------------------------------------------------------------------
# Save models
# -----------------------------------------------------------------------------

def save_models(models, vectorizer):

    LOGREG_DIR.mkdir(parents=True, exist_ok=True)

    for task, model in models.items():

        task_dir = LOGREG_DIR / task
        task_dir.mkdir(parents=True, exist_ok=True)

        model_path = task_dir / "model.joblib"
        vectorizer_path = task_dir / "vectorizer.joblib"

        joblib.dump(model, model_path)
        joblib.dump(vectorizer, vectorizer_path)


# -----------------------------------------------------------------------------
# Save results
# -----------------------------------------------------------------------------

def save_results(val_scores):

    output = {
        "validation": val_scores,
    }

    path = LOGREG_DIR / "logreg_val_results.json"

    with open(path, "w") as f:
        json.dump(output, f, indent=2)


# -----------------------------------------------------------------------------
# Main pipeline
# -----------------------------------------------------------------------------

def main():

    print("\n=== Loading data ===")

    train_df, val_df = load_splits()

    print("Training TF-IDF...")

    vectorizer, X_train = train_vectorizer(
        train_df["input_text"],
        save_path=TFIDF_PATH
    )

    print("\n=== Training models ===")

    models, val_scores = train_all_models(
    X_train,
    train_df,
    val_df,
    vectorizer,)

    print("\n=== Saving models ===")

    save_models(models, vectorizer)

    print("\n=== Saving results ===")

    save_results(val_scores)

    print("\nDONE")


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    main()