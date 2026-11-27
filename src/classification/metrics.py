"""
metrics.py

Pure metric functions for classification tasks.

Used by:
- evaluate.py (reporting layer)
- training scripts (monitoring only)

This file pure metric functions for classification tasks.
"""

import numpy as np
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)


# -----------------------------------------------------------------------------
# CORE METRICS
# -----------------------------------------------------------------------------

def macro_f1(y_true, y_pred, labels):
    return f1_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )

def weighted_f1(y_true, y_pred, labels):
    return f1_score(
        y_true,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0,
    )


def accuracy(y_true, y_pred):
    return accuracy_score(y_true, y_pred)


def compute_all_metrics(y_true, y_pred, labels):
    return {
        "macro_f1": macro_f1(
            y_true,
            y_pred,
            labels,
        ),
        "weighted_f1": weighted_f1(
            y_true,
            y_pred,
            labels,
        ),
        "accuracy": accuracy(
            y_true,
            y_pred,
        ),
    }


# -----------------------------------------------------------------------------
# PER-CLASS METRICS (RQ3)
# -----------------------------------------------------------------------------

def per_class_f1(y_true, y_pred, labels=None):
    """
    Returns per-class F1 scores.

    Used for:
    - RQ3: "Which expectation types are hardest?"
   """

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )

    # ensure labels exist (important for interpretability)
    if labels is None:
        labels = np.unique(y_true)

    return {
        "labels": labels,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
    }


# -----------------------------------------------------------------------------
# CONFUSION MATRIX
# -----------------------------------------------------------------------------

def compute_confusion_matrix(y_true, y_pred, labels=None):
    """
    Raw confusion matrix (for evaluation layer / plots).
    """
    return confusion_matrix(y_true, y_pred, labels=labels)


# -----------------------------------------------------------------------------
# DOMAIN SHIFT METRIC (ΔF1)
# -----------------------------------------------------------------------------

def delta_f1(synthetic_f1, real_f1):
    """
    Core generalisation metric used in thesis.

    Real - Synthetic

    Negative = lower performance on the real-world resource
    """
    return real_f1 - synthetic_f1


