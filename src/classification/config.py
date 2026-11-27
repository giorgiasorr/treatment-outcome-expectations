"""
config.py

Central configuration for the classification experiments.

All methodological decisions for the thesis are defined here.
"""

from pathlib import Path

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"

SYNTHETIC_DATA_PATH = (
    DATA_DIR
    / "synthetic"
    / "processed"
    / "synthetic_expectations_v2.csv"
)

REAL_DATA_PATH = (
    DATA_DIR
    / "processed"
    / "final_real_world_test.csv"
)


PROCESSED_DIR = DATA_DIR / "processed"

SPLIT_DIR = PROCESSED_DIR / "classification_splits"

SYNTHETIC_GOLD_PATH = PROCESSED_DIR / "synthetic_test_gold.csv"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

LOGREG_DIR = CHECKPOINT_DIR / "logreg"

ROBERTA_DIR = CHECKPOINT_DIR / "roberta"

RESULTS_DIR = PROJECT_ROOT / "results" / "classification"

TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORTS_DIR = RESULTS_DIR / "reports"

# -----------------------------------------------------------------------------
# Randomness / Reproducibility
# -----------------------------------------------------------------------------

SEED = 42

# -----------------------------------------------------------------------------
# Data split
# -----------------------------------------------------------------------------

TRAIN_SIZE = 0.70
VALID_SIZE = 0.15
TEST_SIZE = 0.15

# Stratify using this label
STRATIFY_COLUMN = "outcome_type"

# -----------------------------------------------------------------------------
# Input representation
# -----------------------------------------------------------------------------

TEXT_COLUMN = "input_text"

POST_COLUMN = "post_text"

POST_ID_COLUMN = "post_id"

EXPECTATION_COLUMN = "expectation_text"

# -----------------------------------------------------------------------------
# Classification tasks
# -----------------------------------------------------------------------------

TASKS = [
    "outcome_type",
    "certainty",
    "temporal",
    "source",
]

LABELS = {
    "outcome_type": [
        "positive",
        "negative",
        "neutral",
    ],
    "certainty": [
        "low",
        "medium",
        "high",
    ],
    "temporal": [
        "prospective",
        "retrospective",
    ],
    "source": [
        "professional",
        "personal",
        "self_efficacy",
        "social",
        "media",
        "not_specified",
    ],
}

# -----------------------------------------------------------------------------
# TF-IDF parameters
# -----------------------------------------------------------------------------

TFIDF_PARAMS = {

    # convert to lowercase
    "lowercase": True,

    # unigrams + bigrams
    "ngram_range": (1, 2),

    # ignore extremely rare terms
    "min_df": 2,

    # ignore extremely common terms
    "max_df": 0.95,

    # logarithmic tf scaling
    "sublinear_tf": True,

    # vocabulary limit
    "max_features": 20000,
}

# -----------------------------------------------------------------------------
# Logistic Regression parameters
# -----------------------------------------------------------------------------


LOGREG_PARAMS = {

    "solver": "lbfgs",

    "max_iter": 1000,

    "C": 1.0,

    "class_weight": "balanced",

    "random_state": SEED,

}

# -----------------------------------------------------------------------------
# RoBERTa parameters
# -----------------------------------------------------------------------------

ROBERTA_MODEL_NAME = "roberta-base"

MAX_LENGTH = 256

BATCH_SIZE = 16

LEARNING_RATE = 2e-5

WEIGHT_DECAY = 0.01

NUM_EPOCHS = 5

EARLY_STOPPING_PATIENCE = 2

WARMUP_RATIO = 0.10

USE_CLASS_WEIGHTS = True

# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------

PRIMARY_METRIC = "macro_f1"

SECONDARY_METRICS = [
    "accuracy",
    "weighted_f1",
]

SAVE_CONFUSION_MATRICES = True

SAVE_CLASSIFICATION_REPORTS = True

# -----------------------------------------------------------------------------
# Output files
# -----------------------------------------------------------------------------
GENERALIZATION_TABLE = (
    TABLES_DIR / "generalization_results.csv"
)

SUMMARY_TABLE = (
    TABLES_DIR / "classification_summary.csv"
)

# -----------------------------------------------------------------------------
# Create required directories automatically
# -----------------------------------------------------------------------------


for directory in [
    PROCESSED_DIR,
    SPLIT_DIR,
    LOGREG_DIR,
    ROBERTA_DIR,
    TABLES_DIR,
    FIGURES_DIR,
    REPORTS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)