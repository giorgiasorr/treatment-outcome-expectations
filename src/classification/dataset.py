"""
dataset.py

Loads synthetic + real datasets,
builds input representations,
and creates reproducible stratified splits.

This is the SINGLE source of truth for all classification experiments.
"""

import json
import random
import numpy as np
import pandas as pd

from pathlib import Path

from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

from src.classification.config import ( 
    SEED,
    SYNTHETIC_DATA_PATH,
    REAL_DATA_PATH,
    SPLIT_DIR,
    POST_COLUMN,
    POST_ID_COLUMN,
    EXPECTATION_COLUMN,
    TASKS,
    LABELS,
)

# -----------------------------------------------------------------------------
# Reproducibility
# -----------------------------------------------------------------------------

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)


set_seed(SEED)


# -----------------------------------------------------------------------------
# Load datasets
# -----------------------------------------------------------------------------

def load_synthetic_data():
    df = pd.read_csv(SYNTHETIC_DATA_PATH)
    df["dataset_type"] = "synthetic"
    return df


def load_real_data():
    df = pd.read_csv(REAL_DATA_PATH)
    df["dataset_type"] = "real"
    return df


def load_all_synthetic():
    return load_synthetic_data()


# -----------------------------------------------------------------------------
# Input formatting
# -----------------------------------------------------------------------------

def build_input_text(row):
    """
    Unified input format for BOTH LR and RoBERTa
    """

    post = str(row[POST_COLUMN]).strip()
    exp = str(row[EXPECTATION_COLUMN]).strip()

    return f"POST:\n{post}\n\nEXPECTATION:\n{exp}"


def prepare_dataframe(df):
    """
    Creates the unified model input.

    This function is the ONLY place where input_text
    should be created for training/evaluation.
    """

    df = df.copy()

    if "input_text" not in df.columns:
        df["input_text"] = df.apply(build_input_text, axis=1)

    return df


# -----------------------------------------------------------------------------
# Multilabel encoding for stratification
# -----------------------------------------------------------------------------

def build_multilabel_matrix(df):
    """
    Creates multilabel representation for stratification.

    Input:
        Post-level dataframe where each row represents a post
        and contains aggregated labels.

    Output:
        Binary matrix for iterative multilabel stratification.
    """

    label_maps = {}

    # Create label index maps
    for task in TASKS:

        labels = LABELS[task]

        label_maps[task] = {
            label: i
            for i, label in enumerate(labels)
        }


    matrix = []


    for _, row in df.iterrows():

        vector = []

        for task in TASKS:

            labels_present = row[task]

            task_vector = np.zeros(
                len(label_maps[task])
            )


            for label in labels_present:

                idx = label_maps[task][label]
                task_vector[idx] = 1


            vector.extend(task_vector)


        matrix.append(vector)


    return np.array(matrix), label_maps


# -----------------------------------------------------------------------------
# Split creation
# -----------------------------------------------------------------------------

def create_post_level_labels(df):
    """
    Aggregates expectation-level labels into post-level labels.

    Each post receives the union of all labels
    appearing in its expectations.

    Used only for stratification.
    """

    aggregation = {}

    for task in TASKS:

        aggregation[task] = (
            df.groupby(POST_ID_COLUMN)[task]
            .apply(lambda x: list(set(x)))
        )


    post_df = pd.DataFrame(aggregation)

    post_df = post_df.reset_index()

    return post_df

def create_splits(df):
    """
    Leakage-free multilabel stratified split.

    Split by post_id to prevent leakage.

    All expectations from the same post
    stay in the same split, while preserving multilabel distributions.

    Iterative multilabel stratified split:
    70% train, 15% val, 15% test
    """

    df = df.copy()

    # -----------------------------------------------------------------------------
    # Create post-level dataframe
    # -----------------------------------------------------------------------------

    post_df = create_post_level_labels(df)

    print("\nPost-level labels after aggregation:")
    print(post_df[TASKS].head())

    # Build multilabel representation
    # for each post
    Y, label_maps = build_multilabel_matrix(post_df)


    post_ids = np.array(
    post_df[POST_ID_COLUMN].tolist()
)


    # -----------------------------------------------------------------------------
    # Train / temporary split
    # -----------------------------------------------------------------------------

    msss1 = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=SEED
    )


    train_idx, temp_idx = next(
        msss1.split(post_ids, Y)
    )


    train_posts = post_ids[train_idx]
    temp_posts = post_ids[temp_idx]


    # -----------------------------------------------------------------------------
    # Validation / test split
    # -----------------------------------------------------------------------------

    Y_temp = Y[temp_idx]


    msss2 = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=SEED
    )


    val_idx, test_idx = next(
        msss2.split(temp_posts, Y_temp)
    )


    val_posts = temp_posts[val_idx]
    test_posts = temp_posts[test_idx]


    # -----------------------------------------------------------------------------
    # Assign expectation rows
    # -----------------------------------------------------------------------------

    train_df = (
        df[df[POST_ID_COLUMN].isin(train_posts)]
        .reset_index(drop=True)
    )

    val_df = (
        df[df[POST_ID_COLUMN].isin(val_posts)]
        .reset_index(drop=True)
    )

    test_df = (
        df[df[POST_ID_COLUMN].isin(test_posts)]
        .reset_index(drop=True)
    )


    return train_df, val_df, test_df, label_maps

# -----------------------------------------------------------------------------
# Split leakage verification
# -----------------------------------------------------------------------------

def check_split_leakage(train_df, val_df, test_df):
    """
    Verifies that no post_id appears in multiple splits.
    """

    train_posts = set(train_df[POST_ID_COLUMN])
    val_posts = set(val_df[POST_ID_COLUMN])
    test_posts = set(test_df[POST_ID_COLUMN])

    print(
        "Train/Val overlap:",
        len(train_posts & val_posts)
    )

    print(
        "Train/Test overlap:",
        len(train_posts & test_posts)
    )

    print(
        "Val/Test overlap:",
        len(val_posts & test_posts)
    )

# -----------------------------------------------------------------------------
# Save splits for reproducibility
# -----------------------------------------------------------------------------

def save_splits(train_df, val_df, test_df, output_dir=SPLIT_DIR):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)


# -----------------------------------------------------------------------------
# Save split indices (IMPORTANT for reproducibility)
# -----------------------------------------------------------------------------

def save_indices(train_df, val_df, test_df, output_dir=SPLIT_DIR):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    indices = {
        "train_post_ids": train_df[POST_ID_COLUMN].unique().tolist(),
        "val_post_ids": val_df[POST_ID_COLUMN].unique().tolist(),
        "test_post_ids": test_df[POST_ID_COLUMN].unique().tolist(),
    }

    with open(output_dir / "split_indices.json", "w") as f:
        json.dump(indices, f, indent=2)


# -----------------------------------------------------------------------------
# Main pipeline
# -----------------------------------------------------------------------------

def build_dataset():

    df = load_all_synthetic()
    df = prepare_dataframe(df)

    train_df, val_df, test_df, label_maps = create_splits(df)

    check_split_leakage(
        train_df,
        val_df,
        test_df
    )

    save_splits(train_df, val_df, test_df)
    save_indices(train_df, val_df, test_df)

    return train_df, val_df, test_df, label_maps


# -----------------------------------------------------------------------------
# Real dataset loader (NO SPLIT)
# -----------------------------------------------------------------------------

def load_real_dataset():
    df = load_real_data()
    df = prepare_dataframe(df)
    return df


# -----------------------------------------------------------------------------
# Debug entry
# -----------------------------------------------------------------------------

if __name__ == "__main__":

    train, val, test, label_maps = build_dataset()

    print("Train:", len(train))
    print("Val:", len(val))
    print("Test:", len(test))