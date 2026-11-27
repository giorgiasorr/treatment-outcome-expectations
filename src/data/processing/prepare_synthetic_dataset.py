"""
prepare_synthetic_dataset.py

Purpose: Transforms the raw LLM-generated synthetic dataset into the final expectation-level dataset used for classifier training and evaluation.

Pipeline:

Raw JSONL generation output
        |
        v
Flatten expectations
        |
        v
Schema validation
        |
        v
Label validation
        |
        v
Duplicate removal
        |
        v
Save processed dataset + reports


Input: data/synthetic/raw/exp_v1_20260706_152853/raw_dataset.jsonl


Outputs: 
data/synthetic/processed/

    synthetic_expectations_v1.csv
    preprocessing_report_v1.json
    rejected_rows_v1.csv


The classifier pipeline should NEVER consume the raw generation output.
It should only load the processed CSV generated here.

"""


import json
import hashlib
from pathlib import Path
from datetime import datetime

import pandas as pd


# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------


# Input raw generation file
INPUT_FILE = Path(
    "data/synthetic/raw/exp_v1_20260706_152853/raw_dataset.jsonl"
)


# Output directory
OUTPUT_DIR = Path(
    "data/synthetic/processed"
)


# Dataset version
DATASET_VERSION = "v2"


# Output filenames
OUTPUT_DATASET = (
    OUTPUT_DIR /
    f"synthetic_expectations_{DATASET_VERSION}.csv"
)

OUTPUT_REPORT = (
    OUTPUT_DIR /
    f"preprocessing_report_{DATASET_VERSION}.json"
)

OUTPUT_REJECTED = (
    OUTPUT_DIR /
    f"rejected_rows_{DATASET_VERSION}.csv"
)



# -----------------------------------------------------------------------------
# EXPECTED SCHEMA
# -----------------------------------------------------------------------------


REQUIRED_COLUMNS = [
    "post_id",
    "subreddit",
    "strategy",
    "post_text",
    "expectation_text",
    "outcome_type",
    "certainty",
    "temporal",
    "source",
]


ALLOWED_LABELS = {

    "outcome_type": {
        "positive",
        "negative",
        "neutral"
    },

    "certainty": {
        "low",
        "medium",
        "high"
    },

    "temporal": {
        "prospective",
        "retrospective"
    },

    "source": {
        "professional",
        "personal",
        "self_efficacy",
        "social",
        "media",
        "not_specified"
    }
}



# -----------------------------------------------------------------------------
# UTILITY FUNCTIONS
# -----------------------------------------------------------------------------


def calculate_file_hash(filepath):
    """
    Calculates SHA256 fingerprint of the final dataset.

    This allows exact identification of the dataset version
    used in experiments.
    """

    sha256 = hashlib.sha256()

    with open(filepath, "rb") as f:
        for chunk in iter(
            lambda: f.read(4096),
            b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()



def load_jsonl(filepath):
    """
    Loads JSONL generation output.

    Each line corresponds to one generated post.
    """

    records = []

    with open(filepath, "r", encoding="utf-8") as f:

        for line_number, line in enumerate(f, start=1):

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError:

                print(
                    f"Warning: Could not parse line {line_number}"
                )

    return records



# -----------------------------------------------------------------------------
# STEP 1
# FLATTEN EXPECTATIONS
# -----------------------------------------------------------------------------


def flatten_dataset(posts):
    """
    Converts post-level data into expectation-level instances.

    Example:

        Post A
            Expectation 1
            Expectation 2


    becomes:

        Row 1
        Row 2

    The post text is repeated because it is part
    of the classifier input.
    """

    flattened = []

    for post in posts:

        expectations = post.get(
            "expectations",
            []
        )

        for expectation in expectations:

            labels = expectation.get(
                "labels",
                {}
            )

            row = {

                "post_id":
                    post.get("post_id"),

                "subreddit":
                    post.get("subreddit"),

                "strategy":
                    post.get("strategy"),

                "post_text":
                    post.get("post_text"),

                "expectation_text":
                    expectation.get(
                        "expectation_text"
                    ),

                "outcome_type":
                    labels.get(
                        "outcome_type"
                    ),

                "certainty":
                    labels.get(
                        "certainty"
                    ),

                "temporal":
                    labels.get(
                        "temporal"
                    ),

                "source":
                    labels.get(
                        "source"
                    )
            }


            flattened.append(row)


    return pd.DataFrame(flattened)



# -----------------------------------------------------------------------------
# STEP 2
# VALIDATION
# -----------------------------------------------------------------------------


def validate_rows(df):
    """
    Validates:

    - missing fields
    - invalid labels
    - empty text fields

    Returns:

        valid dataframe
        rejected dataframe
    """

    rejected = []


    for index, row in df.iterrows():

        reason = None


        # -----------------------------------------------------------------------------
        # Missing columns
        # -----------------------------------------------------------------------------

        for col in REQUIRED_COLUMNS:

            if pd.isna(row[col]):

                reason = (
                    f"missing_{col}"
                )

                break


        # -----------------------------------------------------------------------------
        # Empty text
        # -----------------------------------------------------------------------------

        if reason is None:

            if not str(row["post_text"]).strip():

                reason = "empty_post_text"


            elif not str(
                row["expectation_text"]
            ).strip():

                reason = "empty_expectation_text"



        # -----------------------------------------------------------------------------
        # Invalid labels
        # -----------------------------------------------------------------------------

        if reason is None:

            for label_col, allowed in ALLOWED_LABELS.items():

                if row[label_col] not in allowed:

                    reason = (
                        f"invalid_{label_col}"
                    )

                    break



        if reason:

            rejected_row = row.to_dict()

            rejected_row["rejection_reason"] = reason

            rejected.append(rejected_row)



    rejected_df = pd.DataFrame(rejected)


    valid_df = df.drop(
        index=rejected_df.index,
        errors="ignore"
    )


    return (
        valid_df.reset_index(drop=True),
        rejected_df.reset_index(drop=True)
    )

# -----------------------------------------------------------------------------
# STEP 3
# LABEL NORMALIZATION
# -----------------------------------------------------------------------------

def normalize_labels(df):
    """
    Applies final annotation schema decisions.

    Cultural expectations are merged into social
    because the cultural class contains insufficient
    examples for reliable classification.
    """

    df = df.copy()

    cultural_count = (
        df["source"] == "cultural"
    ).sum()

    df["source"] = df["source"].replace({
        "cultural": "social"
    })

    print(
        f"Merged {cultural_count} cultural labels into social."
    )

    return df

# -----------------------------------------------------------------------------
# STEP 4
# DUPLICATE REMOVAL
# -----------------------------------------------------------------------------


def remove_duplicates(df):
    """
    Removes exact duplicate expectation instances.

    post_id is intentionally excluded.

    Two identical expectation examples from
    different generated posts are duplicates
    from a classifier perspective.
    """


    duplicate_columns = [

        "post_text",
        "expectation_text",
        "outcome_type",
        "certainty",
        "temporal",
        "source"

    ]


    before = len(df)


    df = df.drop_duplicates(
        subset=duplicate_columns
    )


    removed = before - len(df)


    return (
        df.reset_index(drop=True),
        removed
    )



# -----------------------------------------------------------------------------
# STEP 5
# REPORT GENERATION
# -----------------------------------------------------------------------------


def create_report(
        df,
        raw_posts,
        flattened_count,
        valid_count,
        rejected_df,
        duplicates_removed,
        final_file
):


    report = {

        "dataset_version":
            DATASET_VERSION,


        "creation_time":
            datetime.now().isoformat(),


        "source_file":
            str(INPUT_FILE),


        "dataset_hash":
            calculate_file_hash(
                final_file
            ),


        "statistics": {

            "generated_posts":
                len(raw_posts),

            "flattened_expectations":
                flattened_count,

            "valid_expectations":
                valid_count,

            "rejected_rows":
                len(rejected_df),

            "duplicates_removed":
                duplicates_removed,

            "final_dataset_size": len(df)

        },


        "label_distribution": {

            "outcome_type":
                df["outcome_type"]
                .value_counts()
                .to_dict(),

            "certainty":
                df["certainty"]
                .value_counts()
                .to_dict(),

            "temporal":
                df["temporal"]
                .value_counts()
                .to_dict(),

            "source":
                df["source"]
                .value_counts()
                .to_dict()

        },


        "strategy_distribution":
            df["strategy"]
            .value_counts()
            .to_dict(),


        "subreddit_distribution":
            df["subreddit"]
            .value_counts()
            .to_dict()

    }


    return report


# -----------------------------------------------------------------------------
# REPORT PRINTING
# -----------------------------------------------------------------------------
def print_report_summary(report):
    """
    Prints preprocessing report to terminal.

    This allows quick manual inspection after
    dataset generation without opening the JSON file.
    """


    print("\n")
    print("=" * 60)
    print("DATASET PREPROCESSING REPORT")
    print("=" * 60)


    print("\nDataset version:")
    print(report["dataset_version"])


    print("\nCreation time:")
    print(report["creation_time"])


    print("\nSource file:")
    print(report["source_file"])



    print("\n--- DATASET STATISTICS ---")

    for key, value in report["statistics"].items():

        print(
            f"{key}: {value}"
        )



    print("\n--- LABEL DISTRIBUTIONS ---")


    for label_name, distribution in report["label_distribution"].items():

        print(f"\n{label_name}:")

        for label, count in distribution.items():

            print(
                f"  {label}: {count}"
            )



    print("\n--- STRATEGY DISTRIBUTION ---")


    for strategy, count in report["strategy_distribution"].items():

        print(
            f"{strategy}: {count}"
        )



    print("\n--- SUBREDDIT DISTRIBUTION ---")


    for subreddit, count in report["subreddit_distribution"].items():

        print(
            f"{subreddit}: {count}"
        )


    print("\n")
    print("=" * 60)

# -----------------------------------------------------------------------------
# MAIN PIPELINE
# -----------------------------------------------------------------------------


def main():

    print("=" * 60)
    print("SYNTHETIC DATASET PREPARATION")
    print("=" * 60)


    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    # -----------------------------------------------------------------------------
    # Load raw dataset
    # -----------------------------------------------------------------------------

    print("\nLoading raw JSONL...")

    raw_posts = load_jsonl(
        INPUT_FILE
    )


    print(
        f"Generated posts: {len(raw_posts)}"
    )


    # -----------------------------------------------------------------------------
    # Flatten
    # -----------------------------------------------------------------------------

    print("\nFlattening expectations...")

    df = flatten_dataset(
        raw_posts
    )


    flattened_count = len(df)


    print(
        f"Expectation instances: {flattened_count}"
    )

    print("\nFlattened dataset preview:")
    print(df.head(3).to_string())

    # -----------------------------------------------------------------------------
    # Validate
    # -----------------------------------------------------------------------------

    print("\nValidating rows...")

    df, rejected_df = validate_rows(
        df
    )


    print(
        f"Valid rows: {len(df)}"
    )

    print(
        f"Rejected rows: {len(rejected_df)}"
    )

    if len(rejected_df) > 0:

        print("\nRejected row reasons:")

        print(
            rejected_df["rejection_reason"]
            .value_counts()
            .to_string()
        )

    else:

        print("\nNo rejected rows.")

    # -----------------------------------------------------------------------------
    # Normalize labels
    # -----------------------------------------------------------------------------

    print("\nNormalizing labels...")

    df = normalize_labels(df)

    # -----------------------------------------------------------------------------
    # Remove duplicates
    # -----------------------------------------------------------------------------

    print("\nRemoving duplicates...")

    df, duplicates_removed = remove_duplicates(
        df
    )


    print(
        f"Duplicates removed: {duplicates_removed}"
    )

    if duplicates_removed > 0:

        print("\nWarning: duplicate examples were removed.")

    else:

        print("\nNo duplicates detected.")

    # -----------------------------------------------------------------------------
    # Save dataset
    # -----------------------------------------------------------------------------

    print("\nSaving final dataset...")


    df.to_csv(
        OUTPUT_DATASET,
        index=False,
        encoding="utf-8"
    )

    print("\nFinal dataset preview:")
    print(df.head(5).to_string())

    if len(rejected_df) > 0:

        rejected_df.to_csv(
            OUTPUT_REJECTED,
            index=False,
            encoding="utf-8"
        )


    else:

        pd.DataFrame(
            columns=[
                *REQUIRED_COLUMNS,
                "rejection_reason"
            ]
        ).to_csv(
            OUTPUT_REJECTED,
            index=False
        )



    # -----------------------------------------------------------------------------
    # Report
    # -----------------------------------------------------------------------------


    report = create_report(
        df,
        raw_posts,
        flattened_count,
        len(df),
        rejected_df,
        duplicates_removed,
        OUTPUT_DATASET
    )


    with open(
        OUTPUT_REPORT,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=4
        )



    print("\nCompleted successfully.")

    print(
        f"Dataset saved: {OUTPUT_DATASET}"
    )

    print(
        f"Report saved: {OUTPUT_REPORT}"
    )

    print_report_summary(report)



if __name__ == "__main__":

    main()