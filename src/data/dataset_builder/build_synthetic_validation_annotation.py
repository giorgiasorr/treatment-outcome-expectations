"""
build_synthetic_validation_annotation.py

Purpose:
--------
Create a blind manual annotation file for validating
LLM-generated synthetic annotations.

The original LLM labels are intentionally removed
to avoid annotation bias.

Workflow:
---------
synthetic test.csv
        |
        v
blind annotation file
        |
        v
human gold annotations
        |
        v
comparison with original LLM annotations
"""


import os
import json
import pandas as pd
from datetime import datetime
from openpyxl import load_workbook
from openpyxl.worksheet.datavalidation import DataValidation


# -----------------------------------------------------------------------------
# PATH SETUP
# -----------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = os.path.abspath(
    os.path.join(BASE_DIR, "..", "..", "..")
)


DATA_DIR = os.path.join(
    PROJECT_ROOT,
    "data"
)


# Input synthetic test split
INPUT_PATH = os.path.join(
    DATA_DIR,
    "processed",
    "classification_splits",
    "test.csv"
)


# Output directory
OUTPUT_DIR = os.path.join(
    DATA_DIR,
    "annotations",
    "synthetic_validation"
)


os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# Output files

OUTPUT_XLSX = os.path.join(
    OUTPUT_DIR,
    "synthetic_test_for_manual_annotation.xlsx"
)


OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    "synthetic_test_for_manual_annotation.csv"
)


METADATA_PATH = os.path.join(
    OUTPUT_DIR,
    "metadata.json"
)



# -----------------------------------------------------------------------------
# LOAD DATA
# -----------------------------------------------------------------------------

print("\n-----------------------------")
print("LOADING SYNTHETIC TEST SET")
print("-----------------------------")


df = pd.read_csv(
    INPUT_PATH,
    encoding="utf-8"
)


print("Loaded samples:", len(df))

print("\nColumns:")
print(df.columns.tolist())



# -----------------------------------------------------------------------------
# CHECK REQUIRED COLUMNS
# -----------------------------------------------------------------------------

required_columns = [
    "post_id",
    "subreddit",
    "strategy",
    "post_text",
    "expectation_text",
    "outcome_type",
    "certainty",
    "temporal",
    "source",
    "dataset_type"
]


missing = [
    c for c in required_columns
    if c not in df.columns
]


if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )



# -----------------------------------------------------------------------------
# CREATE BLIND ANNOTATION DATASET
# -----------------------------------------------------------------------------


annotation_df = df[
    [
        "post_id",
        "subreddit",
        "strategy",
        "post_text",
        "expectation_text",
        "dataset_type"
    ]
].copy()



# -----------------------------------------------------------------------------
# CREATE ANNOTATION IDENTIFIERS
# -----------------------------------------------------------------------------

"""
Each expectation instance receives a readable identifier.

The identifier consists of:

    post_id + expectation number within that post

Examples:

    post_id_1
    post_id_2
    post_id_3

The numbering follows the order of rows in the input test split.
"""

expectation_numbers = (
    annotation_df
    .groupby(
        "post_id",
        sort=False
    )
    .cumcount()
    .add(1)
)

annotation_df.insert(
    0,
    "annotation_id",
    annotation_df["post_id"].astype(str)
    + "_"
    + expectation_numbers.astype(str)
)

# -----------------------------------------------------------------------------
# VALIDATE ANNOTATION IDENTIFIERS
# -----------------------------------------------------------------------------

if annotation_df["annotation_id"].duplicated().any():

    duplicate_ids = annotation_df.loc[
        annotation_df["annotation_id"].duplicated(
            keep=False
        ),
        [
            "annotation_id",
            "post_id",
            "expectation_text"
        ]
    ]

    raise ValueError(
        "Duplicate annotation IDs were generated:\n"
        f"{duplicate_ids.to_string(index=False)}"
    )


if annotation_df["annotation_id"].isna().any():
    raise ValueError(
        "Missing annotation IDs were generated."
    )


print(
    "Unique annotation IDs:",
    annotation_df["annotation_id"].nunique()
)

# -----------------------------------------------------------------------------
# EMPTY HUMAN ANNOTATION FIELDS
# -----------------------------------------------------------------------------

"""
These columns are intentionally empty.

The original LLM annotations are removed to prevent
annotation bias.

The human annotator will independently decide:

- whether the extracted span is actually an expectation
- the correct classification labels
- whether the span requires correction
"""


annotation_df["is_expectation"] = ""

annotation_df["outcome_type"] = ""

annotation_df["certainty"] = ""

annotation_df["temporal"] = ""

annotation_df["source"] = ""

annotation_df["status"] = ""

annotation_df["annotation_action"] = ""

annotation_df["annotator_notes"] = ""



# -----------------------------------------------------------------------------
# SAVE CSV VERSION
# -----------------------------------------------------------------------------

annotation_df.to_csv(
    OUTPUT_CSV,
    index=False
)



# -----------------------------------------------------------------------------
# SAVE EXCEL ANNOTATION VERSION
# -----------------------------------------------------------------------------

annotation_df.to_excel(
    OUTPUT_XLSX,
    index=False
)



# -----------------------------------------------------------------------------
# ADD EXCEL DROPDOWN VALIDATION
# -----------------------------------------------------------------------------

wb = load_workbook(
    OUTPUT_XLSX
)

ws = wb.active



outcome_validation = DataValidation(
    type="list",
    formula1='"positive,negative,neutral"',
    allow_blank=True
)


certainty_validation = DataValidation(
    type="list",
    formula1='"low,medium,high"',
    allow_blank=True
)


temporal_validation = DataValidation(
    type="list",
    formula1='"prospective,retrospective"',
    allow_blank=True
)


source_validation = DataValidation(
    type="list",
    formula1='"professional,personal,self_efficacy,social,media,not_specified"',
    allow_blank=True
)

is_expectation_validation = DataValidation(
    type="list",
    formula1='"yes,no"',
    allow_blank=True
)


status_validation = DataValidation(
    type="list",
    formula1='"confirmed,wrong_span,not_an_expectation,missing_expectation,ambiguous"',
    allow_blank=True
)

annotation_action_validation = DataValidation(
    type="list",
    formula1='"keep,modify,remove,add_new"',
    allow_blank=True
)

for validation in [
    is_expectation_validation,
    outcome_validation,
    certainty_validation,
    temporal_validation,
    source_validation,
    status_validation,
    annotation_action_validation
]:

    ws.add_data_validation(validation)



n = len(annotation_df)+1



# Columns:

# A annotation_id
# B post_id
# C subreddit
# D strategy
# E post_text
# F expectation_text
# G dataset_type
# H is_expectation
# I outcome_type
# J certainty
# K temporal
# L source
# M status
# N annotation_action
# O annotator_notes


is_expectation_validation.add(
    f"H2:H{n}"
)


outcome_validation.add(
    f"I2:I{n}"
)


certainty_validation.add(
    f"J2:J{n}"
)


temporal_validation.add(
    f"K2:K{n}"
)


source_validation.add(
    f"L2:L{n}"
)


status_validation.add(
    f"M2:M{n}"
)

annotation_action_validation.add(
    f"N2:N{n}"
)

wb.save(
    OUTPUT_XLSX
)



# -----------------------------------------------------------------------------
# SAVE METADATA
# -----------------------------------------------------------------------------


metadata = {

    "creation_date":
        datetime.now().isoformat(),

    "input_file":
        INPUT_PATH,

    "output_file":
        OUTPUT_XLSX,

    "number_of_samples":
        len(annotation_df),

    "purpose":
        "Blind human validation of synthetic LLM annotations",

    "removed_columns":
        [
            "outcome_type",
            "certainty",
            "temporal",
            "source"
        ],

    "annotation_fields":
        [
            "is_expectation",
            "outcome_type",
            "certainty",
            "temporal",
            "source",
            "status",
            "annotation_action",
            "annotator_notes"
        ],

    "id_strategy":
        "Annotation identifiers are generated as post_id plus a sequential expectation index based on row order within each post. For example, post_id_1, post_id_2, and post_id_3.",
    "note":
        "Original LLM annotations removed to prevent annotator bias."

}


with open(
    METADATA_PATH,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metadata,
        f,
        indent=4
    )



# -----------------------------------------------------------------------------
# FINAL CHECK
# -----------------------------------------------------------------------------


print("\n-----------------------------")
print("ANNOTATION FILE CREATED")
print("-----------------------------")


print(
    "Excel:",
    OUTPUT_XLSX
)

print(
    "CSV:",
    OUTPUT_CSV
)

print(
    "Metadata:",
    METADATA_PATH
)

print(
    "\nSamples ready for annotation:",
    len(annotation_df)
)