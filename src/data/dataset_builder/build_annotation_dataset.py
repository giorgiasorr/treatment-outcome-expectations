"""Create paired annotation workbooks from the filtered candidate posts.

The script uses stratified sampling across retrieval-score bins and source
communities, then adds the fields used during manual annotation.
"""

import pandas as pd
import os
from openpyxl import load_workbook
from openpyxl.worksheet.datavalidation import DataValidation
import shutil


# -----------------------------------------------------------------------------
# PATH SETUP
# -----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", "..", ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
OUTPUT_DIR = os.path.join(DATA_DIR, "annotations")
BACKUP_DIR = os.path.join(DATA_DIR, "backups")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(BACKUP_DIR, exist_ok=True)

input_path = os.path.join(PROCESSED_DIR, "posts_filtered.csv")

# -----------------------------------------------------------------------------
# LOAD DATA
# -----------------------------------------------------------------------------
df = pd.read_csv(input_path)

#print(df.columns)

print("Total candidate sentences:", len(df))

# Inspect score distribution (debug)
#print(df["score"].describe())
#print(df["score"].value_counts().head(10))

# -----------------------------------------------------------------------------
# BINNING (STRATIFICATION STEP)
# -----------------------------------------------------------------------------
# Quantile binning for stratified sampling across score distribution
# duplicates="drop" handles repeated scores that would otherwise break binning
df["score_bin"] = pd.qcut(df["score"], q=5, labels=False, duplicates="drop") #5 bins -> trade-off between granularity and sufficient sample size per bin

# Alternative version (used if duplicate values break qcut)
# df["score_bin"] = pd.qcut(df["score"], q=5, labels=False, duplicates="drop")

# -----------------------------------------------------------------------------
# SAMPLING STRATEGY (TARGET = 400)
# -----------------------------------------------------------------------------
# Stratified sampling across (score_bin × subreddit)
# Ensures diversity while controlling final dataset size.

TARGET_SIZE = 220

# create strata
groups = df.groupby(["score_bin", "subreddit"], group_keys=False)

# approximate equal allocation per group
per_group = max(1, TARGET_SIZE // len(groups))

annotation_sample = (
    df.groupby(["score_bin", "subreddit"], group_keys=False)
    .apply(lambda x: x.sample(n=min(len(x), per_group), random_state=42))
    .reset_index(drop=True)
)

# adjust to exact target size
if len(annotation_sample) > TARGET_SIZE:
    annotation_sample = annotation_sample.sample(n=TARGET_SIZE, random_state=42)

elif len(annotation_sample) < TARGET_SIZE:
    remaining = df.drop(annotation_sample.index, errors="ignore")
    extra = remaining.sample(
        n=TARGET_SIZE - len(annotation_sample),
        random_state=42
    )
    annotation_sample = pd.concat([annotation_sample, extra], ignore_index=True)

# -----------------------------------------------------------------------------
# COLUMN CLEANUP / RENAMING
# -----------------------------------------------------------------------------
# Rename columns for clearer annotation interface
annotation_sample = annotation_sample.rename(columns={
    "post": "post_text",
})

# -----------------------------------------------------------------------------
# CREATE UNIQUE ID
# -----------------------------------------------------------------------------
annotation_sample.insert(0, "id", range(1, len(annotation_sample) + 1))

# -----------------------------------------------------------------------------
# ANNOTATION FIELDS
# -----------------------------------------------------------------------------
# Pre-create empty annotation columns for manual labeling in Excel
annotation_sample["expectation_text"] = ""
annotation_sample["is_expectation"] = ""
annotation_sample["outcome_type"] = ""
annotation_sample["certainty"] = ""
annotation_sample["temporal"] = ""
annotation_sample["source"] = ""
annotation_sample["annotator_notes"] = ""

# Reorder columns for annotation clarity
annotation_sample = annotation_sample[
    [
        "id",
        "post_id",
        "post_text",
        "expectation_text",
        "is_expectation",
        "outcome_type",
        "certainty",
        "temporal",
        "source",
        "annotator_notes"
    ]
]


# -----------------------------------------------------------------------------
# SAVE ANNOTATION FILES
# -----------------------------------------------------------------------------
output_path = os.path.join(OUTPUT_DIR, "annotation_dataset_annotator1.xlsx")
annotation_sample.to_excel(output_path, index=False)

# Create identical copy for second annotator (inter-annotator agreement)
annotator2_path = os.path.join(OUTPUT_DIR, "annotation_dataset_annotator2.xlsx")
shutil.copy(output_path, annotator2_path)

print("Files created.")

# -----------------------------------------------------------------------------
# EXCEL DROPDOWN VALIDATION
# -----------------------------------------------------------------------------
wb = load_workbook(output_path)
ws = wb.active

# Define controlled label sets for annotation consistency
is_expectation = DataValidation(
    type="list",
    formula1='"yes,no"',
    allow_blank=True
)

outcome_type = DataValidation(
    type="list",
    formula1='"positive,negative,neutral"',
    allow_blank=True
)

certainty = DataValidation(
    type="list",
    formula1='"low,medium,high"',
    allow_blank=True
)

temporal = DataValidation(
    type="list",
    formula1='"prospective,retrospective"',
    allow_blank=True
)

source = DataValidation(
    type="list",
    formula1='"professional,personal,self-efficacy,social,media,cultural,not specified"',
    allow_blank=True
)

# Attach validation rules to worksheet
for dv in [is_expectation, outcome_type, certainty, temporal, source]:
    ws.add_data_validation(dv)

# -----------------------------------------------------------------------------
# APPLY VALIDATION TO COLUMNS
# -----------------------------------------------------------------------------
# Excel rows start at 2 (row 1 = header)
n = len(annotation_sample) + 1

is_expectation.add(f"E2:E{n}")
outcome_type.add(f"F2:F{n}")
certainty.add(f"G2:G{n}")
temporal.add(f"H2:H{n}")
source.add(f"I2:I{n}")

wb.save(output_path)

# -----------------------------------------------------------------------------
# BACKUP FOR REPRODUCIBILITY
# -----------------------------------------------------------------------------
backup_path = os.path.join(BACKUP_DIR, "annotation_sample_v1.csv")  # For thesis reproducibility
annotation_sample.to_csv(backup_path, index=False)

print("Annotation file with dropdowns created.")
