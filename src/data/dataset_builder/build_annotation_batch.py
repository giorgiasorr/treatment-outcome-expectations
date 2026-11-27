"""Create paired annotation workbooks from the real-world candidate pool.

The selected posts are shuffled reproducibly and written to separate files for
the two annotators, together with a CSV backup.
"""

import pandas as pd
import os
from openpyxl import load_workbook
from openpyxl.worksheet.datavalidation import DataValidation

# -----------------------------------------------------------------------------
# PATH SETUP
# -----------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Project root
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", "..", ".."))

# Central data directory
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# Paths
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
OUTPUT_DIR = os.path.join(DATA_DIR, "annotations", "batches")
BACKUP_DIR = os.path.join(DATA_DIR, "backups")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(BACKUP_DIR, exist_ok=True)

# Input file
input_path = os.path.join(PROCESSED_DIR, "annotation_master_pool.csv")

# -----------------------------------------------------------------------------
# LOAD MASTER POOL
# -----------------------------------------------------------------------------
df = pd.read_csv(input_path)

print("Master pool size:", len(df))

# -----------------------------------------------------------------------------
# CONFIG: SELECT BATCH SIZE
# -----------------------------------------------------------------------------
BATCH_SIZE = 500   # change into 220, 350, 500, etc.

df = df.sample(frac=1, random_state=42).reset_index(drop=True)
annotation_sample = df.iloc[:BATCH_SIZE]

print("Batch size:", len(annotation_sample))

# -----------------------------------------------------------------------------
# CLEANUP / RENAMING
# -----------------------------------------------------------------------------
annotation_sample = annotation_sample.rename(columns={
    "post": "post_text",
})

# -----------------------------------------------------------------------------
# ID 
# -----------------------------------------------------------------------------
annotation_sample.insert(0, "id", range(1, len(annotation_sample) + 1))

# -----------------------------------------------------------------------------
# ANNOTATION FIELDS
# -----------------------------------------------------------------------------
annotation_sample["expectation_text"] = ""
annotation_sample["is_expectation"] = ""
annotation_sample["outcome_type"] = ""
annotation_sample["certainty"] = ""
annotation_sample["temporal"] = ""
annotation_sample["source"] = ""
annotation_sample["annotator_notes"] = ""

# -----------------------------------------------------------------------------
# COLUMN ORDER
# -----------------------------------------------------------------------------
annotation_sample = annotation_sample[
    [   "id",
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
# SAVE FILES
# -----------------------------------------------------------------------------
file_1 = os.path.join(OUTPUT_DIR, f"annotation_batch_{BATCH_SIZE}_annotator1.xlsx")
file_2 = os.path.join(OUTPUT_DIR, f"annotation_batch_{BATCH_SIZE}_annotator2.xlsx")

annotation_sample.to_excel(file_1, index=False)
annotation_sample.to_excel(file_2, index=False)

print("Files created.")

# -----------------------------------------------------------------------------
# CSV BACKUP (REPRODUCIBILITY)
# -----------------------------------------------------------------------------
csv_backup = os.path.join(
    BACKUP_DIR,
    f"annotation_batch_{BATCH_SIZE}_v1.csv"
)

annotation_sample.to_csv(csv_backup, index=False)

print("CSV backup created:", csv_backup)

# -----------------------------------------------------------------------------
# VALIDATION 
# -----------------------------------------------------------------------------
def add_dropdowns(path):
    wb = load_workbook(path)
    ws = wb.active

    def add_dropdown(col, formula):
        dv = DataValidation(type="list", formula1=formula, allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(col)

    n = len(annotation_sample) + 1

    add_dropdown(f"E2:E{n}", '"yes,no"')
    add_dropdown(f"F2:F{n}", '"positive,negative,neutral"')
    add_dropdown(f"G2:G{n}", '"low,medium,high"')
    add_dropdown(f"H2:H{n}", '"prospective,retrospective"')
    add_dropdown(f"I2:I{n}", '"professional,personal,self-efficacy,social,media,cultural,not specified"')

    wb.save(path)


add_dropdowns(file_1)
add_dropdowns(file_2)



print("Annotation batch ready:", file_1)
