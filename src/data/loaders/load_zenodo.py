"""Load, harmonise, and clean the Reddit Mental Health Dataset files.

The source CSV files are combined, normalised to the shared post structure,
and written to the interim-data directory.
"""

import pandas as pd
import glob
import os
import re
import csv

# -----------------------------------------------------------------------------
# PATHS
# -----------------------------------------------------------------------------
# Base directory of this script 
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Project root (go up from src/... to project/)
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", "..", ".."))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# Raw Zenodo data folder (multiple CSVs expected)
RAW_DIR = os.path.join(DATA_DIR, "raw", "zenodo")

# Output folder for cleaned dataset
OUTPUT_DIR = os.path.join(DATA_DIR, "interim")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------------------------------------------------------
# LOAD DATA
# -----------------------------------------------------------------------------

# Stores malformed rows for debugging / transparency
bad_lines = []

def log_bad(line):
    # Called automatically by pandas when a row cannot be parsed
    bad_lines.append(line)
    return None

# Find all CSV files in Zenodo folder
files = glob.glob(os.path.join(RAW_DIR, "*.csv"))

dfs = []

for f in files:
    try:
        df = pd.read_csv(
            f,
            engine="python",
            on_bad_lines=log_bad, # captures malformed rows instead of crashing
            quoting=csv.QUOTE_MINIMAL,
            escapechar="\\"
        )
        dfs.append(df)

    except Exception as e:  # skip corrupted files instead of stopping pipeline
        print(f"Skipping file {f} due to error: {e}") 

# Combine all files into single dataset
data = pd.concat(dfs, ignore_index=True)

print("Loaded posts:", len(data))
print("Malformed rows skipped:", len(bad_lines))

# -----------------------------------------------------------------------------
# CLEAN TEXT
# -----------------------------------------------------------------------------

def clean_text(text):
    """
    Basic normalization for Reddit-style text:
    - handles missing values
    - removes HTML artifacts
    - removes invisible unicode characters
    - normalizes whitespace
    """

    if pd.isna(text):
        return ""

    text = str(text)

    # common HTML artifact in Reddit dump
    text = text.replace("&amp;", "&")

    # remove broken encoding marker
    text = text.replace("#x200B", "")

    # remove zero-width and invisible unicode characters
    text = re.sub(r"[\u200B-\u200D\uFEFF]", "", text)

    # collapse multiple spaces into single space
    text = re.sub(r"\s+", " ", text)

    return text.strip()

# -----------------------------------------------------------------------------
# RISK FILTER
# -----------------------------------------------------------------------------

# lightweight keyword filter for self-harm content (excluded for ethical reasons)
risk_keywords = ["suicide", "kill myself", "end my life", "overdose", "self harm"]

def is_risk(text):
    t = text.lower()
    return any(w in t for w in risk_keywords)

# apply cleaning first, then filtering
data["post"] = data["post"].apply(clean_text)

# remove high-risk content early in pipeline
data = data[~data["post"].apply(is_risk)]


# -----------------------------------------------------------------------------
# METADATA FEATURES 
# -----------------------------------------------------------------------------

# remove empty posts after cleaning
data = data[data["post"].str.len() > 0]

data["n_words"] = data["post"].apply(lambda x: len(x.split()))

# keep original row index for traceability
data = data.reset_index(drop=True)
data["source_id"] = data.index

# -----------------------------------------------------------------------------
# CREATE CLEAN POST ID
# -----------------------------------------------------------------------------

data["post_id"] = [f"zenodo_{i}" for i in range(len(data))]

# -----------------------------------------------------------------------------
# NORMALISE OUTPUT STRUCTURE
# -----------------------------------------------------------------------------

data_clean = pd.concat([
    data["post_id"],  # Already assigned earlier
    data["source_id"],
    data["subreddit"],
    data["date"],
    data["post"],
    data["n_words"]
], axis=1)

# Ensure DataFrame is not fragmented
data_clean = data_clean.copy()

print("Cleaned posts:", len(data_clean))

# -----------------------------------------------------------------------------
# SAVE OUTPUT
# -----------------------------------------------------------------------------

output_path = os.path.join(OUTPUT_DIR, "zenodo_clean.csv")

# Ensure internal quotes are escaped and all fields are quoted
data_clean.to_csv(output_path, index=False, encoding="utf-8", quoting=csv.QUOTE_ALL, escapechar="\\")

print(f"Saved: {output_path}")
