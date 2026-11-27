"""Load and clean one ConvoKit subreddit corpus for downstream processing.

Run the script separately for the configured AskDocs and medical-advice
corpora. The cleaned posts are written to the interim-data directory.
"""

import os
import pandas as pd
import re
from convokit import Corpus
import csv

# -----------------------------------------------------------------------------
# PATHS
# -----------------------------------------------------------------------------
# Define base directory relative to script location

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", "..", ".."))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# Raw dataset location (ConvoKit export format)
RAW_DIR = os.path.join(DATA_DIR, "raw")
CONVOKIT_DIR = os.path.join(RAW_DIR, "convokit")

# Output folder for cleaned dataset
OUTPUT_DIR = os.path.join(DATA_DIR, "interim")

# Dataset selection (run separately for each subreddit)
DATASET_NAME = "askdocs"   # run twice, once for "askdocs" then "medical_advice"

CORPUS_PATH = os.path.join(CONVOKIT_DIR, DATASET_NAME)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------------------------------------------------------
# TEXT CLEANING
# -----------------------------------------------------------------------------
def clean_text(text):
    """
    Basic text normalization:
    - removes missing/deleted posts
    - removes formatting artifacts
    - normalizes whitespace
    """

    if text is None:
        return None

    text = text.strip()

    # remove deleted/removed posts
    if text.lower() in ["[deleted]", "[removed]"]:
        return None

    # remove Unicode line separators that break sentence flow [weird line separators (LS/PS)]
    text = text.replace("\u2028", " ").replace("\u2029", " ")

    # remove HTML escape artifacts commonly found in Reddit dumps
    text = re.sub(r"&amp;#x200B;", " ", text)

    # normalize repeated whitespace into single spaces
    text = re.sub(r"\s+", " ", text)

    return text

# -----------------------------------------------------------------------------
# SIGNAL DETECTION
# -----------------------------------------------------------------------------
# Regex patterns used to detect medically relevant discourse
# (used later to preserve high-signal posts even if short/noisy)


MEDICAL_TERMS = re.compile(
    r"(pain|symptom|doctor|diagnos|treatment|medic|drug|pill|hospital|disease|infection|injury|"
    r"ssri|antidepress|antibiotic|therapy|dose|dosage|side effect|medication|surgery|chemotherapy)",
    re.IGNORECASE
)

# Captures outcome-oriented language (important for clinical trajectories)
OUTCOME_PATTERNS = re.compile(
    r"(didn't work|did not work|no improvement|got worse|made it worse|"
    r"helped|better after|stopped working|relapsed|improved|worsened)",
    re.IGNORECASE
)

# Lightweight meta-questions often indicating low-value triage posts
META_PATTERNS = [
    r"should i go to the er",
    r"what doctor should i see",
]

# Sensitive categories (excluded for safety / ethics filtering)
SENSITIVE = ["suicide", "kill myself", "self harm", "cut myself", "overdose"]


# -----------------------------------------------------------------------------
# NOISE FILTER 
# -----------------------------------------------------------------------------
def is_noise(text):
    """
    Heuristic-based filtering function.

    Goal:
    - remove extremely low-information or non-text posts
    - preserve medically relevant discourse even if short or messy
    """

    if not text:
        return True

    lower = text.lower()
    words = text.split()

    # extremely short posts rarely contain usable clinical context
    if len(words) < 4:
        return True

    has_medical = bool(MEDICAL_TERMS.search(lower))
    has_outcome = bool(OUTCOME_PATTERNS.search(lower))

    # IMPORTANT: preserve anything that clearly contains medical signal
    # even if it fails other noise heuristicsS
    if has_medical or has_outcome:
        return False

    # likely link-only spam (no narrative content)
    url_count = len(re.findall(r"http[s]?://\S+", text))
    if url_count > 2 and len(words) < 30:
        return True

    # image-only / media placeholder posts (no usable text signal)
    if re.fullmatch(r"(\[pic\]|\[image\]|\[nsfw\]|\(imgur.*\)|https?://\S+)+", lower.strip()):
        return True

    # excessive markdown noise (often copy-paste artifacts)
    if text.count("*") > 20 or text.count("-") > 20:
        return True
    
    # remove sensitive self-harm content from dataset pipeline
    if any(k in lower for k in SENSITIVE):
        return True

    # very short meta posts are usually not clinically useful
    if any(re.search(p, lower) for p in META_PATTERNS) and len(words) < 10:
        return True

    # "tl;dr" posts often lack detail necessary for analysis
    if lower.startswith("tl;dr") and len(words) < 20:
        return True

    # final safety threshold: extremely short + no medical signal
    if len(words) < 8 and not has_medical:
        return True

    return False

# -----------------------------------------------------------------------------
# LOAD CORPUS
# -----------------------------------------------------------------------------
print(f"Loading ConvoKit corpus: {DATASET_NAME}")
corpus = Corpus(filename=CORPUS_PATH)

print("Total utterances:", len(corpus.utterances))  # utterances = posts + comments

# -----------------------------------------------------------------------------
# EXTRACT ONLY POSTS
# -----------------------------------------------------------------------------
rows = []

i = 0

for utt in corpus.iter_utterances():

    # skip comments (we only analyze top-level posts)
    if utt.reply_to is not None:
        continue

    text = clean_text(utt.text)

    # apply noise filtering before further processing
    if is_noise(text):
        continue

    # convert Unix timestamp to readable date (drop time component)
    if utt.timestamp is not None:
        date = pd.to_datetime(utt.timestamp, unit="s", errors="coerce").date()
    else:
        date = None

    rows.append({
        "post_id": f"{DATASET_NAME}_{i}",
        "source_id": utt.id,
        "subreddit": DATASET_NAME,
        "date": date,
        "post": text,
        "n_words": len(text.split())
        })
    
    i += 1


# -----------------------------------------------------------------------------
# FINAL DATAFRAME CLEANUP
# -----------------------------------------------------------------------------

df = pd.DataFrame(rows)

# normalize text for deduplication (avoid duplicates caused by formatting)
df["post"] = df["post"].str.strip()
df = df.drop_duplicates(subset=["post"])

df = df.reset_index(drop=True)
df["post_id"] = [f"{DATASET_NAME}_{i}" for i in range(len(df))]

print("Cleaned posts:", len(df))

# -----------------------------------------------------------------------------
# SAVE OUTPUT
# -----------------------------------------------------------------------------
output_path = os.path.join(OUTPUT_DIR, f"{DATASET_NAME}_clean.csv")
df.to_csv(
    output_path,
    index=False,
    encoding="utf-8",
    quoting=csv.QUOTE_ALL,
    escapechar="\\"
)

assert df["subreddit"].notna().all(), "Subreddit column contains NaNs"
assert (df["subreddit"] == DATASET_NAME).all(), "Subreddit mismatch detected"

print(f"Full dataset saved to: {output_path}")

# -----------------------------------------------------------------------------
# SAMPLE FOR MANUAL INSPECTION
# -----------------------------------------------------------------------------
# Small random sample helps validate preprocessing quality manually
#sample_df = df.sample(n=min(200, len(df)), random_state=42)

#sample_path = os.path.join(RAW_DIR, f"{DATASET_NAME}_sample.csv")

#sample_df.to_csv(sample_path, index=False)

#print(f"Sample saved to: {sample_path}")
