"""Select real-world candidate posts using the rule-based retrieval pipeline.

The script combines the cleaned source corpora, applies the filtering and
scoring rules, and writes the ranked candidate data used for annotation.
"""

import pandas as pd
import os
import re

# NOTE:
# This pipeline is intentionally rule-based rather than ML-based
# to maintain interpretability and control over extracted expectation signals

# -----------------------------------------------------------------------------
# PATHS
# -----------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Go up to project root
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", "..", ".."))

# Central data directory
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# Input (shared)
INTERIM_DIR = os.path.join(DATA_DIR, "interim")

# Output (model-ready data)
OUTPUT_DIR = os.path.join(DATA_DIR, "processed")

INPUT_FILES = [
    os.path.join(INTERIM_DIR, "zenodo_clean.csv"),
    os.path.join(INTERIM_DIR, "askdocs_clean.csv"),
    os.path.join(INTERIM_DIR, "medical_advice_clean.csv")
]

# -----------------------------------------------------------------------------
# LOAD SHARED DATA
# -----------------------------------------------------------------------------
# We combine multiple datasets into a unified format
# to ensure consistent downstream processing across corpora


dfs = []

for f in INPUT_FILES:
    if os.path.exists(f):
        # Read file with on_bad_lines='warn' to catch malformed rows
        dfs.append(pd.read_csv(f, on_bad_lines="warn", engine="python"))
    else:
        print(f"Missing file: {f}")

# Combine all files into a single dataset
data = pd.concat(dfs, ignore_index=True)


# -----------------------------------------------------------------------------
# Debugging Step 1: Check missing subreddits
# -----------------------------------------------------------------------------

# Check for missing or empty subreddits in the loaded data
print("Rows with missing subreddit before filtering:", data["subreddit"].isna().sum())
print("Rows with empty subreddit before filtering:", (data["subreddit"] == "").sum())


print("Loaded rows:", len(data))

# Check for any invalid subreddit entries
valid_subreddits = [
    "askdocs", "medical_advice", "anxiety", "healthanxiety",
    "depression", "mentalhealth", "ptsd", "bipolarreddit"
]

# Filter out invalid rows where the subreddit is not in valid_subreddits
valid_data = data[data["subreddit"].isin(valid_subreddits)]

# Count how many invalid rows were removed
invalid_rows_removed = len(data) - len(valid_data)
print(f"Invalid subreddit rows removed: {invalid_rows_removed}")

# inspect the invalid rows if needed
invalid_rows = data[~data["subreddit"].isin(valid_subreddits)]
print(invalid_rows)

data = valid_data  # Making sure to work with the valid data

# -----------------------------------------------------------------------------
# BASIC CLEANING (light, because upstream already cleaned)
# -----------------------------------------------------------------------------

def clean_text(text):
    """Minimal cleanup: assumes heavy cleaning already done upstream."""
    if pd.isna(text):
        return ""

    text = str(text)

    # remove leftover encoding artifacts
    text = re.sub(r"[\u200B-\u200D\uFEFF]", "", text)

    # normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


data["post"] = data["post"].apply(clean_text)


# -----------------------------------------------------------------------------
# Debugging Step 2: Normalize subreddit (if needed)
# -----------------------------------------------------------------------------


# Normalize subreddit column to avoid case mismatches or extra spaces
data["subreddit"] = data["subreddit"].str.strip().str.lower()

# Check the number of valid subreddits after normalization
print(f"Rows with valid subreddit before filtering: {data[data['subreddit'].isin(valid_subreddits)].shape[0]}")

# -----------------------------------------------------------------------------
# LENGTH FILTER (POST LEVEL)
# -----------------------------------------------------------------------------

def is_valid_length(text):
    n_words = len(text.split())
    return 30 <= n_words <= 300   # adjust if needed

data = data[data["post"].apply(is_valid_length)]

print("After length filtering:", len(data))

# -----------------------------------------------------------------------------
# SENTENCE SPLITTING
# -----------------------------------------------------------------------------
# Sentence extraction below is ONLY for inspection.
# It is NOT used to build the final dataset.

print("Rows with missing subreddit before sentence splitting:", data["subreddit"].isna().sum())

def split_sentences(text):
    """Naive sentence splitter (good enough for Reddit-style text)."""
    return re.split(r"(?<=[.!?])\s+", text)


rows = []

for _, row in data.iterrows():

    sentences = split_sentences(row["post"])

    for s in sentences:
        s = s.strip()

        # filter extreme noise early
        if len(s) < 20 or len(s) > 400:
            continue

        rows.append({
        "post_id": row["post_id"],
        "source_id": row["source_id"],
        "subreddit": str(row["subreddit"]).strip().lower(),  # FORCE CLEAN
        "date": row.get("date", None),
        "post": row["post"],
        "sentence": s
        })

sent_df = pd.DataFrame(rows)
print(sent_df["subreddit"].isna().sum())

print("Missing subreddit in sent_df:", sent_df["subreddit"].isna().sum())
print("Empty subreddit in sent_df:", (sent_df["subreddit"] == "").sum())

print("Sentences:", len(sent_df))

# Debugging Step 3: Check missing subreddit after sentence splitting
print("Rows with missing subreddit after sentence splitting:", sent_df["subreddit"].isna().sum())
print("Rows with empty subreddit after sentence splitting:", (sent_df["subreddit"] == "").sum())


# -----------------------------------------------------------------------------
# LEXICONS (keywords)
# -----------------------------------------------------------------------------

# Treatment-related language
treatment_words = [
    "treatment","therapy","medication","medicine","drug","dose","dosage",
    "surgery","procedure","injection","chemotherapy","withdrawal"
]

# Outcome / effect language
outcome_words = [
    "help","work","improve","better","worse","effect","result","change",
    "benefit","response","recovery","fix"
]

# Meta / irrelevant subreddit structure content
meta_keywords = [
    "rules", "posting guidelines", "automoderator", "faq",
    "this subreddit", "megathread"
]

# Strong negation of treatment effectivenes
negation_phrases = [
    "doesn't work", "not working", "no effect", "stopped working",
    "made it worse", "useless", "didn't help"
]

weak_eval_only = [
    "side effects only", "just talking", "venting", "not advice"
]


# -----------------------------------------------------------------------------
# FILTER FUNCTIONS
# -----------------------------------------------------------------------------

def is_meta(text):
    """Removes subreddit structural content (rules, automoderator posts)"""
    t = text.lower()
    return any(w in t for w in meta_keywords)


def has_treatment_and_outcome(text):
    """Captures sentences that link intervention → effect."""
    t = text.lower()
    return (
        any(w in t for w in treatment_words)
        and any(w in t for w in outcome_words)
    )


def has_expectation_language(text):
    """Detects uncertainty / expectation framing."""
    t = text.lower()

    expectation_words = [
        "hope","hoping","expect","expecting","think","believe","might","may",
        "will","going to","should","worried","scared","afraid","anxious"
    ]

    return any(w in t for w in expectation_words)


def is_negated_failure(text):
    """Detects explicit treatment failure statements."""
    t = text.lower()
    return any(p in t for p in negation_phrases)

def is_eval_only(text):
    """Detects sentences that are purely evaluative/low-information. (e.g. side effects only, venting)"""
    t = text.lower()
    return any(p in t for p in weak_eval_only)

def is_reported_speech(text):
    """Detects reported or indirect speech."""
    t = text.lower()

    reporting_verbs = [
        "he said", "she said", "they said", "someone said",
        "people say", "i was told", "they told me"
    ]

    has_quotes = '"' in t or "'" in t #if too aggressive only use has_quotes = '"' in t

    return has_quotes or any(p in t for p in reporting_verbs)


def is_first_person(text):
    """Keeps subjective experiential statements."""
    t = text.lower()

    first_person_markers = [
        "i ", "i'm", "i am", "i feel", "i think", "i hope",
        "i believe", "i worry", "i'm afraid", "i want"
    ]

    return any(p in t for p in first_person_markers)

# -----------------------------------------------------------------------------
# EARLY FILTERING (noise removal)
# -----------------------------------------------------------------------------

sent_df = sent_df[~sent_df["sentence"].apply(is_meta)]

# remove duplicates early to reduce computation
sent_df = sent_df.drop_duplicates(subset=["sentence", "subreddit"])


# -----------------------------------------------------------------------------
# SCORING FUNCTION
# -----------------------------------------------------------------------------
# The scoring function operationalizes "expectation signals"
# as a combination of treatment + outcome + subjective uncertainty language

def score_sentence(text):
    """
    Assigns importance score based on:
    - treatment presence
    - outcome presence
    - expectation framing
    - penalises uncertainty / negation
    """

    t = text.lower()
    score = 0

    # strong signal: medical intervention terms
    score += sum(3 for w in treatment_words if w in t)

    # outcome signal
    score += sum(2 for w in outcome_words if w in t)

    # expectation increases relevance
    if has_expectation_language(t):
        score += 3

    # negation strongly reduces relevance
    if is_negated_failure(t):
        score -= 5   # IMPORTANT FIX

    # questions are often weak signals
    if "?" in t:
        score -= 2

    if is_reported_speech(t):
        score -= 2

    return score

# -----------------------------------------------------------------------------
# FEATURE ENGINEERING
# -----------------------------------------------------------------------------

sent_df["score"] = sent_df["sentence"].apply(score_sentence)
print(sent_df["score"].describe())

sent_df["has_pair"] = sent_df["sentence"].apply(has_treatment_and_outcome)
sent_df["has_expectation"] = sent_df["sentence"].apply(has_expectation_language)
sent_df["is_bad_eval"] = sent_df["sentence"].apply(is_eval_only)
sent_df["is_first_person"] = sent_df["sentence"].apply(is_first_person)



#debug
print("NaNs in sent_df (before final filtering):")
na_posts = sent_df[sent_df["subreddit"].isna()][["post_id"]].head()
print(na_posts)



# -----------------------------------------------------------------------------
# FINAL SELECTION LOGIC
# -----------------------------------------------------------------------------
# We use a quantile-based threshold to dynamically select top-scoring sentences
# instead of a fixed cutoff, making the system robust across datasets

# adaptive threshold (top 1%)
threshold = sent_df["score"].quantile(0.99)
print("Threshold:", threshold)

# Final constraints ensure that extracted sentences:
# - contain treatment/outcome structure
# - include expectation language
# - are first-person experiential statements
filtered = sent_df[
    (sent_df["score"] >= threshold)
    & (sent_df["has_pair"])
    & (sent_df["has_expectation"])
    & (~sent_df["is_bad_eval"])      
    & (sent_df["is_first_person"])    
]

# -----------------------------------------------------------------------------
# 1 POST = 1 ROW
# -----------------------------------------------------------------------------

# keep sentence as best candidate before collapsing to 1 per post
filtered["best_sentence"] = filtered["sentence"]

# sort so best sentence per post is first
filtered = filtered.sort_values(["post_id", "score"], ascending=[True, False])

# keep only best sentence per post
filtered = filtered.drop_duplicates(subset=["post_id"], keep="first")

# remove sentence column (only want post-level dataset)
filtered = filtered.drop(columns=["sentence"])

# -----------------------------------------------------------------------------
# BALANCE BY SUBREDDIT + BACKFILL TO TARGET
# -----------------------------------------------------------------------------

filtered = filtered.reset_index(drop=True)

target_total = 1000
n_subreddits = filtered["subreddit"].nunique()
base_quota = target_total // n_subreddits

# # STEP 1: SAFE sampling (no index preservation issues)
# balanced = (
#     filtered.groupby("subreddit", group_keys=False)
#     .apply(lambda x: x.sample(n=min(len(x), base_quota), random_state=42))
#     .reset_index(drop=True)
# )

# STEP 1: explicit per-subreddit sampling (avoids groupby.apply column-drop bug)
parts = []
for sub, group in filtered.groupby("subreddit"):
    n = min(len(group), base_quota)
    parts.append(group.sample(n=n, random_state=42))

balanced = pd.concat(parts, ignore_index=True)

# verify immediately
print("NaNs after sampling:", balanced["subreddit"].isna().sum())
print("Subreddits present:", balanced["subreddit"].unique())

# STEP 2: SAFE leftover using index-free logic
used_posts = set(balanced["post_id"])
leftover = filtered[~filtered["post_id"].isin(used_posts)].copy()

# STEP 3: backfill
remaining = target_total - len(balanced)

if remaining > 0:
    extra = leftover.sort_values("score", ascending=False).head(remaining)
    balanced = pd.concat([balanced, extra], ignore_index=True)

# STEP 4: final shuffle
filtered = balanced.sample(frac=1, random_state=42).reset_index(drop=True)
filtered = filtered.head(target_total)

# CHECK 1: missing labels (data quality, not balance)
print("NaN subreddits:", filtered["subreddit"].isna().sum())

# CHECK 2: actual balance (core metric)
print("\nSubreddit distribution:")
print(filtered["subreddit"].value_counts())

# CHECK 3: imbalance ratio
vc = filtered["subreddit"].value_counts()
print("\nMax/min ratio:", vc.max() / vc.min())

# -----------------------------------------------------------------------------
# CHECK if multiple candidates per post
# -----------------------------------------------------------------------------

candidate_counts = filtered.groupby("post_id").size()

multi_candidate_posts = candidate_counts[candidate_counts > 1]

print("Posts with multiple candidate sentences:", len(multi_candidate_posts))
print("Max candidates in a single post:", candidate_counts.max())

# -----------------------------------------------------------------------------
# SAVE
# -----------------------------------------------------------------------------


# 1. stabilize structure
filtered = filtered.reset_index(drop=True).copy()
filtered = filtered.loc[:, ~filtered.columns.duplicated()]

# 2. select final columns
filtered = filtered[[
    "post_id",
    "source_id",
    "subreddit",
    "date",
    "post",
    "best_sentence",
    "score"
]].copy()

# 3. final safety reset (ONLY ONCE)
filtered = filtered.reset_index(drop=True)

# final check
print(filtered.columns)
print("NULL subreddit in final df:", filtered["subreddit"].isna().sum())
print("EMPTY subreddit in final df:", (filtered["subreddit"] == "").sum())

# 4. save
output_path = os.path.join(OUTPUT_DIR, "posts_filtered.csv")
filtered.to_csv(output_path, index=False)

print("Done.")
print("Final dataset:", len(filtered))

# 5. verify reload
check = pd.read_csv(output_path)
print("Reloaded missing subreddit:", check["subreddit"].isna().sum())
print("Reloaded empty subreddit:", (check["subreddit"] == "").sum())
print(check.head())
