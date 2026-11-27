"""Build the candidate pool used to prepare real-world annotation batches.

Candidate posts are sampled reproducibly across retrieval-score bins and
source communities before being written to the processed-data directory.
"""

import pandas as pd
import os

# -----------------------------------------------------------------------------
# PATH SETUP
# -----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", "..", ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

input_path = os.path.join(PROCESSED_DIR, "posts_filtered.csv")
output_path = os.path.join(PROCESSED_DIR, "annotation_master_pool.csv")

# -----------------------------------------------------------------------------
# LOAD DATA
# -----------------------------------------------------------------------------
df = pd.read_csv(input_path)

print("Initial size:", len(df))

# -----------------------------------------------------------------------------
# BASIC SAFETY CHECK
# -----------------------------------------------------------------------------
required_cols = ["score", "subreddit"]
missing = [c for c in required_cols if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

# -----------------------------------------------------------------------------
# OPTIONAL: STRATIFIED FILTERING
# -----------------------------------------------------------------------------
# If your posts_filtered.csv is already well-filtered, you can skip this step.
# Otherwise you can enforce minimum quality again here.

df = df.dropna(subset=["score", "subreddit"])

# -----------------------------------------------------------------------------
# OPTIONAL: STRATIFICATION (ONLY IF YOU WANT CONTROLLED POOL)
# -----------------------------------------------------------------------------
# This keeps distribution stable in the master pool.

df["score_bin"] = pd.qcut(df["score"], q=5, labels=False, duplicates="drop")

# -----------------------------------------------------------------------------
# MASTER POOL SIZE
# -----------------------------------------------------------------------------
MASTER_SIZE = 1000  

# stratified sampling (balanced across subreddit + score)
groups = df.groupby(["score_bin", "subreddit"], group_keys=False)

per_group = max(1, MASTER_SIZE // len(groups))

pool = (
    groups.apply(lambda x: x.sample(n=min(len(x), per_group), random_state=42))
    .reset_index(drop=True)
)

# fill remaining if needed
if len(pool) < MASTER_SIZE:
    remaining = df.drop(pool.index, errors="ignore")
    extra = remaining.sample(
        n=MASTER_SIZE - len(pool),
        random_state=42
    )
    pool = pd.concat([pool, extra], ignore_index=True)

# final shuffle (important for unbiased batching later)
pool = pool.sample(frac=1, random_state=42).reset_index(drop=True)

# -----------------------------------------------------------------------------
# CLEANUP
# -----------------------------------------------------------------------------
pool = pool.drop(columns=["score_bin"], errors="ignore")

# OPTIONAL: ensure stable ordering columns
pool = pool[[
    "post_id",
    "source_id",
    "subreddit",
    "date",
    "post"
]]

# -----------------------------------------------------------------------------
# SAVE MASTER POOL
# -----------------------------------------------------------------------------
pool.to_csv(output_path, index=False)

print("MASTER POOL CREATED")
print("Final size:", len(pool))
print("Saved to:", output_path)
