"""
synthetic_analysis_dashboard.py

Thesis-level evaluation dashboard for synthetic expectation dataset.

Input:
- dataset.jsonl (generated samples)
- failed.jsonl (rejected samples)

Outputs:
- plots/
- summary tables
- metrics report
"""

import json
import os
import re

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy.stats import entropy



# -----------------------------------------------------------------------------
# THESIS FIGURE SETTINGS (LaTeX-READY)
# -----------------------------------------------------------------------------

plt.rcParams.update({
    "figure.figsize": (6, 4),
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "font.family": "serif"
})

# -----------------------------------------------------------------------------
# CONFIG
# -----------------------------------------------------------------------------

RUN_ID = "exp_v1_20260706_152853"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))

SYNTHETIC_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "synthetic")

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "synthetic_generation")

DATA_PATH = os.path.join(SYNTHETIC_DATA_DIR, "raw", RUN_ID, "raw_dataset.jsonl")
FAILED_PATH = os.path.join(SYNTHETIC_DATA_DIR, "raw", RUN_ID, "failed_samples.jsonl")

# OUTPUT_DIR = os.path.join(SYNTHETIC_DATA_DIR, "analysis_outputs", RUN_ID)  
OUTPUT_DIR = os.path.join(RESULTS_DIR, "dataset_analysis")  # used for final version

os.makedirs(OUTPUT_DIR, exist_ok=True)


# -----------------------------------------------------------------------------
# LOAD DATA
# -----------------------------------------------------------------------------

def load_jsonl(path):
    data = []
    if not os.path.exists(path):
        return data

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data


dataset = load_jsonl(DATA_PATH)
failed = load_jsonl(FAILED_PATH)

df = pd.DataFrame(dataset)


# -----------------------------------------------------------------------------
# SUBREDDIT DISTRIBUTION ANALYSIS (DATASET BALANCE CHECK)
# -----------------------------------------------------------------------------

def normalized_entropy(series):
    probs = series.value_counts(normalize=True)
    return entropy(probs, base=2) / np.log2(len(probs))

if "subreddit" not in df.columns:
    print("\nWARNING: subreddit column not found in dataset.")
else:

    print("\n==============================")
    print("SUBREDDIT DISTRIBUTION")
    print("==============================")

    subreddit_counts = df["subreddit"].value_counts()
    subreddit_props = df["subreddit"].value_counts(normalize=True)

    print("\nCounts:")
    print(subreddit_counts)

    print("\nProportions:")
    print((subreddit_props * 100).round(2).astype(str) + "%")

    print("\nSubreddit entropy:", entropy(df["subreddit"].value_counts(normalize=True), base=2))

    # save table
    subreddit_counts.to_csv(
        os.path.join(OUTPUT_DIR, "subreddit_counts.csv")
    )

    subreddit_props.to_csv(
        os.path.join(OUTPUT_DIR, "subreddit_proportions.csv")
    )


    # plot
    plt.figure(figsize=(8, 4))
    subreddit_counts.plot(
        kind="bar",
        color="steelblue",
        edgecolor="black"
    )
    plt.title("Subreddit Distribution (Overall)")
    plt.ylabel("Number of Samples")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "subreddit_distribution.png"),
        dpi=300
    )
    plt.close()

# -----------------------------------------------------------------------------
# BASIC SAFETY CHECK
# -----------------------------------------------------------------------------

if df.empty:
    raise ValueError("Dataset is empty. Check generation output path.")


# -----------------------------------------------------------------------------
# LABEL FLATTENING
# -----------------------------------------------------------------------------

def extract_labels(row):
    labels = row.get("expectations", [])
    flat = []

    for exp in labels:
        lab = exp.get("labels", {})
        flat.append({
            "outcome": lab.get("outcome_type"),
            "certainty": lab.get("certainty"),
            "temporal": lab.get("temporal"),
            "source": lab.get("source")
        })

    return flat


all_labels = []
for _, row in df.iterrows():
    all_labels.extend(extract_labels(row))

label_df = pd.DataFrame(all_labels)

# -----------------------------------------------------------------------------
# COVERAGE HEATMAP (OUTCOME × SOURCE × CERTAINTY)
# -----------------------------------------------------------------------------

heatmap_df = label_df.dropna(subset=["outcome", "source", "certainty"])

heatmap_pivot = heatmap_df.groupby(
    ["outcome", "source", "certainty"]
).size().reset_index(name="count")


# reshape into matrix form (multi-index heatmap)
heatmap_matrix = heatmap_pivot.pivot_table(
    index=["outcome", "source"],
    columns="certainty",
    values="count",
    fill_value=0
)


plt.figure(figsize=(10, 6))

sns.heatmap(
    heatmap_matrix,
    annot=True,
    fmt=".0f",
    cmap="Blues",
    linewidths=0.5,
    linecolor="white"
)

print("\n==============================")
print("LABEL COVERAGE MATRIX")
print("==============================")

print(heatmap_matrix.to_string())

heatmap_matrix.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "coverage_matrix.csv"
    )
)

plt.title("Coverage Heatmap: Outcome × Source × Certainty")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "coverage_heatmap.png"),
    dpi=300
)
plt.close()

# -----------------------------------------------------------------------------
# METRICS
# -----------------------------------------------------------------------------

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def type_token_ratio(text):
    words = tokenize(text)
    if not words:
        return 0
    return len(set(words)) / len(words)


def lexical_density(text):
    words = tokenize(text)
    if not words:
        return 0

    content_words = [
        w for w in words
        if len(w) > 3
    ]

    return len(content_words) / len(words)


def sentence_count(text):
    sentences = [
        s for s in re.split(r"[.!?]+", text)
        if s.strip()
    ]
    return len(sentences)


def average_sentence_length(text):
    sentences = [
        s for s in re.split(r"[.!?]+", text)
        if s.strip()
    ]

    if not sentences:
        return 0

    lengths = [
        len(tokenize(s))
        for s in sentences
    ]

    return sum(lengths) / len(lengths)


def word_count(text):
    return len(tokenize(text))

df["word_count"] = df["post_text"].apply(word_count)
df["ttr"] = df["post_text"].apply(type_token_ratio)
df["lexical_density"] = df["post_text"].apply(lexical_density)
df["sentence_count"] = df["post_text"].apply(sentence_count)
df["avg_sentence_length"] = df["post_text"].apply(average_sentence_length)

df["expectation_count"] = df["expectations"].apply(len)


# -----------------------------------------------------------------------------
# MSTTR (Mean Segmental Type-Token Ratio)
# -----------------------------------------------------------------------------

def msttr(text, segment_size=50):
    tokens = tokenize(text)

    if len(tokens) < segment_size:
        return type_token_ratio(text)

    segments = [
        tokens[i:i + segment_size]
        for i in range(0, len(tokens), segment_size)
        if len(tokens[i:i + segment_size]) == segment_size
    ]

    if not segments:
        return type_token_ratio(text)

    return sum(len(set(s)) / len(s) for s in segments) / len(segments)

df["msttr"] = df["post_text"].apply(msttr)

print(df["msttr"].describe())
print(df[["word_count", "msttr"]].corr())

# -----------------------------------------------------------------------------
# MW-MSTTR (Moving Window MSTTR)
# -----------------------------------------------------------------------------

def mw_msttr(text, window_size=20, step=10):
    tokens = tokenize(text)

    if len(tokens) < window_size:
        return type_token_ratio(text)

    scores = []

    for i in range(0, len(tokens) - window_size + 1, step):
        window = tokens[i:i + window_size]
        if len(window) > 0:
            scores.append(len(set(window)) / len(window))

    if not scores:
        return type_token_ratio(text)

    return sum(scores) / len(scores)


df["mw_msttr"] = df["post_text"].apply(mw_msttr)

print("\n==============================")
print("MW-MSTTR (MOVING WINDOW MSTTR)")
print("==============================")

print(df["mw_msttr"].describe())

print("\nCorrelation with word count:")
print(df[["word_count", "mw_msttr"]].corr())

# -----------------------------------------------------------------------------
# IMPLICIT VS EXPLICIT (HEURISTIC)
# -----------------------------------------------------------------------------

IMPLICIT_CUES = ["hopefully", "i hope", "maybe", "might", "i guess", "not sure"]

def detect_implicit(text):
    t = text.lower()
    return any(cue in t for cue in IMPLICIT_CUES)

df["implicit"] = df["post_text"].apply(detect_implicit)


# -----------------------------------------------------------------------------
# REJECTION RATE
# -----------------------------------------------------------------------------

total_attempts = len(df) + len(failed)

rejection_rate = len(failed) / total_attempts if total_attempts > 0 else 0


# -----------------------------------------------------------------------------
# PLOTS FUNCTION
# -----------------------------------------------------------------------------

def save_barplot(series, title, filename):
    counts = series.value_counts()
    plt.figure(figsize=(6,4))
    counts.plot(
        kind="bar",
        color="steelblue",
        edgecolor="black"
    )
    plt.ylabel("Count")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, filename)
    )
    plt.close()


def save_hist(series, title, filename):
    plt.figure(figsize=(6,4))
    plt.hist(
        series.dropna(),
        bins=20,
        edgecolor="black"
    )
    plt.title(title)
    plt.xlabel(
        series.name.replace("_", " ").title()
    )
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, filename)
    )
    plt.close()

def save_boxplot(series, title, filename):

    plt.figure(figsize=(5,4))

    sns.boxplot(
    x=series,
    color="lightblue",
    showfliers=True)

    plt.title(title)

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, filename)
    )

    plt.close()

# -----------------------------------------------------------------------------
# 1. LABEL DISTRIBUTION
# -----------------------------------------------------------------------------

save_barplot(label_df["outcome"], "Outcome Type Distribution", "outcome_dist.png")
save_barplot(label_df["certainty"], "Certainty Distribution", "certainty_dist.png")
save_barplot(label_df["temporal"], "Temporal Distribution", "temporal_dist.png")
save_barplot(label_df["source"], "Source Distribution", "source_dist.png")


# -----------------------------------------------------------------------------
# 2. STRATEGY DISTRIBUTION
# -----------------------------------------------------------------------------

save_barplot(df["strategy"], "Strategy Distribution", "strategy_dist.png")


# -----------------------------------------------------------------------------
# 3. CLUSTER DISTRIBUTION
# -----------------------------------------------------------------------------

if "cluster_id" in df.columns:
    save_barplot(df["cluster_id"], "Cluster Distribution", "cluster_dist.png")


# -----------------------------------------------------------------------------
# CLUSTER × LEXICAL DIVERSITY ANALYSIS
# -----------------------------------------------------------------------------

print("\n==============================")
print("MSTTR vs WORD COUNT (SANITY CHECK)")
print("==============================")

print(df[["word_count", "msttr"]].describe())

corr_msttr = df[["word_count", "msttr"]].corr()

print("\nCorrelation (word_count vs msttr):")
print(corr_msttr)

plt.figure(figsize=(6,4))

sns.scatterplot(
    data=df,
    x="word_count",
    y="msttr"
)

plt.title("MSTTR vs Word Count")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "msttr_vs_word_count.png")
)

plt.close()


if "cluster_id" in df.columns:

    print("\n==============================")
    print("LEXICAL DIVERSITY BY CLUSTER")
    print("==============================")

    cluster_stats = df.groupby("cluster_id")[["ttr", "msttr"]].agg(
        ["mean", "median", "std", "count"]
    )

    print(cluster_stats)
    cluster_stats.to_csv(os.path.join(OUTPUT_DIR, "cluster_lexical_diversity.csv"))

    print("\n==============================")
    print("CLUSTER SUMMARY (TTR + MSTTR)")
    print("==============================")
    print(cluster_stats.round(3).to_string())

    # TTR by cluster
    plt.figure(figsize=(7,4))
    sns.boxplot(data=df, x="cluster_id", y="ttr")
    plt.title("TTR by Cluster")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "ttr_by_cluster.png"))
    plt.close()

    # MSTTR by cluster

    print("\n==============================")
    print("MSTTR BY CLUSTER")
    print("==============================")

    print(df.groupby("cluster_id")["msttr"].describe())

    plt.figure(figsize=(7,4))
    sns.boxplot(data=df, x="cluster_id", y="msttr")
    plt.title("MSTTR by Cluster")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "msttr_by_cluster.png"))
    plt.close()

else:
    print("\n[INFO] cluster_id not found → skipping cluster analysis")


print("\n==============================")
print("TTR vs MSTTR COMPARISON")
print("==============================")

print(df[["ttr", "msttr"]].describe())
print(df[["ttr", "msttr"]].corr())


# MW-MSTTR distribution
save_hist(
    df["mw_msttr"],
    "Moving-Window MSTTR",
    "mw_msttr.png"
)

save_boxplot(
    df["mw_msttr"],
    "Moving-Window MSTTR",
    "mw_msttr_boxplot.png"
)

# MW-MSTTR vs word count
plt.figure(figsize=(6,4))

sns.scatterplot(
    data=df,
    x="word_count",
    y="mw_msttr",
    alpha=0.6
)

plt.title("MW-MSTTR vs Word Count")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "mw_msttr_vs_wordcount.png"),
    dpi=300
)

plt.close()

mw_strategy = df.groupby("strategy")["mw_msttr"].agg(
    ["mean", "median", "std", "count"]
)

print("\n==============================")
print("MW-MSTTR BY STRATEGY")
print("==============================")
print(mw_strategy)

plt.figure(figsize=(6,4))

sns.boxplot(
    data=df,
    x="strategy",
    y="mw_msttr"
)

plt.title("MW-MSTTR by Strategy")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "mw_msttr_by_strategy.png"),
    dpi=300
)
plt.close()

# -----------------------------------------------------------------------------
# 4. TEXT QUALITY METRICS
# -----------------------------------------------------------------------------

save_hist(df["word_count"],
          "Word Count Distribution",
          "word_count.png")

save_hist(df["sentence_count"],
          "Sentence Count Distribution",
          "sentence_count.png")

save_hist(df["avg_sentence_length"],
          "Average Sentence Length",
          "avg_sentence_length.png")

save_hist(df["ttr"],
          "Type-Token Ratio Distribution",
          "ttr_dist.png")

save_hist(df["lexical_density"],
          "Lexical Density Distribution",
          "lexical_density.png")

save_boxplot(
    df["word_count"],
    "Word Count Distribution",
    "word_count_boxplot.png"
)

save_boxplot(
    df["ttr"],
    "Type-Token Ratio Distribution",
    "ttr_boxplot.png"
)

save_boxplot(
    df["lexical_density"],
    "Lexical Density Distribution",
    "lexical_density_boxplot.png"
)

save_boxplot(
    df["expectation_count"],
    "Expectations per Post Distribution",
    "expectation_count_boxplot.png"
)

save_hist(
    df["msttr"],
    "Mean Segmental TTR (MSTTR)",
    "msttr.png"
)

save_boxplot(
    df["msttr"],
    "MSTTR",
    "msttr_boxplot.png"
)

# -----------------------------------------------------------------------------
# 4.1 TTR SANITY CHECK PLOTS
# -----------------------------------------------------------------------------

print("\n==============================")
print("TTR vs WORD COUNT (SANITY CHECK)")
print("==============================")

print(df[["word_count", "ttr"]].describe())

# optional: correlation (VERY important signal)
print("\nCorrelation (word_count vs ttr):")
print(df[["word_count", "ttr"]].corr())

# 1) TTR vs Word Count (KEY DIAGNOSTIC PLOT)
plt.figure(figsize=(6,4))

sns.scatterplot(
    data=df,
    x="word_count",
    y="ttr",
    alpha=0.6
)

plt.title("TTR vs Word Count (Lexical Diversity Stability Check)")
plt.xlabel("Word Count")
plt.ylabel("Type-Token Ratio (TTR)")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "ttr_vs_wordcount.png"),
    dpi=300
)

plt.close()


# 2) TTR by Strategy (or Cluster if available)

print("\n==============================")
print("TTR BY STRATEGY")
print("==============================")

strategy_ttr = df.groupby("strategy")["ttr"].agg(
    ["mean", "median", "std", "count"]
)
print(strategy_ttr)

plt.figure(figsize=(7,4))

if "strategy" in df.columns:

    sns.boxplot(
        data=df,
        x="strategy",
        y="ttr"
    )

    plt.title("TTR Distribution by Generation Strategy")
    plt.xticks(rotation=30)

else:

    sns.boxplot(
        data=df,
        x="cluster_id",
        y="ttr"
    )

    plt.title("TTR Distribution by Cluster")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "ttr_by_strategy.png"),
    dpi=300
)

plt.close()


print("\nTTR SUMMARY BY WORD COUNT BUCKETS")

df["word_bucket"] = pd.cut(df["word_count"], bins=5)

bucket_ttr = df.groupby("word_bucket")["ttr"].mean()

print(bucket_ttr)

# -----------------------------------------------------------------------------
# 5. IMPLICIT VS EXPLICIT
# -----------------------------------------------------------------------------

save_barplot(df["implicit"], "Implicit vs Explicit Expectations", "implicit_dist.png")


# -----------------------------------------------------------------------------
# 6. REJECTION RATE
# -----------------------------------------------------------------------------

print("\n==============================")
print("REJECTION RATE")
print("==============================")
print(f"Rejected samples: {len(failed)}")
print(f"Total attempts: {total_attempts}")
print(f"Rejection rate: {rejection_rate:.2%}")


# -----------------------------------------------------------------------------
# 7. LABEL IMBALANCE ANALYSIS
# -----------------------------------------------------------------------------

def imbalance_report(label_df):
    report = {}

    for col in ["outcome", "certainty", "temporal", "source"]:
        counts = label_df[col].value_counts(normalize=True).to_dict()
        report[col] = counts

    return report


imbalance = imbalance_report(label_df)

print("\n----------------------------")
print("LABEL IMBALANCE REPORT")
print("------------------------------")

for k, v in imbalance.items():
    print(f"\n{k.upper()}")
    for label, val in v.items():
        print(f"  {label}: {val:.2%}")


# -----------------------------------------------------------------------------
# 8. LABEL ENTROPY
# -----------------------------------------------------------------------------
def label_entropy(series):
    probs = series.value_counts(normalize=True)
    return entropy(probs, base=2)

print("\n==============================")
print("LABEL ENTROPY")
print("==============================")

for col in ["outcome", "certainty", "temporal", "source"]:
    print(f"{col}: {label_entropy(label_df[col]):.3f}")


# -----------------------------------------------------------------------------
# 9. LABEL COVERAGE
# -----------------------------------------------------------------------------
print("\n==============================")
print("LABEL COVERAGE")
print("==============================")

for col in ["outcome", "certainty", "temporal", "source"]:
    print(
        f"{col}: "
        f"{label_df[col].nunique()} unique labels"
    )

# -----------------------------------------------------------------------------
# 10. EXPECTATION PER POST
# -----------------------------------------------------------------------------

print("\n==============================")
print("EXPECTATIONS PER POST")
print("==============================")

print(df["expectation_count"].describe())

save_hist(
    df["expectation_count"],
    "Expectations per Post",
    "expectation_count.png"
)

# -----------------------------------------------------------------------------
# 11. CORRELATION HEATMAP
# -----------------------------------------------------------------------------
numeric = df[
    [
        "word_count",
        "sentence_count",
        "avg_sentence_length",
        "ttr",
        "lexical_density",
        "expectation_count"
    ]
]

corr = numeric.corr()

corr.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "metric_correlations.csv"
    )
)

print("\n==============================")
print("TEXT METRIC CORRELATIONS")
print("==============================")

print(corr.round(2))

plt.figure(figsize=(6,5))

sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    linewidths=0.5,
    square=True,
    vmin=-1,
    vmax=1
)

plt.xticks(rotation=30, ha="right")
plt.yticks(rotation=0)

plt.title("Correlation Between Text Quality Metrics")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "metric_correlations.png"
    )
)

plt.close()

# -----------------------------------------------------------------------------
# 12. DATASET SUMMARY STATISTICS
# -----------------------------------------------------------------------------

print("\n==============================")
print("DATASET COLUMNS")
print("==============================")
print(df.columns.tolist())

summary = {
    "posts": len(df),
    "expectations": len(label_df),

    "avg_expectations_per_post":
        len(label_df) / len(df),

    "avg_words":
        df["word_count"].mean(),

    "median_words":
        df["word_count"].median(),

    "std_words":
        df["word_count"].std(),

    "avg_sentences":
        df["sentence_count"].mean(),

    "median_sentences":
        df["sentence_count"].median(),

    "avg_sentence_length":
        df["avg_sentence_length"].mean(),

    "avg_ttr":
        df["ttr"].mean(),

    "median_ttr":
        df["ttr"].median(),

    "std_ttr":
        df["ttr"].std(),

    "avg_lexical_density":
        df["lexical_density"].mean(),
    
    "median_expectations_per_post":
        df["expectation_count"].median(),

    "max_expectations_per_post":
        df["expectation_count"].max()
}

print("\n==============================")
print("DATASET SUMMARY")
print("==============================")

for k, v in summary.items():
    print(f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}")

print("\n==============================")
print("TEXT QUALITY")
print("==============================")

metrics = [
    "word_count",
    "sentence_count",
    "avg_sentence_length",
    "ttr",
    "lexical_density"
]

for metric in metrics:
    print(f"\n{metric}")
    print(df[metric].describe())

stats = pd.concat(
    {
        metric: df[metric].describe()
        for metric in metrics
    },
    axis=1
)

stats.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "text_quality_statistics.csv"
    )
)

print("\n==============================")
print("MSTTR (MEAN SEGMENTAL TTR)")
print("==============================")

print(df["msttr"].describe())

print("\nCorrelation with word count:")
print(df[["word_count", "msttr"]].corr())



print("\n==============================")
print("TEXT LENGTH RANGE")
print("==============================")

print(
    df[
        [
            "word_count",
            "sentence_count",
            "avg_sentence_length"
        ]
    ].agg(
        ["min", "max", "mean", "median"]
    )
)

# -----------------------------------------------------------------------------
# 13. EXPORT TABLES
# -----------------------------------------------------------------------------

label_df.to_csv(os.path.join(OUTPUT_DIR, "labels_flat.csv"), index=False)
df.to_csv(os.path.join(OUTPUT_DIR, "dataset_full.csv"), index=False)

with open(os.path.join(OUTPUT_DIR, "metrics.txt"), "w") as f:
    f.write(f"Rejection rate: {rejection_rate}\n")
    
    f.write("\nLabel imbalance:\n")
    for k, v in imbalance.items():
        f.write(f"\n{k}\n")
        for label, val in v.items():
            f.write(f"{label}: {val}\n")
    
    f.write("\nDataset summary\n")
    for k, v in summary.items():
        f.write(f"{k}: {v}\n")
    
    f.write("\nLabel entropy\n")
    for col in ["outcome", "certainty", "temporal", "source"]:
        f.write(f"{col}: {label_entropy(label_df[col]):.3f}\n")
    
    f.write("\nLabel coverage\n")
    for col in ["outcome", "certainty", "temporal", "source"]:
        f.write(f"{col}: {label_df[col].nunique()} unique labels\n")


# -----------------------------------------------------------------------------
# FINAL PRINT
# -----------------------------------------------------------------------------

print("\n-----------------------------")
print("ANALYSIS COMPLETE")
print(f"Outputs saved in: {OUTPUT_DIR}")
print("-------------------------------")

pd.DataFrame(summary.items(),
             columns=["Metric","Value"]).to_csv(
    os.path.join(OUTPUT_DIR,"dataset_summary.csv"),
    index=False
)