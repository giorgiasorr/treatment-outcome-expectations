"""
strategy_comparison.py

Thesis-level comparison of prompting strategies:
controlled vs fewshot vs zero-shot

Focus:
- distribution shifts across strategies
- quality differences
- label structure differences
"""

import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
from collections import defaultdict
from scipy.stats import entropy
from scipy.spatial.distance import jensenshannon
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from src.generation.config_generation import CLUSTERS, CLUSTER_SPEC

# -----------------------------------------------------------------------------
# CONFIG
# -----------------------------------------------------------------------------

RUN_ID = "exp_v1_20260706_152853"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))

DATA_PATH = os.path.join(PROJECT_ROOT, "data", "synthetic", "raw", RUN_ID, "raw_dataset.jsonl")
FAILED_PATH = os.path.join(PROJECT_ROOT, "data", "synthetic", "raw", RUN_ID, "failed_samples.jsonl")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "synthetic_generation")

#OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "synthetic", "analysis_outputs", RUN_ID, "strategy_comparison")

OUTPUT_DIR = os.path.join(RESULTS_DIR, "strategy_comparison")  # used for final version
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

print("\n============================")
print("DATA LOADED")
print("============================")
print(f"Dataset size: {len(dataset)}")
print(f"Failed samples: {len(failed)}")

# -----------------------------------------------------------------------------
# FLATTEN EXPECTATIONS
# -----------------------------------------------------------------------------

rows = []

for item in dataset:
    for exp in item["expectations"]:
        rows.append({
        "strategy": item["strategy"],
        "cluster_id": item.get("cluster_id"),
        "cluster_name": item.get("cluster_name"),
        "subreddit": item.get("subreddit"),
        "post_text": item["post_text"],
        "expectation_text": exp["expectation_text"],
        "outcome": exp["labels"]["outcome_type"],
        "certainty": exp["labels"]["certainty"],
        "temporal": exp["labels"]["temporal"],
        "source": exp["labels"]["source"]
    })

df = pd.DataFrame(rows)
df_posts = pd.DataFrame(dataset)

print("\n============================")
print("CHECK: SAMPLE DATA")
print("============================")
print(df.head(5))

print("\nColumn sanity check:")
print(df.columns)

print("\nRows per strategy (expectations-level):")
print(df["strategy"].value_counts())

print("\n============================")
print("FLATTENED DATA")
print("============================")
print(df["strategy"].value_counts())

# -----------------------------------------------------------------------------
# STRATEGY × SUBREDDIT DISTRIBUTION
# -----------------------------------------------------------------------------

print("\n============================")
print("STRATEGY × SUBREDDIT DISTRIBUTION (COUNTS)")
print("============================")

cross_tab_counts = pd.crosstab(df["strategy"], df["subreddit"])
print(cross_tab_counts)


print("\n============================")
print("STRATEGY × SUBREDDIT DISTRIBUTION (NORMALIZED)")
print("============================")

cross_tab_norm = pd.crosstab(
    df["strategy"],
    df["subreddit"],
    normalize="index"
)

print(cross_tab_norm.round(3))

# save csv
cross_tab_counts.to_csv(
    os.path.join(OUTPUT_DIR, "strategy_subreddit_counts.csv")
)

cross_tab_norm.to_csv(
    os.path.join(OUTPUT_DIR, "strategy_subreddit_normalized.csv")
)


# Heatmap plot
plt.figure(figsize=(8, 4))

sns.heatmap(
    cross_tab_norm,
    annot=True,
    fmt=".2f",
    cmap="Blues"
)

plt.title("Subreddit Distribution per Strategy (Normalized)")
plt.ylabel("Strategy")
plt.xlabel("Subreddit")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "strategy_subreddit_heatmap.png")
)

plt.close()

# -----------------------------------------------------------------------------
# STRATEGY LINGUISTIC ANALYSIS
# -----------------------------------------------------------------------------

def lexical_diversity(texts):
    all_words = []
    for t in texts:
        all_words.extend(re.findall(r"\b\w+\b", t.lower()))
    return len(set(all_words)) / len(all_words) if all_words else 0


def avg_sentence_length(texts):
    lengths = []
    for t in texts:
        sentences = re.split(r"[.!?]", t)
        lengths.append(np.mean([len(s.split()) for s in sentences if s.strip()]))
    return np.mean(lengths)


strategy_report = {}

for strategy in df["strategy"].unique():
    sub = df[df["strategy"] == strategy]

    strategy_report[strategy] = {
        "lexical_diversity": lexical_diversity(sub["expectation_text"].tolist()),
        "avg_sentence_length": avg_sentence_length(sub["expectation_text"].tolist()),
        "num_samples": len(sub)
    }


strategy_report_df = pd.DataFrame(strategy_report).T

print("\n==============================")
print("STRATEGY LINGUISTIC ANALYSIS")
print("==============================")
print(strategy_report_df)


plt.figure()
strategy_report_df["lexical_diversity"].plot(kind="bar")
plt.title("Lexical Diversity by Strategy")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "lexical_diversity.png"))
plt.close()

# -----------------------------------------------------------------------------
# REJECTION RATE
# -----------------------------------------------------------------------------

total_attempts = len(dataset) + len(failed)
rejection_rate = len(failed) / total_attempts if total_attempts else 0

rejection_by_strategy = defaultdict(int)
success_by_strategy = defaultdict(int)

for f in failed:
    rejection_by_strategy[f["strategy"]] += 1

for d in dataset:
    success_by_strategy[d["strategy"]] += 1

strategies = list(set(list(rejection_by_strategy.keys()) + list(success_by_strategy.keys())))

rejection_df = pd.DataFrame({
    "strategy": strategies,
    "success": [success_by_strategy[s] for s in strategies],
    "failed": [rejection_by_strategy[s] for s in strategies]
})

rejection_df["rejection_rate"] = rejection_df["failed"] / (rejection_df["success"] + rejection_df["failed"])

print("\n============================")
print("REJECTION BY STRATEGY")
print("============================")
print(rejection_df)

print("\nRejection rate summary (sorted):")
print(rejection_df.sort_values("rejection_rate", ascending=False))

# -----------------------------------------------------------------------------
# PLOT STYLE
# -----------------------------------------------------------------------------

plt.rcParams.update({
    "figure.figsize": (6, 4),
    "figure.dpi": 300,
    "font.family": "serif"
})

# -----------------------------------------------------------------------------
# 1. Expectation Volume per Strategy
# -----------------------------------------------------------------------------

print("\n[1] Strategy distribution:")
print(df["strategy"].value_counts())

plt.figure()
df["strategy"].value_counts().plot(kind="bar")
plt.title("Expectation Count per Post by Strategy")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "strategy_counts.png"))
plt.close()

# -----------------------------------------------------------------------------
# 2. LABEL DISTRIBUTION BY STRATEGY
# -----------------------------------------------------------------------------

def plot_by_strategy(column, filename, title):
    print(f"\n[{title}]")
    print(pd.crosstab(df["strategy"], df[column], normalize="index"))

    plt.figure()
    pivot = pd.crosstab(df["strategy"], df[column], normalize="index")
    sns.heatmap(pivot, annot=False, cmap="Blues")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename))
    plt.close()


plot_by_strategy("outcome", "outcome_by_strategy.png", "Outcome Label Distribution by Strategy")
plot_by_strategy("certainty", "certainty_by_strategy.png", "Certainty Label Distribution by Strategy")
plot_by_strategy("temporal", "temporal_by_strategy.png", "Temporal Label Distribution by Strategy")
plot_by_strategy("source", "source_by_strategy.png", "Source Label Distribution by Strategy")

# -----------------------------------------------------------------------------
# 3. CONSOLIDATED LABEL SHIFT HEATMAPS (THESIS-READY)
# -----------------------------------------------------------------------------

def compute_label_distribution(df, column):
    return df.groupby("strategy")[column].value_counts(normalize=True).unstack().fillna(0)


label_matrices = {
    "outcome": compute_label_distribution(df, "outcome"),
    "certainty": compute_label_distribution(df, "certainty"),
    "source": compute_label_distribution(df, "source"),
    "temporal": compute_label_distribution(df, "temporal")
}


for name, matrix in label_matrices.items():
    plt.figure(figsize=(6, 4))
    sns.heatmap(matrix, cmap="Blues", annot=False)
    plt.title(f"{name.capitalize()} Distribution Shift by Strategy")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"{name}_distribution_shift.png"))
    plt.close()

# -----------------------------------------------------------------------------
# 3. EXPECTATION COUNT PER POST
# -----------------------------------------------------------------------------
exp_per_post = df_posts["expectations"].apply(len)

exp_summary = (
    pd.DataFrame({
        "strategy": df_posts["strategy"],
        "exp_count": exp_per_post
    })
    .groupby("strategy")
    .agg(exp_count_mean=("exp_count", "mean"),
         exp_count_std=("exp_count", "std"))
)

print("\n============================")
print("EXPECTATION STRUCTURE (per strategy)")
print("============================")
print(exp_summary)

print("\nExpectation count ranking (mean):")
print(exp_summary["exp_count_mean"].sort_values(ascending=False))

exp_summary.to_csv(os.path.join(OUTPUT_DIR, "expectation_structure.csv"))

plt.figure()
exp_summary["exp_count_mean"].plot(kind="bar")
plt.title("Mean Expectations per Post by Strategy")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "exp_mean_per_strategy.png"))
plt.close()

# EXPECTATION COUNT DISTRIBUTION
plt.figure()

sns.boxplot(
    data=df_posts,
    x="strategy",
    y=df_posts["expectations"].apply(len)
)

plt.title("Expectation Count Distribution per Strategy")
plt.ylabel("Expectations per Post")
plt.tight_layout()

plt.savefig(os.path.join(OUTPUT_DIR, "exp_count_distribution.png"))
plt.close()

# -----------------------------------------------------------------------------
# 3B. MEAN TEXT LENGTH PER STRATEGY
# -----------------------------------------------------------------------------

df["text_length"] = df["expectation_text"].str.len()

length_summary = df.groupby("strategy")["text_length"].agg(["mean", "std"])

print("\n============================")
print("TEXT LENGTH PER STRATEGY")
print("============================")
print(length_summary)

print("\nText length ranking:")
print(length_summary.sort_values("mean", ascending=False))

plt.figure()
length_summary["mean"].plot(kind="bar")
plt.title("Mean Expectation Length per Strategy")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "mean_text_length.png"))
plt.close()

# -----------------------------------------------------------------------------
# 4. REJECTION RATE PER STRATEGY
# -----------------------------------------------------------------------------

print("\n============================")
print("SUCCESS VS FAILURE")
print("============================")
print(rejection_df)

plt.figure()
rejection_df.set_index("strategy")[["success", "failed"]].plot(kind="bar", stacked=True)
plt.title("Success vs Failure per Strategy")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "success_failure_strategy.png"))
plt.close()

# -----------------------------------------------------------------------------
# 5. REJECTION RATE HEATMAP
# -----------------------------------------------------------------------------

print("\nOverall rejection rate:", rejection_rate)

plt.figure()
sns.barplot(data=rejection_df, x="strategy", y="rejection_rate")
plt.title("Rejection Rate per Strategy")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "rejection_rate.png"))
plt.close()

# -----------------------------------------------------------------------------
# 6. IMPLICIT EXPECTATION RATIO (HEURISTIC)
# -----------------------------------------------------------------------------

IMPLICIT_CUES = ["hope", "hopefully", "might", "maybe", "not sure", "i guess"]

pattern = re.compile(
    r"\b(" + "|".join(re.escape(c) for c in IMPLICIT_CUES) + r")\b",
    flags=re.IGNORECASE
)

df["implicit"] = df["expectation_text"].fillna("").apply(
    lambda x: bool(pattern.search(x))
)

implicit_ratio = df.groupby("strategy")["implicit"].mean()

print("\n============================")
print("IMPLICIT EXPECTATION RATIO")
print("============================")
print(implicit_ratio)

print("\nImplicit vs explicit ranking:")
print(implicit_ratio.sort_values(ascending=False))

plt.figure()
implicit_ratio.plot(kind="bar")
plt.title("Implicit Expectation Ratio by Strategy")
plt.ylabel("Proportion of implicit expectations")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "implicit_ratio.png"))
plt.close()

# IMPLICIT RATIO RANKING PLOT
plt.figure()

plot_df = implicit_ratio.sort_values(ascending=True)

sns.barplot(
    x=plot_df.index,
    y=plot_df.values
)

plt.title("Implicit Expectation Rate (Ranked)")
plt.ylabel("Proportion")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(os.path.join(OUTPUT_DIR, "implicit_ratio_ranked.png"))
plt.close()

# -----------------------------------------------------------------------------
# 8. DISTRIBUTION SHIFT (KL and JS DIVERGENCE)
# -----------------------------------------------------------------------------

def kl(p, q):
    p = p + 1e-9
    q = q + 1e-9
    return entropy(p, q)


def compute_divergence(df, column, reference="zeroshot"):
    ref = df[df["strategy"] == reference][column].value_counts(normalize=True)

    results = []

    for strat in df["strategy"].unique():
        dist = df[df["strategy"] == strat][column].value_counts(normalize=True)

        all_labels = sorted(set(ref.index).union(dist.index))

        p = ref.reindex(all_labels, fill_value=0).values
        q = dist.reindex(all_labels, fill_value=0).values

        results.append({
            "strategy": strat,
            "kl_to_zeroshot": kl(p, q),
            "js_to_zeroshot": jensenshannon(p, q)
        })

    return pd.DataFrame(results)

div_outcome = compute_divergence(df, "outcome")
div_certainty = compute_divergence(df, "certainty")
div_temporal = compute_divergence(df, "temporal")
div_source = compute_divergence(df, "source")

print("\n============================")
print("Distribution Divergence (Outcome Labels) (zeroshot reference)")
print("============================")
print(div_outcome)

print("\nDistribution Divergence (Outcome Labels) (sorted by JS divergence):")
print(div_outcome.sort_values("js_to_zeroshot", ascending=False))

print("\nKL/JS CERTAINTY (zeroshot reference)")
print(div_certainty)

print("\nKL/JS temporal (zeroshot reference)")
print(div_temporal)

print("\nKL/JS source (zeroshot reference)")
print(div_source)

def pairwise_divergence(df, column, a, b):
    dist_a = df[df["strategy"] == a][column].value_counts(normalize=True)
    dist_b = df[df["strategy"] == b][column].value_counts(normalize=True)

    all_labels = sorted(set(dist_a.index).union(dist_b.index))

    p = dist_a.reindex(all_labels, fill_value=0).values
    q = dist_b.reindex(all_labels, fill_value=0).values

    return {
        "kl": kl(p, q),
        "js": jensenshannon(p, q)
    }

pairwise_outcome = pd.DataFrame([
    {"pair": "controlled_vs_fewshot", **pairwise_divergence(df, "outcome", "controlled", "fewshot")},
    {"pair": "controlled_vs_zeroshot", **pairwise_divergence(df, "outcome", "controlled", "zeroshot")},
    {"pair": "fewshot_vs_zeroshot", **pairwise_divergence(df, "outcome", "fewshot", "zeroshot")},
])

print("\n============================")
print("PAIRWISE DIVERGENCE (OUTCOME)")
print("============================")
print(pairwise_outcome)

print("\nPairwise divergence ranking (JS):")
print(pairwise_outcome.sort_values("js", ascending=False))

# KL/JS DIVERGENCE PLOT (OUTCOME)
plt.figure()

plot_df = div_outcome.copy()
plot_df = plot_df.sort_values("js_to_zeroshot", ascending=True)

sns.barplot(
    data=plot_df,
    x="strategy",
    y="js_to_zeroshot"
)

plt.title("JS Divergence from Zeroshot (Outcome)")
plt.ylabel("Jensen-Shannon Divergence")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(os.path.join(OUTPUT_DIR, "js_divergence_outcome.png"))
plt.close()

# PAIRWISE DIVERGENCE PLOT
plt.figure()

plot_df = pairwise_outcome.sort_values("js", ascending=False)

sns.barplot(
    data=plot_df,
    x="pair",
    y="js"
)

plt.title("Pairwise JS Divergence (Outcome)")
plt.ylabel("Jensen-Shannon Divergence")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(os.path.join(OUTPUT_DIR, "pairwise_js_divergence.png"))
plt.close()

# multi-dimension JS summary plot
summary = pd.DataFrame({
    "outcome": div_outcome.set_index("strategy")["js_to_zeroshot"],
    "certainty": div_certainty.set_index("strategy")["js_to_zeroshot"],
    "temporal": div_temporal.set_index("strategy")["js_to_zeroshot"],
    "source": div_source.set_index("strategy")["js_to_zeroshot"]
})

plt.figure(figsize=(7,4))
sns.heatmap(summary, annot=True, cmap="Blues")
plt.title("JS Divergence Across Label Dimensions")
plt.tight_layout()

plt.savefig(os.path.join(OUTPUT_DIR, "js_divergence_all_dimensions.png"))
plt.close()

# Comparison table
div_outcome["kl_js_gap"] = div_outcome["kl_to_zeroshot"] - div_outcome["js_to_zeroshot"]

print("\nDivergence comparison (KL vs JS gap):")
print(div_outcome.sort_values("js_to_zeroshot", ascending=False))

# -----------------------------------------------------------------------------
# 8B. LABEL ENTROPY PER STRATEGY
# -----------------------------------------------------------------------------

def label_entropy(df, column):
    return df.groupby("strategy")[column].apply(
        lambda x: entropy(x.value_counts(normalize=True))
    )

entropy_outcome = label_entropy(df, "outcome")
entropy_certainty = label_entropy(df, "certainty")
entropy_temporal = label_entropy(df, "temporal")
entropy_source = label_entropy(df, "source")

entropy_df = pd.DataFrame({
    "outcome": entropy_outcome,
    "certainty": entropy_certainty,
    "temporal": entropy_temporal,
    "source": entropy_source
})

print("\n============================")
print("LABEL ENTROPY PER STRATEGY")
print("============================")
print(entropy_df)

print("\nTop entropy (outcome):")
print(entropy_df["outcome"].sort_values(ascending=False).head(2))

print("\nEntropy ranking (certainty):")
print(entropy_df["certainty"].sort_values(ascending=False).head(2))

plt.figure()
entropy_df.plot(kind="bar")
plt.title("Label Entropy by Strategy")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "label_entropy.png"))
plt.close()

# -----------------------------------------------------------------------------
# 9. ALIGNMENT SCORE (CONTROLLED ONLY)
# -----------------------------------------------------------------------------

df_controlled = df[df["strategy"] == "controlled"].copy()


# CLUSTER SAFE LOOKUP
def safe_cluster_lookup(cluster_id):
    if pd.isna(cluster_id):
        return None
    try:
        cid = int(float(cluster_id))
    except (ValueError, TypeError):
        return None
    return CLUSTERS.get(cid, None)

# HARD ALIGNMENT (per-sample rule satisfaction)
def cluster_constraint_satisfaction(row):
    cluster_name = safe_cluster_lookup(row.get("cluster_id"))

    if cluster_name is None:
        return np.nan

    spec = CLUSTER_SPEC.get(cluster_name, {})
    hard = spec.get("hard", {})

    scores = []

    for key in ["outcome", "certainty", "temporal", "source"]:
        if key in hard:
            scores.append(int(row[key] in hard[key]))

    return np.mean(scores) if scores else np.nan


df_controlled["hard_alignment_row"] = df_controlled.apply(
    cluster_constraint_satisfaction,
    axis=1
)

hard_alignment = df_controlled["hard_alignment_row"].mean(skipna=True)
hard_alignment = 0.0 if pd.isna(hard_alignment) else hard_alignment


# SOFT ALIGNMENT: distribution matching via JS divergence
def js_divergence(p, q):
    p = np.array(p) + 1e-9
    q = np.array(q) + 1e-9
    return jensenshannon(p, q)


def compute_soft_alignment(df_controlled):
    results = []

    for cluster_name in CLUSTER_SPEC.keys():

        spec = CLUSTER_SPEC[cluster_name]
        soft = spec.get("soft", None)

        if soft is None:
            continue

        sub = df_controlled[
            df_controlled["cluster_name"] == cluster_name
        ]

        if len(sub) == 0:
            continue

        cluster_scores = {}

        # -------- certainty --------
        if "certainty" in soft:
            ref = soft["certainty"]

            obs = sub["certainty"].value_counts(normalize=True)

            labels = sorted(set(ref.keys()).union(obs.index))

            p = [ref.get(l, 0) for l in labels]
            q = [obs.get(l, 0) for l in labels]

            cluster_scores["certainty_js"] = js_divergence(p, q)

        # -------- source --------
        if "source" in soft:
            ref = soft["source"]

            obs = sub["source"].value_counts(normalize=True)

            labels = sorted(set(ref.keys()).union(obs.index))

            p = [ref.get(l, 0) for l in labels]
            q = [obs.get(l, 0) for l in labels]

            cluster_scores["source_js"] = js_divergence(p, q)

        if cluster_scores:
            results.append({
                "cluster": cluster_name,
                **cluster_scores
            })

    return pd.DataFrame(results)


soft_df = compute_soft_alignment(df_controlled)


# average soft divergence (lower is better)
soft_alignment_score = 1 - soft_df.drop(columns=["cluster"]).mean().mean()
soft_alignment_score = float(np.clip(soft_alignment_score, 0, 1))


# # DEBUG CHECK (IMPORTANT)
# print("\n[DEBUG] cluster_id coverage:")
# print(df_controlled["cluster_id"].isna().mean())

# print("\n[DEBUG] constraint valid ratio:")
# print(df_controlled["constraint_satisfaction"].notna().mean())

# -----------------------------------------------------------------------------
# PRINT RESULTS
# -----------------------------------------------------------------------------

print("\n=====================================")
print("HARD ALIGNMENT (cluster rule compliance)")
print("=====================================")
print(f"Mean hard alignment: {hard_alignment:.4f}")


print("\n=====================================")
print("SOFT ALIGNMENT (distribution match)")
print("=====================================")
print(soft_df)
print("\nMean soft alignment score (1 - JS divergence):")
print(soft_alignment_score)



# PLOT 1: HARD vs SOFT ALIGNMENT
summary_plot = pd.DataFrame({
    "metric": ["hard_alignment", "soft_alignment"],
    "score": [hard_alignment, soft_alignment_score]
})

plt.figure()
sns.barplot(data=summary_plot, x="metric", y="score")
plt.title("Controlled Strategy Alignment")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "alignment_summary.png"))
plt.close()


# PLOT 2: SOFT ALIGNMENT BY CLUSTER

if len(soft_df) > 0:
    soft_plot = soft_df.copy()
    soft_plot["mean_js"] = soft_plot.drop(columns=["cluster"]).mean(axis=1)

    plt.figure(figsize=(8, 4))
    sns.barplot(data=soft_plot, x="cluster", y="mean_js")
    plt.xticks(rotation=45)
    plt.title("Soft Constraint Divergence (JS) per Cluster")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "soft_alignment_by_cluster.png"))
    plt.close()


# FINAL ALIGNMENT TABLE
alignment_df = pd.DataFrame([{
    "hard_alignment": hard_alignment,
    "soft_alignment": soft_alignment_score,
    "alignment_gap": hard_alignment - soft_alignment_score
}])

print("\n=====================================")
print("FINAL ALIGNMENT SUMMARY")
print("=====================================")
print(alignment_df)


# -----------------------------------------------------------------------------
# STRATEGY LEAKAGE (EMBEDDING-BASED)
# -----------------------------------------------------------------------------

leakage_model = SentenceTransformer("all-MiniLM-L6-v2")

# 1. BUILD CENTROIDS 
def build_cluster_centroids(df) -> dict:
    centroids = {}

    for cluster in df["cluster_name"].dropna().unique():

        texts = df[df["cluster_name"] == cluster]["post_text"].dropna().tolist()

        if len(texts) == 0:
            continue

        emb = leakage_model.encode(texts, show_progress_bar=False)
        centroids[cluster] = np.mean(emb, axis=0)

    return centroids

# 2. COMPUTE LEAKAGE METRICS
def compute_leakage(df) -> pd.DataFrame:

    centroids = build_cluster_centroids(df)

    # safety check (IMPORTANT)
    if len(centroids) == 0:
        return pd.DataFrame(columns=[
            "strategy",
            "mean_cluster_similarity",
            "mean_cross_cluster_similarity",
            "leakage_gap"
        ])

    results = []

    for strategy in df["strategy"].unique():

        sub = df[df["strategy"] == strategy]

        texts = sub["post_text"].fillna("").tolist()
        embs = leakage_model.encode(texts, show_progress_bar=False)

        cluster_sims = []
        cross_cluster_sims = []

        for i, (_, row) in enumerate(sub.iterrows()):

            cluster = row.get("cluster_name")

            # skip if cluster missing or not in centroids
            if cluster not in centroids:
                continue

            emb = np.array(embs[i]).reshape(1, -1)
            centroid = np.array(centroids[cluster]).reshape(1, -1)

            # (A) TRUE ALIGNMENT
            sim = cosine_similarity(emb, centroid)[0][0]
            cluster_sims.append(sim)

            # (B) CROSS-CLUSTER LEAKAGE
            other_centroids = [
                c for k, c in centroids.items() if k != cluster
            ]

            if other_centroids:
                wrong_sim = max(
                    cosine_similarity(
                        emb,
                        np.array(c).reshape(1, -1)
                    )[0][0]
                    for c in other_centroids
                )
                cross_cluster_sims.append(wrong_sim)

        mean_cluster = float(np.mean(cluster_sims)) if cluster_sims else 0.0
        mean_cross = float(np.mean(cross_cluster_sims)) if cross_cluster_sims else 0.0

        results.append({
            "strategy": strategy,
            "mean_cluster_similarity": mean_cluster,
            "mean_cross_cluster_similarity": mean_cross,
            "leakage_gap": mean_cluster - mean_cross
        })

    return pd.DataFrame(results)

# RUN LEAKAGE ANALYSIS
leakage_df = compute_leakage(df)

print("\n=====================================")
print("STRATEGY LEAKAGE (SEMANTIC)")
print("=====================================")
print(leakage_df)

print("\nLeakage gap (higher = cleaner separation):")
print(leakage_df[["strategy", "leakage_gap"]].sort_values("leakage_gap", ascending=False))

# PLOT
plt.figure(figsize=(6, 4))

plot_df = leakage_df.set_index("strategy")[
    ["mean_cluster_similarity",
     "mean_cross_cluster_similarity",
     "leakage_gap"]
]

plot_df.plot(kind="bar")

plt.title("Semantic Leakage (Cluster vs Cross-Cluster + Gap)")
plt.ylabel("Cosine Similarity / Gap")
plt.tight_layout()

plt.savefig(os.path.join(OUTPUT_DIR, "strategy_leakage.png"))
plt.close()

#2nd plot
plt.figure(figsize=(6,4))
leakage_plot = leakage_df.set_index("strategy")
leakage_plot["leakage_gap"].plot(kind="bar")
plt.title("Leakage Gap (Cluster vs Cross-Cluster Similarity)")
plt.ylabel("Gap (higher = better separation)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "leakage_gap.png"))
plt.close()

# -----------------------------------------------------------------------------
# 10. SAVE TABLES
# -----------------------------------------------------------------------------

df.to_csv(os.path.join(OUTPUT_DIR, "flattened_expectations.csv"), index=False)
rejection_df.to_csv(os.path.join(OUTPUT_DIR, "rejection_by_strategy.csv"), index=False)

# -----------------------------------------------------------------------------
# SUMMARY STATISTICS
# -----------------------------------------------------------------------------

df["expectation_text"] = df["expectation_text"].astype(str)

# LENGTH METRIC
length_mean = df.groupby("strategy")["expectation_text"].apply(
    lambda x: x.str.len().mean()
)

# IMPLICIT FLAG
implicit_ratio = (
    df.groupby("strategy")["implicit"].mean()
)

implicit_ratio = df.groupby("strategy")["implicit"].mean()

# SAFE entropy extraction
if "strategy" in entropy_df.columns:
    entropy_series = entropy_df.set_index("strategy")["outcome"]
else:
    # already indexed by strategy
    entropy_series = entropy_df["outcome"]

# SUMMARY METRICS TABLE
summary_metrics = pd.DataFrame({
    "length_mean": length_mean,
    "entropy_outcome": entropy_series,
    "implicit_ratio": implicit_ratio
})

print(summary_metrics)


print("\n============================")
print("FINAL SUMMARY SNAPSHOT")
print("============================")

print("\nRejection rate:")
print(rejection_df.sort_values("rejection_rate", ascending=False))

print("\nExpectation counts:")
print(exp_summary["exp_count_mean"].sort_values(ascending=False).head(2))

print("\nImplicit ratio:")
print(implicit_ratio.sort_values(ascending=False).head(2))

print("\nEntropy (outcome):")
print(entropy_df["outcome"].sort_values(ascending=False).head(2))

print("\nAlignment (hard):")
print(alignment_df["hard_alignment"].sort_values(ascending=False).head(2))

print("\nKL/JS divergence (outcome):")
print(div_outcome.sort_values("js_to_zeroshot", ascending=False).head(3))

# -----------------------------------------------------------------------------
# FINAL OUTPUT
# -----------------------------------------------------------------------------

print("\n============================")
print("STRATEGY COMPARISON COMPLETE")
print("============================")
print(f"Saved to: {OUTPUT_DIR}")
print(f"Overall rejection rate: {rejection_rate:.2%}")

# -----------------------------------------------------------------------------
# FINAL SUMMARY HEATMAP (THESIS OVERVIEW FIGURE)
# -----------------------------------------------------------------------------
summary_df = pd.DataFrame({
    "js_outcome": div_outcome.set_index("strategy")["js_to_zeroshot"],
    "entropy_outcome": entropy_df["outcome"],
    "implicit_ratio": implicit_ratio,
    "rejection_rate": rejection_df.set_index("strategy")["rejection_rate"],
    #"hard_alignment": alignment_df["hard_alignment"],
    #"alignment_gap": alignment_df["alignment_gap"]
})

# reorder columns for interpretability
summary_df = summary_df[
    ["js_outcome",
     "entropy_outcome",
     "implicit_ratio",
     "rejection_rate",
     #"hard_alignment",
     #"alignment_gap"
     ]]

print("\n============================")
print("FINAL SUMMARY MATRIX")
print("============================")
print(summary_df)

plt.figure(figsize=(8, 4))
sns.heatmap(summary_df, annot=True, cmap="Blues", fmt=".2f")

plt.title("Strategy Comparison – Global Summary Metrics")
plt.tight_layout()

plt.savefig(os.path.join(OUTPUT_DIR, "final_summary_heatmap.png"))
plt.close()