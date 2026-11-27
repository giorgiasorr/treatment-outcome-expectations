"""
analyze_processed_synthetic_dataset.py

Thesis-level analysis of the final processed synthetic expectation dataset used
for classifier training and evaluation.

This script deliberately complements (rather than duplicates) the raw-generation
analysis dashboard:

    Raw generation output
            |
            v
    prepare_synthetic_dataset.py
            |
            v
    synthetic_expectations_v2.csv  <-- analysed here
            |
            v
    post-level train/validation/test splits

Inputs (resolved relative to the repository root):
    data/synthetic/processed/synthetic_expectations_v2.csv
    data/synthetic/processed/preprocessing_report_v2.json
    data/synthetic/processed/rejected_rows_v2.csv
    data/processed/classification_splits/split_indices.json

Outputs:
    results/synthetic_dataset/
        data/
        figures/
        reports/
        tables/csv/
        tables/latex/

The generated outputs document six areas:
    1. Dataset provenance
    2. Preprocessing summary
    3. Final processed-dataset statistics
    4. Label and metadata distributions
    5. Classification split analysis
    6. Data-integrity and leakage checks

Run from anywhere inside the repository:
    python thesis/src/data/analysis/analyze_processed_synthetic_dataset.py

Optional overrides:
    python ... --dataset path/to/file.csv --output-dir path/to/results
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib.pyplot as plt
import pandas as pd


# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------

DATASET_VERSION = "v2"

DEFAULT_DATASET_RELATIVE = Path(
    "data/synthetic/processed/synthetic_expectations_v2.csv"
)
DEFAULT_PREPROCESSING_REPORT_RELATIVE = Path(
    "data/synthetic/processed/preprocessing_report_v2.json"
)
DEFAULT_REJECTED_ROWS_RELATIVE = Path(
    "data/synthetic/processed/rejected_rows_v2.csv"
)
DEFAULT_SPLIT_INDICES_RELATIVE = Path(
    "data/processed/classification_splits/split_indices.json"
)
DEFAULT_OUTPUT_RELATIVE = Path("results/synthetic_dataset")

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

LABEL_COLUMNS = ["outcome_type", "certainty", "temporal", "source"]
METADATA_COLUMNS = ["strategy", "subreddit"]
TEXT_COLUMNS = ["post_text", "expectation_text"]

EXPECTED_LABELS: Mapping[str, Sequence[str]] = {
    "outcome_type": ["positive", "neutral", "negative"],
    "certainty": ["low", "medium", "high"],
    "temporal": ["prospective", "retrospective"],
    "source": [
        "professional",
        "personal",
        "self_efficacy",
        "social",
        "media",
        "not_specified",
    ],
}

SPLIT_KEYS = OrderedDict(
    [
        ("train", "train_post_ids"),
        ("validation", "val_post_ids"),
        ("test", "test_post_ids"),
    ]
)

# Expected expectation-level classifier instance counts supplied for the final
# experimental split. These are validated, not used to construct the splits.
EXPECTED_SPLIT_ROW_COUNTS = {
    "train": 888,
    "validation": 200,
    "test": 193,
}

# Generation-run metadata supplied alongside the dataset. The preprocessing
# report remains the authoritative record for raw-to-processed row counts.
GENERATION_RUN_METADATA = {
    "run_id": "exp_v1_20260706_152853",
    "requested_strategy_split": {
        "controlled": 334,
        "fewshot": 334,
        "zeroshot": 334,
    },
    "requested_samples": 1002,
    "successful_posts": 998,
    "failed_posts": 4,
    "reported_success_rate": 0.9960079840319361,
    "test_mode": False,
    "random_seed": 42,
    "strategy_seeds": {
        "controlled": 1,
        "fewshot": 2,
        "zeroshot": 3,
    },
    "python_seeded": True,
    "model_name": "qwen2.5:7b-instruct",
    "generation_params": {
        "temperature": 0.4,
        "top_p": 0.9,
        "repeat_penalty": 1.1,
        "num_ctx": 8192,
    },
    "generation_timestamp": "2026-07-06 18:30:05",
}

DUPLICATE_SUBSET = [
    "post_text",
    "expectation_text",
    "outcome_type",
    "certainty",
    "temporal",
    "source",
]


# -----------------------------------------------------------------------------
# PATH AND FILE UTILITIES
# -----------------------------------------------------------------------------


def find_repository_root(start: Path) -> Path:
    """Find a likely repository root by walking upwards from *start*.

    The function prefers a directory containing ``data`` and either ``src`` or
    ``results``. If no marker is found, the current working directory is used.
    """

    start = start.resolve()
    candidates = [start, *start.parents]

    for candidate in candidates:
        has_data = (candidate / "data").exists()
        has_project_marker = (candidate / "src").exists() or (candidate / "results").exists()
        if has_data and has_project_marker:
            return candidate

    return Path.cwd().resolve()


def resolve_path(root: Path, value: Path | None, default_relative: Path) -> Path:
    """Resolve a CLI path, treating relative paths as repository-relative."""

    selected = value if value is not None else default_relative
    return selected.resolve() if selected.is_absolute() else (root / selected).resolve()


def ensure_directories(output_root: Path) -> dict[str, Path]:
    """Create and return the complete output directory structure."""

    directories = {
        "root": output_root,
        "data": output_root / "data",
        "figures": output_root / "figures",
        "reports": output_root / "reports",
        "tables_csv": output_root / "tables" / "csv",
        "tables_latex": output_root / "tables" / "latex",
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    return directories


def require_file(path: Path, description: str) -> None:
    """Raise a clear error if a required input does not exist."""

    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")


def load_json(path: Path) -> dict[str, Any]:
    """Load a UTF-8 JSON object."""

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}, found {type(data).__name__}.")
    return data


def load_csv(path: Path) -> pd.DataFrame:
    """Load CSV with common encodings used in the project."""

    errors: list[str] = []
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as exc:
            errors.append(f"{encoding}: {exc}")
    raise UnicodeError(f"Could not decode {path}. Attempts: {'; '.join(errors)}")


def calculate_sha256(path: Path) -> str:
    """Return the SHA-256 fingerprint of a file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# -----------------------------------------------------------------------------
# GENERAL ANALYSIS HELPERS
# -----------------------------------------------------------------------------


def validate_schema(df: pd.DataFrame) -> None:
    """Ensure all columns required by the analysis are available."""

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(
            "Processed dataset is missing required columns: " + ", ".join(missing)
        )


def normalize_identifier_series(series: pd.Series) -> pd.Series:
    """Convert identifiers to stripped strings without turning missing values into 'nan'."""

    return series.astype("string").str.strip()


def word_count(value: Any) -> int:
    """Count whitespace-delimited words in a text value."""

    if pd.isna(value):
        return 0
    return len(str(value).split())


def character_count(value: Any) -> int:
    """Count characters in a text value."""

    if pd.isna(value):
        return 0
    return len(str(value))


def descriptive_statistics(series: pd.Series) -> dict[str, float | int]:
    """Return thesis-friendly descriptive statistics for a numeric series."""

    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return {
            "count": 0,
            "mean": math.nan,
            "std": math.nan,
            "median": math.nan,
            "q1": math.nan,
            "q3": math.nan,
            "iqr": math.nan,
            "min": math.nan,
            "max": math.nan,
        }

    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    return {
        "count": int(clean.count()),
        "mean": float(clean.mean()),
        "std": float(clean.std(ddof=1)) if len(clean) > 1 else 0.0,
        "median": float(clean.median()),
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "min": float(clean.min()),
        "max": float(clean.max()),
    }


def distribution_table(
    df: pd.DataFrame,
    column: str,
    order: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Create count and percentage columns for a categorical variable."""

    counts = df[column].value_counts(dropna=False)
    if order is not None:
        additional = [value for value in counts.index if value not in order]
        counts = counts.reindex([*order, *additional], fill_value=0)

    result = counts.rename_axis(column).reset_index(name="count")
    result[column] = result[column].fillna("<missing>").astype(str)
    total = int(result["count"].sum())
    result["percentage"] = (
        result["count"] / total * 100 if total else pd.Series(dtype=float)
    )
    return result


def label_distribution_by_split(
    assigned_df: pd.DataFrame,
    label_column: str,
    category_order: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return long-form label counts and within-split percentages."""

    counts = (
        assigned_df.groupby(["split", label_column], dropna=False)
        .size()
        .rename("count")
        .reset_index()
    )

    all_categories = list(category_order or [])
    observed = [str(value) for value in assigned_df[label_column].dropna().unique()]
    for value in observed:
        if value not in all_categories:
            all_categories.append(value)

    complete_index = pd.MultiIndex.from_product(
        [list(SPLIT_KEYS), all_categories], names=["split", label_column]
    )
    counts = (
        counts.set_index(["split", label_column])
        .reindex(complete_index, fill_value=0)
        .reset_index()
    )
    split_totals = counts.groupby("split")["count"].transform("sum")
    counts["percentage_within_split"] = counts["count"].div(split_totals).mul(100)
    return counts


def latex_escape(value: Any) -> str:
    """Escape common LaTeX special characters in free-text cells."""

    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for source, replacement in replacements.items():
        text = text.replace(source, replacement)
    return text


def save_table(
    df: pd.DataFrame,
    stem: str,
    directories: Mapping[str, Path],
    caption: str,
    label: str,
    float_format: str = "%.2f",
) -> None:
    """Save one table as UTF-8-SIG CSV and a booktabs LaTeX table."""

    csv_path = directories["tables_csv"] / f"{stem}.csv"
    latex_path = directories["tables_latex"] / f"{stem}.tex"

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    latex_df = df.copy()
    for column in latex_df.select_dtypes(include=["object", "string"]).columns:
        latex_df[column] = latex_df[column].map(latex_escape)

    latex = latex_df.to_latex(
        index=False,
        escape=False,
        caption=caption,
        label=label,
        float_format=lambda value: float_format % value,
        na_rep="--",
        longtable=False,
        multicolumn=True,
        bold_rows=False,
    )
    latex_path.write_text(latex, encoding="utf-8")


def json_safe(value: Any) -> Any:
    """Recursively convert pandas/numpy-like values into JSON-safe Python types."""

    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if pd.isna(value) if not isinstance(value, (list, tuple, dict, set)) else False:
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    return value


# -----------------------------------------------------------------------------
# PLOTTING HELPERS
# -----------------------------------------------------------------------------


def save_bar_chart(
    table: pd.DataFrame,
    category_column: str,
    value_column: str,
    title: str,
    x_label: str,
    y_label: str,
    output_path: Path,
    horizontal: bool = False,
) -> None:
    """Save a readable bar chart using Matplotlib defaults."""

    plot_df = table.copy()
    figure_height = max(4.5, len(plot_df) * 0.38) if horizontal else 5.0
    plt.figure(figsize=(9, figure_height))

    if horizontal:
        plt.barh(plot_df[category_column].astype(str), plot_df[value_column])
        plt.xlabel(y_label)
        plt.ylabel(x_label)
        plt.gca().invert_yaxis()
    else:
        plt.bar(plot_df[category_column].astype(str), plot_df[value_column])
        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.xticks(rotation=35, ha="right")

    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_histogram(
    values: pd.Series,
    title: str,
    x_label: str,
    output_path: Path,
    integer_bins: bool = False,
) -> None:
    """Save a histogram for a numeric series."""

    clean = pd.to_numeric(values, errors="coerce").dropna()
    plt.figure(figsize=(9, 5))

    if clean.empty:
        plt.text(0.5, 0.5, "No values available", ha="center", va="center")
        plt.axis("off")
    else:
        if integer_bins:
            minimum = int(clean.min())
            maximum = int(clean.max())
            bins: int | Iterable[float] = range(minimum, maximum + 2)
        else:
            bins = min(40, max(10, int(math.sqrt(len(clean)))))
        plt.hist(clean, bins=bins, edgecolor="black")
        plt.xlabel(x_label)
        plt.ylabel("Frequency")
        plt.title(title)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_stacked_split_chart(
    distribution: pd.DataFrame,
    label_column: str,
    output_path: Path,
) -> None:
    """Save a 100% stacked bar chart of one label distribution by split."""

    pivot = distribution.pivot(
        index="split", columns=label_column, values="percentage_within_split"
    ).fillna(0)
    pivot = pivot.reindex(list(SPLIT_KEYS))

    axis = pivot.plot(kind="bar", stacked=True, figsize=(9, 5))
    axis.set_title(f"{label_column.replace('_', ' ').title()} Distribution by Split")
    axis.set_xlabel("Split")
    axis.set_ylabel("Percentage within split")
    axis.tick_params(axis="x", rotation=0)
    axis.legend(title=label_column.replace("_", " ").title(), bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# -----------------------------------------------------------------------------
# SPLIT ASSIGNMENT AND INTEGRITY CHECKS
# -----------------------------------------------------------------------------


def prepare_split_sets(split_data: Mapping[str, Any]) -> dict[str, set[str]]:
    """Validate and normalize post IDs from split_indices.json."""

    result: dict[str, set[str]] = {}
    for split_name, json_key in SPLIT_KEYS.items():
        if json_key not in split_data:
            raise KeyError(f"Split file is missing key: {json_key}")
        values = split_data[json_key]
        if not isinstance(values, list):
            raise TypeError(f"Expected {json_key} to be a list, found {type(values).__name__}.")
        result[split_name] = {str(value).strip() for value in values}
    return result


def assign_splits(df: pd.DataFrame, split_sets: Mapping[str, set[str]]) -> pd.DataFrame:
    """Add the split assigned by post_id to every expectation row."""

    assigned = df.copy()
    assigned["post_id"] = normalize_identifier_series(assigned["post_id"])

    post_to_splits: dict[str, list[str]] = {}
    for split_name, identifiers in split_sets.items():
        for post_id in identifiers:
            post_to_splits.setdefault(post_id, []).append(split_name)

    assigned["split_memberships"] = assigned["post_id"].map(
        lambda post_id: post_to_splits.get(str(post_id), [])
    )
    assigned["split"] = assigned["split_memberships"].map(
        lambda memberships: memberships[0] if len(memberships) == 1 else (
            "<unassigned>" if len(memberships) == 0 else "<multiple>"
        )
    )
    assigned["row_id"] = assigned.index.astype(int)
    return assigned


def build_integrity_checks(
    df: pd.DataFrame,
    assigned_df: pd.DataFrame,
    split_sets: Mapping[str, set[str]],
    preprocessing_report: Mapping[str, Any],
    rejected_df: pd.DataFrame,
    computed_hash: str,
) -> pd.DataFrame:
    """Create a machine- and human-readable list of validation checks."""

    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, details: str, severity: str = "error") -> None:
        checks.append(
            {
                "check": name,
                "status": "PASS" if passed else "FAIL",
                "severity_if_failed": severity,
                "details": details,
            }
        )

    report_stats = preprocessing_report.get("statistics", {})
    report_final_size = report_stats.get("final_dataset_size")
    add(
        "Processed row count matches preprocessing report",
        report_final_size == len(df),
        f"CSV rows={len(df)}; report final_dataset_size={report_final_size}",
    )

    report_rejected = report_stats.get("rejected_rows")
    add(
        "Rejected-row count matches preprocessing report",
        report_rejected == len(rejected_df),
        f"Rejected CSV rows={len(rejected_df)}; report rejected_rows={report_rejected}",
    )

    report_hash = preprocessing_report.get("dataset_hash")
    add(
        "Dataset SHA-256 matches preprocessing report",
        report_hash == computed_hash,
        f"Computed={computed_hash}; report={report_hash}",
    )

    missing_required = int(df[REQUIRED_COLUMNS].isna().sum().sum())
    add(
        "No missing values in required columns",
        missing_required == 0,
        f"Missing required cells={missing_required}",
    )

    empty_text_rows = int(
        (df["post_text"].astype(str).str.strip().eq("") |
         df["expectation_text"].astype(str).str.strip().eq("")).sum()
    )
    add(
        "No empty post or expectation text",
        empty_text_rows == 0,
        f"Rows with empty text={empty_text_rows}",
    )

    exact_duplicates = int(df.duplicated().sum())
    add(
        "No exact duplicate rows",
        exact_duplicates == 0,
        f"Exact duplicate rows={exact_duplicates}",
    )

    classifier_duplicates = int(df.duplicated(subset=DUPLICATE_SUBSET).sum())
    add(
        "No classifier-perspective duplicates",
        classifier_duplicates == 0,
        f"Duplicates across preprocessing subset={classifier_duplicates}",
    )

    for column, expected_values in EXPECTED_LABELS.items():
        observed = set(df[column].dropna().astype(str))
        unexpected = sorted(observed - set(expected_values))
        add(
            f"Only expected labels in {column}",
            not unexpected,
            "Unexpected labels=" + (", ".join(unexpected) if unexpected else "none"),
        )

    split_names = list(split_sets)
    for index, left in enumerate(split_names):
        for right in split_names[index + 1 :]:
            overlap = split_sets[left] & split_sets[right]
            add(
                f"No post_id overlap between {left} and {right}",
                len(overlap) == 0,
                f"Overlapping post IDs={len(overlap)}",
            )

    all_split_ids = set().union(*split_sets.values())
    dataset_ids = set(assigned_df["post_id"].dropna().astype(str))
    missing_from_splits = dataset_ids - all_split_ids
    extra_in_splits = all_split_ids - dataset_ids
    add(
        "Every dataset post is assigned to exactly one split",
        not missing_from_splits and not extra_in_splits,
        f"Unassigned dataset posts={len(missing_from_splits)}; "
        f"split IDs absent from dataset={len(extra_in_splits)}",
    )

    multiple_memberships = int((assigned_df["split"] == "<multiple>").sum())
    unassigned_rows = int((assigned_df["split"] == "<unassigned>").sum())
    add(
        "Every expectation row has exactly one split",
        multiple_memberships == 0 and unassigned_rows == 0,
        f"Rows with multiple splits={multiple_memberships}; unassigned rows={unassigned_rows}",
    )

    for split_name, expected_count in EXPECTED_SPLIT_ROW_COUNTS.items():
        observed_count = int((assigned_df["split"] == split_name).sum())
        add(
            f"{split_name.title()} expectation count matches expected split",
            observed_count == expected_count,
            f"Observed={observed_count}; expected={expected_count}",
        )

    assigned_rows = int(assigned_df["split"].isin(SPLIT_KEYS).sum())
    add(
        "Split expectation counts sum to the full dataset",
        assigned_rows == len(df),
        f"Assigned rows={assigned_rows}; dataset rows={len(df)}",
    )

    # A post-level split guarantees that repeated expectations from the same post
    # cannot cross partitions. This explicit check verifies that property.
    post_split_counts = assigned_df.groupby("post_id")["split"].nunique(dropna=False)
    leaking_posts = int((post_split_counts > 1).sum())
    add(
        "No source-post leakage across classification splits",
        leaking_posts == 0,
        f"Post IDs appearing in more than one split={leaking_posts}",
    )

    return pd.DataFrame(checks)


# -----------------------------------------------------------------------------
# REPORT BUILDERS
# -----------------------------------------------------------------------------


def build_preprocessing_table(report: Mapping[str, Any]) -> pd.DataFrame:
    """Turn preprocessing counts into an ordered thesis-ready table."""

    stats = report.get("statistics", {})
    rows = [
        ("Generated posts", stats.get("generated_posts")),
        ("Flattened expectation instances", stats.get("flattened_expectations")),
        ("Valid expectation instances", stats.get("valid_expectations")),
        ("Rejected expectation instances", stats.get("rejected_rows")),
        ("Duplicate instances removed", stats.get("duplicates_removed")),
        ("Final processed expectation instances", stats.get("final_dataset_size")),
    ]
    return pd.DataFrame(rows, columns=["processing_stage", "count"])


def build_dataset_summary(
    df: pd.DataFrame,
    preprocessing_report: Mapping[str, Any],
    rejected_df: pd.DataFrame,
) -> pd.DataFrame:
    """Create high-level dataset facts for the thesis Data chapter."""

    expectations_per_post = df.groupby("post_id").size()
    report_stats = preprocessing_report.get("statistics", {})
    generated_posts = report_stats.get("generated_posts")
    final_unique_posts = int(df["post_id"].nunique())

    rows: list[tuple[str, Any]] = [
        ("Dataset version", preprocessing_report.get("dataset_version", DATASET_VERSION)),
        ("Generated posts", generated_posts),
        ("Final unique source posts", final_unique_posts),
        ("Posts lost during preprocessing", generated_posts - final_unique_posts if isinstance(generated_posts, int) else None),
        ("Final expectation instances", len(df)),
        ("Rejected expectation instances", len(rejected_df)),
        ("Mean expectations per post", float(expectations_per_post.mean())),
        ("Median expectations per post", float(expectations_per_post.median())),
        ("Minimum expectations per post", int(expectations_per_post.min())),
        ("Maximum expectations per post", int(expectations_per_post.max())),
        ("Subreddits", int(df["subreddit"].nunique())),
        ("Generation strategies", int(df["strategy"].nunique())),
    ]
    return pd.DataFrame(rows, columns=["statistic", "value"])


def build_dataset_at_a_glance(
    df: pd.DataFrame,
    split_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Create a compact overview table for the start of the report."""

    rows: list[tuple[str, Any]] = [
        ("Processed source posts", int(df["post_id"].nunique())),
        ("Expectation instances", int(len(df))),
        ("Subreddits", int(df["subreddit"].nunique())),
        ("Generation strategies", int(df["strategy"].nunique())),
        ("Outcome classes", int(df["outcome_type"].nunique())),
        ("Certainty classes", int(df["certainty"].nunique())),
        ("Temporal classes", int(df["temporal"].nunique())),
        ("Source classes", int(df["source"].nunique())),
    ]

    for row in split_summary.itertuples(index=False):
        split_label = str(row.split).title()
        rows.append(
            (
                f"{split_label} split",
                f"{int(row.unique_posts)} posts / "
                f"{int(row.expectation_instances)} expectations",
            )
        )

    return pd.DataFrame(rows, columns=["property", "value"])


def build_expectations_per_post_statistics(
    expectations_per_post: pd.DataFrame,
) -> pd.DataFrame:
    """Return descriptive statistics for expectation instances nested in posts."""

    stats = descriptive_statistics(expectations_per_post["expectation_count"])
    ordered_statistics = [
        ("Count of posts", stats["count"]),
        ("Mean", stats["mean"]),
        ("Standard deviation", stats["std"]),
        ("Median", stats["median"]),
        ("First quartile (Q1)", stats["q1"]),
        ("Third quartile (Q3)", stats["q3"]),
        ("Interquartile range (IQR)", stats["iqr"]),
        ("Minimum", stats["min"]),
        ("Maximum", stats["max"]),
    ]
    return pd.DataFrame(ordered_statistics, columns=["statistic", "value"])


def build_class_balance_tables(
    distributions: Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute imbalance ratios and Shannon entropy for classifier labels.

    The imbalance ratio is the largest non-zero class count divided by the
    smallest non-zero class count. Entropy is measured in bits. Normalized
    entropy divides observed entropy by the maximum entropy for the number of
    represented classes, yielding values from 0 (fully concentrated) to 1
    (perfectly uniform).
    """

    imbalance_rows: list[dict[str, Any]] = []
    entropy_rows: list[dict[str, Any]] = []

    for column in LABEL_COLUMNS:
        table = distributions[column]
        positive_counts = pd.to_numeric(table["count"], errors="coerce").fillna(0)
        positive_counts = positive_counts[positive_counts > 0]

        if positive_counts.empty:
            largest_count = smallest_count = 0
            imbalance_ratio = math.nan
            entropy_bits = max_entropy_bits = normalized_entropy = math.nan
            represented_classes = 0
        else:
            largest_count = int(positive_counts.max())
            smallest_count = int(positive_counts.min())
            imbalance_ratio = largest_count / smallest_count

            probabilities = positive_counts / positive_counts.sum()
            entropy_bits = float(
                -sum(float(probability) * math.log2(float(probability))
                     for probability in probabilities if probability > 0)
            )
            represented_classes = int(len(positive_counts))
            max_entropy_bits = (
                math.log2(represented_classes) if represented_classes > 1 else 0.0
            )
            normalized_entropy = (
                entropy_bits / max_entropy_bits if max_entropy_bits > 0 else 1.0
            )

        imbalance_rows.append(
            {
                "label_dimension": column,
                "largest_class_count": largest_count,
                "smallest_class_count": smallest_count,
                "imbalance_ratio": imbalance_ratio,
            }
        )
        entropy_rows.append(
            {
                "label_dimension": column,
                "represented_classes": represented_classes,
                "entropy_bits": entropy_bits,
                "maximum_entropy_bits": max_entropy_bits,
                "normalized_entropy": normalized_entropy,
            }
        )

    return pd.DataFrame(imbalance_rows), pd.DataFrame(entropy_rows)


def build_length_statistics(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add length features and return their descriptive statistics."""

    enriched = df.copy()
    enriched["post_word_count"] = enriched["post_text"].map(word_count)
    enriched["expectation_word_count"] = enriched["expectation_text"].map(word_count)
    enriched["post_character_count"] = enriched["post_text"].map(character_count)
    enriched["expectation_character_count"] = enriched["expectation_text"].map(character_count)

    rows: list[dict[str, Any]] = []
    for metric in [
        "post_word_count",
        "expectation_word_count",
        "post_character_count",
        "expectation_character_count",
    ]:
        stats = descriptive_statistics(enriched[metric])
        rows.append({"metric": metric, **stats})

    return enriched, pd.DataFrame(rows)


def build_missing_values_table(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize null and blank-string values per column."""

    rows: list[dict[str, Any]] = []
    for column in df.columns:
        missing = int(df[column].isna().sum())
        blank = 0
        if pd.api.types.is_object_dtype(df[column]) or pd.api.types.is_string_dtype(df[column]):
            blank = int(df[column].fillna("").astype(str).str.strip().eq("").sum() - missing)
        rows.append(
            {
                "column": column,
                "missing_values": missing,
                "blank_strings": max(blank, 0),
                "total_problematic": missing + max(blank, 0),
                "percentage_problematic": (missing + max(blank, 0)) / len(df) * 100,
            }
        )
    return pd.DataFrame(rows)


def build_duplicate_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Report duplicate checks matching the preprocessing definition."""

    rows = [
        {
            "duplicate_definition": "Exact duplicate across all columns",
            "duplicate_rows": int(df.duplicated().sum()),
        },
        {
            "duplicate_definition": "Classifier-perspective duplicate (post_id excluded)",
            "duplicate_rows": int(df.duplicated(subset=DUPLICATE_SUBSET).sum()),
        },
        {
            "duplicate_definition": "Duplicate expectation text regardless of context/labels",
            "duplicate_rows": int(df.duplicated(subset=["expectation_text"]).sum()),
        },
        {
            "duplicate_definition": "Duplicate post text regardless of post_id",
            "duplicate_rows": int(df.duplicated(subset=["post_text"]).sum()),
        },
    ]
    return pd.DataFrame(rows)


def build_split_summary(
    assigned_df: pd.DataFrame,
    split_sets: Mapping[str, set[str]],
) -> pd.DataFrame:
    """Summarize both expectation-level and post-level split sizes."""

    rows: list[dict[str, Any]] = []
    total_rows = len(assigned_df)
    total_posts = assigned_df["post_id"].nunique()

    for split_name in SPLIT_KEYS:
        subset = assigned_df[assigned_df["split"] == split_name]
        row_count = len(subset)
        post_count = int(subset["post_id"].nunique())
        rows.append(
            {
                "split": split_name,
                "expectation_instances": row_count,
                "expectation_percentage": row_count / total_rows * 100,
                "unique_posts": post_count,
                "post_percentage": post_count / total_posts * 100,
                "post_ids_listed_in_split_file": len(split_sets[split_name]),
                "mean_expectations_per_post": row_count / post_count if post_count else math.nan,
            }
        )
    return pd.DataFrame(rows)


def build_rejection_summary(rejected_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize rejected rows by reason."""

    if rejected_df.empty or "rejection_reason" not in rejected_df.columns:
        return pd.DataFrame(columns=["rejection_reason", "count", "percentage"])

    counts = rejected_df["rejection_reason"].value_counts(dropna=False)
    table = counts.rename_axis("rejection_reason").reset_index(name="count")
    table["percentage"] = table["count"] / len(rejected_df) * 100
    return table


def build_provenance_table(
    dataset_path: Path,
    preprocessing_report_path: Path,
    rejected_rows_path: Path,
    split_path: Path,
    preprocessing_report: Mapping[str, Any],
    computed_hash: str,
) -> pd.DataFrame:
    """Create a compact provenance table for reproducibility."""

    values = [
        ("Dataset version", preprocessing_report.get("dataset_version", DATASET_VERSION)),
        ("Generation run ID", GENERATION_RUN_METADATA["run_id"]),
        ("Generation model", GENERATION_RUN_METADATA["model_name"]),
        ("Generation timestamp", GENERATION_RUN_METADATA["generation_timestamp"]),
        ("Random seed", GENERATION_RUN_METADATA["random_seed"]),
        ("Processed dataset", str(dataset_path)),
        ("Preprocessing report", str(preprocessing_report_path)),
        ("Rejected rows", str(rejected_rows_path)),
        ("Split indices", str(split_path)),
        ("Raw source recorded in report", preprocessing_report.get("source_file")),
        ("Dataset SHA-256 (computed)", computed_hash),
        ("Dataset SHA-256 (report)", preprocessing_report.get("dataset_hash")),
        ("Analysis timestamp UTC", datetime.now(timezone.utc).isoformat()),
    ]
    return pd.DataFrame(values, columns=["field", "value"])


def create_markdown_report(
    output_path: Path,
    dataset_at_a_glance: pd.DataFrame,
    provenance: pd.DataFrame,
    preprocessing: pd.DataFrame,
    dataset_summary: pd.DataFrame,
    expectations_per_post_statistics: pd.DataFrame,
    length_statistics: pd.DataFrame,
    missing_values: pd.DataFrame,
    duplicate_summary: pd.DataFrame,
    rejection_summary: pd.DataFrame,
    distributions: Mapping[str, pd.DataFrame],
    class_imbalance: pd.DataFrame,
    label_entropy: pd.DataFrame,
    split_summary: pd.DataFrame,
    split_distributions: Mapping[str, pd.DataFrame],
    integrity_checks: pd.DataFrame,
) -> None:
    """Write the complete six-section human-readable analysis report."""

    def markdown_table(table: pd.DataFrame) -> str:
        if table.empty:
            return "_No rows to report._"
        return table.to_markdown(index=False)

    passed = int((integrity_checks["status"] == "PASS").sum())
    failed = int((integrity_checks["status"] == "FAIL").sum())

    sections = [
        "# Processed Synthetic Dataset Report",
        "",
        "This report documents the final expectation-level synthetic dataset used by the classifier pipeline. Raw-generation quality and prompt-strategy comparisons belong to the separate raw-data analyses.",
        "",
        "## Dataset at a Glance",
        "",
        markdown_table(dataset_at_a_glance),
        "",
        "## 1. Dataset Provenance",
        "",
        markdown_table(provenance),
        "",
        "## 2. Preprocessing Summary",
        "",
        markdown_table(preprocessing),
        "",
        "### Rejected Rows",
        "",
        markdown_table(rejection_summary),
        "",
        "## 3. Final Processed-Dataset Statistics",
        "",
        markdown_table(dataset_summary),
        "",
        "### Expectations per Post",
        "",
        markdown_table(expectations_per_post_statistics),
        "",
        "### Text-Length Statistics",
        "",
        markdown_table(length_statistics),
        "",
        "### Missing and Blank Values",
        "",
        markdown_table(missing_values),
        "",
        "### Duplicate Checks",
        "",
        markdown_table(duplicate_summary),
        "",
        "## 4. Label and Metadata Distributions",
        "",
    ]

    for name, table in distributions.items():
        sections.extend([f"### {name.replace('_', ' ').title()}", "", markdown_table(table), ""])

    sections.extend(
        [
            "### Class Imbalance Summary",
            "",
            "The imbalance ratio is the largest non-zero class count divided by the smallest non-zero class count.",
            "",
            markdown_table(class_imbalance),
            "",
            "### Label Entropy",
            "",
            "Entropy is reported in bits. Normalized entropy ranges from 0 (fully concentrated) to 1 (uniform across represented classes).",
            "",
            markdown_table(label_entropy),
            "",
        ]
    )

    sections.extend(
        [
            "## 5. Classification Split Analysis",
            "",
            "The split file contains post IDs, while classifier sizes are expectation-level row counts. Splitting by post ID prevents expectations from the same source post from crossing partitions.",
            "",
            markdown_table(split_summary),
            "",
        ]
    )

    for name, table in split_distributions.items():
        sections.extend(
            [
                f"### {name.replace('_', ' ').title()} by Split",
                "",
                markdown_table(table),
                "",
            ]
        )

    sections.extend(
        [
            "## 6. Data-Integrity and Leakage Checks",
            "",
            f"**Checks passed:** {passed}  ",
            f"**Checks failed:** {failed}",
            "",
            markdown_table(integrity_checks),
            "",
            "## Suggested Thesis Wording",
            "",
            "The synthetic generation run produced 998 valid posts and four failed generations. Flattening yielded 1,282 expectation instances. Following schema and label validation, one invalid instance was rejected and no classifier-perspective duplicates were removed, resulting in a final processed dataset of 1,281 expectation instances from 997 unique posts. The classifier partitions were constructed at the post level to prevent source-post leakage, yielding 888 training, 200 validation, and 193 test expectation instances.",
            "",
            "The exact values above should be retained only while the integrity checks pass against the current input files.",
        ]
    )

    output_path.write_text("\n".join(sections), encoding="utf-8")


def create_integrity_markdown(output_path: Path, checks: pd.DataFrame) -> None:
    """Write a concise standalone integrity report."""

    lines = ["# Synthetic Dataset Integrity Report", ""]
    for row in checks.itertuples(index=False):
        symbol = "PASS" if row.status == "PASS" else "FAIL"
        lines.append(f"## {symbol}: {row.check}")
        lines.append("")
        lines.append(str(row.details))
        lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


# -----------------------------------------------------------------------------
# MAIN ANALYSIS
# -----------------------------------------------------------------------------


def parse_arguments() -> argparse.Namespace:
    """Parse optional path overrides."""

    parser = argparse.ArgumentParser(
        description="Analyse the final processed synthetic classifier dataset."
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--preprocessing-report", type=Path, default=None)
    parser.add_argument("--rejected-rows", type=Path, default=None)
    parser.add_argument("--split-indices", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    """Run the complete processed synthetic dataset analysis."""

    args = parse_arguments()

    script_location = Path(__file__).resolve().parent
    repository_root = (
        args.repo_root.resolve()
        if args.repo_root is not None
        else find_repository_root(script_location)
    )

    dataset_path = resolve_path(repository_root, args.dataset, DEFAULT_DATASET_RELATIVE)
    report_path = resolve_path(
        repository_root, args.preprocessing_report, DEFAULT_PREPROCESSING_REPORT_RELATIVE
    )
    rejected_path = resolve_path(
        repository_root, args.rejected_rows, DEFAULT_REJECTED_ROWS_RELATIVE
    )
    split_path = resolve_path(
        repository_root, args.split_indices, DEFAULT_SPLIT_INDICES_RELATIVE
    )
    output_root = resolve_path(repository_root, args.output_dir, DEFAULT_OUTPUT_RELATIVE)

    print("=" * 78)
    print("PROCESSED SYNTHETIC DATASET ANALYSIS")
    print("=" * 78)
    print(f"Repository root:       {repository_root}")
    print(f"Processed dataset:     {dataset_path}")
    print(f"Preprocessing report:  {report_path}")
    print(f"Rejected rows:         {rejected_path}")
    print(f"Split indices:         {split_path}")
    print(f"Output directory:      {output_root}")

    for path, description in [
        (dataset_path, "processed synthetic dataset"),
        (report_path, "preprocessing report"),
        (rejected_path, "rejected-row audit file"),
        (split_path, "classification split file"),
    ]:
        require_file(path, description)

    directories = ensure_directories(output_root)

    print("\n[1/8] Loading input files...")
    df = load_csv(dataset_path)
    rejected_df = load_csv(rejected_path)
    preprocessing_report = load_json(report_path)
    split_data = load_json(split_path)
    validate_schema(df)

    # Normalize identifiers once so all downstream joins/checks are stable.
    df["post_id"] = normalize_identifier_series(df["post_id"])
    if "post_id" in rejected_df.columns:
        rejected_df["post_id"] = normalize_identifier_series(rejected_df["post_id"])

    computed_hash = calculate_sha256(dataset_path)
    split_sets = prepare_split_sets(split_data)

    print(f"      Loaded {len(df):,} expectation rows from {df['post_id'].nunique():,} posts.")
    print(f"      Loaded {len(rejected_df):,} rejected row(s).")

    print("\n[2/8] Assigning post-level classification splits...")
    assigned_df = assign_splits(df, split_sets)
    for split_name in SPLIT_KEYS:
        split_rows = int((assigned_df["split"] == split_name).sum())
        split_posts = int(assigned_df.loc[assigned_df["split"] == split_name, "post_id"].nunique())
        print(f"      {split_name.title():10s}: {split_rows:4d} expectations, {split_posts:3d} posts")

    print("\n[3/8] Computing dataset, preprocessing, and length statistics...")
    provenance = build_provenance_table(
        dataset_path,
        report_path,
        rejected_path,
        split_path,
        preprocessing_report,
        computed_hash,
    )
    preprocessing_table = build_preprocessing_table(preprocessing_report)
    dataset_summary = build_dataset_summary(df, preprocessing_report, rejected_df)
    enriched_df, length_statistics = build_length_statistics(assigned_df)
    missing_values = build_missing_values_table(df)
    duplicate_summary = build_duplicate_summary(df)
    rejection_summary = build_rejection_summary(rejected_df)
    expectations_per_post = (
        df.groupby("post_id").size().rename("expectation_count").reset_index()
    )

    print("\n[4/8] Computing overall label and metadata distributions...")
    distributions: dict[str, pd.DataFrame] = {}
    for column in [*LABEL_COLUMNS, *METADATA_COLUMNS]:
        order = EXPECTED_LABELS.get(column)
        distributions[column] = distribution_table(df, column, order)
        print(f"      {column}: {len(distributions[column])} categories")

    print("\n[5/8] Computing split summaries and balance tables...")
    split_summary = build_split_summary(assigned_df, split_sets)
    dataset_at_a_glance = build_dataset_at_a_glance(df, split_summary)
    expectations_per_post_statistics = build_expectations_per_post_statistics(
        expectations_per_post
    )
    class_imbalance, label_entropy = build_class_balance_tables(distributions)
    split_distributions: dict[str, pd.DataFrame] = {}
    for column in LABEL_COLUMNS:
        split_distributions[column] = label_distribution_by_split(
            assigned_df, column, EXPECTED_LABELS[column]
        )

    print("      Added dataset-at-a-glance and expectations-per-post summaries.")
    for row in class_imbalance.itertuples(index=False):
        print(
            f"      {row.label_dimension}: imbalance ratio="
            f"{row.imbalance_ratio:.2f}"
        )
    for row in label_entropy.itertuples(index=False):
        print(
            f"      {row.label_dimension}: normalized entropy="
            f"{row.normalized_entropy:.3f}"
        )

    print("\n[6/8] Running integrity and leakage checks...")
    integrity_checks = build_integrity_checks(
        df,
        assigned_df,
        split_sets,
        preprocessing_report,
        rejected_df,
        computed_hash,
    )
    failed_checks = integrity_checks[integrity_checks["status"] == "FAIL"]
    for row in integrity_checks.itertuples(index=False):
        print(f"      [{row.status}] {row.check}: {row.details}")

    print("\n[7/8] Writing CSV and LaTeX tables...")
    table_specs = [
        (dataset_at_a_glance, "dataset_at_a_glance", "Processed synthetic dataset at a glance.", "tab:synthetic-at-a-glance"),
        (provenance, "dataset_provenance", "Processed synthetic dataset provenance.", "tab:synthetic-provenance"),
        (preprocessing_table, "preprocessing_summary", "Raw-to-processed synthetic dataset summary.", "tab:synthetic-preprocessing"),
        (dataset_summary, "processed_dataset_summary", "Summary statistics for the processed synthetic dataset.", "tab:synthetic-summary"),
        (length_statistics, "text_length_statistics", "Post and expectation text-length statistics.", "tab:synthetic-lengths"),
        (missing_values, "missing_values", "Missing and blank values in the processed dataset.", "tab:synthetic-missing"),
        (duplicate_summary, "duplicate_summary", "Duplicate checks for the processed dataset.", "tab:synthetic-duplicates"),
        (rejection_summary, "rejection_summary", "Rejected synthetic expectation instances by reason.", "tab:synthetic-rejections"),
        (expectations_per_post, "expectations_per_post", "Number of expectation instances per synthetic post.", "tab:synthetic-expectations-per-post"),
        (expectations_per_post_statistics, "expectations_per_post_statistics", "Descriptive statistics for expectation instances per synthetic post.", "tab:synthetic-expectations-per-post-statistics"),
        (class_imbalance, "class_imbalance", "Class imbalance ratios for the synthetic classifier labels.", "tab:synthetic-class-imbalance"),
        (label_entropy, "label_entropy", "Shannon entropy and normalized entropy for the synthetic classifier labels.", "tab:synthetic-label-entropy"),
        (split_summary, "classification_split_summary", "Post-level and expectation-level classification split sizes.", "tab:synthetic-splits"),
        (integrity_checks, "data_integrity_checks", "Data-integrity and split-leakage checks.", "tab:synthetic-integrity"),
    ]

    for table, stem, caption, label in table_specs:
        save_table(table, stem, directories, caption, label)

    for column, table in distributions.items():
        save_table(
            table,
            f"distribution_{column}",
            directories,
            f"Distribution of {column.replace('_', ' ')} in the processed synthetic dataset.",
            f"tab:synthetic-{column.replace('_', '-')}",
        )

    for column, table in split_distributions.items():
        save_table(
            table,
            f"distribution_{column}_by_split",
            directories,
            f"Distribution of {column.replace('_', ' ')} by classification split.",
            f"tab:synthetic-{column.replace('_', '-')}-split",
        )

    # Save row-level split assignments for reproducible downstream inspection.
    enriched_df.drop(columns=["split_memberships"]).to_csv(
        directories["data"] / "processed_dataset_with_split_assignments.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n[8/8] Generating figures and reports...")
    save_histogram(
        expectations_per_post["expectation_count"],
        "Expectations per Synthetic Post",
        "Expectation instances per post",
        directories["figures"] / "expectations_per_post.png",
        integer_bins=True,
    )
    save_histogram(
        enriched_df["post_word_count"],
        "Synthetic Post Length Distribution",
        "Post length (words)",
        directories["figures"] / "post_word_length_distribution.png",
    )
    save_histogram(
        enriched_df["expectation_word_count"],
        "Synthetic Expectation Length Distribution",
        "Expectation length (words)",
        directories["figures"] / "expectation_word_length_distribution.png",
    )

    for column, table in distributions.items():
        horizontal = column in {"subreddit", "source"}
        save_bar_chart(
            table,
            column,
            "count",
            f"{column.replace('_', ' ').title()} Distribution",
            column.replace("_", " ").title(),
            "Expectation instances",
            directories["figures"] / f"distribution_{column}.png",
            horizontal=horizontal,
        )

    save_bar_chart(
        split_summary,
        "split",
        "expectation_instances",
        "Classification Split Sizes",
        "Split",
        "Expectation instances",
        directories["figures"] / "classification_split_sizes.png",
    )

    for column, table in split_distributions.items():
        save_stacked_split_chart(
            table,
            column,
            directories["figures"] / f"distribution_{column}_by_split.png",
        )

    summary_payload = {
        "analysis": {
            "script": Path(__file__).name,
            "analysis_time_utc": datetime.now(timezone.utc).isoformat(),
            "repository_root": str(repository_root),
            "output_directory": str(output_root),
        },
        "generation_run_metadata": GENERATION_RUN_METADATA,
        "provenance": dict(provenance.itertuples(index=False, name=None)),
        "preprocessing": preprocessing_report,
        "processed_dataset": {
            "rows": len(df),
            "unique_posts": int(df["post_id"].nunique()),
            "dataset_sha256_computed": computed_hash,
            "summary": dataset_summary.to_dict(orient="records"),
            "dataset_at_a_glance": dataset_at_a_glance.to_dict(orient="records"),
            "expectations_per_post_statistics": expectations_per_post_statistics.to_dict(orient="records"),
            "class_imbalance": class_imbalance.to_dict(orient="records"),
            "label_entropy": label_entropy.to_dict(orient="records"),
            "length_statistics": length_statistics.to_dict(orient="records"),
            "missing_values": missing_values.to_dict(orient="records"),
            "duplicate_summary": duplicate_summary.to_dict(orient="records"),
            "rejection_summary": rejection_summary.to_dict(orient="records"),
            "distributions": {
                column: table.to_dict(orient="records")
                for column, table in distributions.items()
            },
        },
        "classification_splits": {
            "summary": split_summary.to_dict(orient="records"),
            "label_distributions": {
                column: table.to_dict(orient="records")
                for column, table in split_distributions.items()
            },
        },
        "integrity_checks": integrity_checks.to_dict(orient="records"),
        "all_integrity_checks_passed": failed_checks.empty,
    }
    (directories["reports"] / "processed_dataset_summary.json").write_text(
        json.dumps(json_safe(summary_payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # A compact source of the exact statistics most likely to be cited in the
    # thesis, avoiding manual extraction from several separate output tables.
    thesis_statistics = {
        "dataset": {
            "version": preprocessing_report.get("dataset_version", DATASET_VERSION),
            "unique_posts": int(df["post_id"].nunique()),
            "expectation_instances": int(len(df)),
            "subreddits": int(df["subreddit"].nunique()),
            "generation_strategies": int(df["strategy"].nunique()),
            "sha256": computed_hash,
        },
        "classification_splits": split_summary.to_dict(orient="records"),
        "expectations_per_post": dict(
            expectations_per_post_statistics.itertuples(index=False, name=None)
        ),
        "label_distributions": {
            column: table.to_dict(orient="records")
            for column, table in distributions.items()
        },
        "class_imbalance": class_imbalance.to_dict(orient="records"),
        "label_entropy": label_entropy.to_dict(orient="records"),
        "integrity": {
            "all_checks_passed": bool(failed_checks.empty),
            "checks_passed": int((integrity_checks["status"] == "PASS").sum()),
            "checks_failed": int((integrity_checks["status"] == "FAIL").sum()),
        },
    }
    (directories["reports"] / "thesis_statistics.json").write_text(
        json.dumps(json_safe(thesis_statistics), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    create_markdown_report(
        directories["reports"] / "processed_dataset_report.md",
        dataset_at_a_glance,
        provenance,
        preprocessing_table,
        dataset_summary,
        expectations_per_post_statistics,
        length_statistics,
        missing_values,
        duplicate_summary,
        rejection_summary,
        distributions,
        class_imbalance,
        label_entropy,
        split_summary,
        split_distributions,
        integrity_checks,
    )
    create_integrity_markdown(
        directories["reports"] / "data_integrity_report.md",
        integrity_checks,
    )

    print("\n" + "=" * 78)
    if failed_checks.empty:
        print("ANALYSIS COMPLETED SUCCESSFULLY — ALL INTEGRITY CHECKS PASSED")
    else:
        print(f"ANALYSIS COMPLETED WITH {len(failed_checks)} FAILED INTEGRITY CHECK(S)")
    print("=" * 78)
    print(f"Figures: {directories['figures']}")
    print(f"CSV tables: {directories['tables_csv']}")
    print(f"LaTeX tables: {directories['tables_latex']}")
    print(f"Reports: {directories['reports']}")
    print(f"Split-enriched data: {directories['data']}")

    return 0 if failed_checks.empty else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # Provide a concise terminal failure message.
        print("\nERROR: Processed synthetic dataset analysis failed.", file=sys.stderr)
        print(f"Reason: {error}", file=sys.stderr)
        raise
