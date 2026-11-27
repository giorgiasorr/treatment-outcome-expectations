"""
analyze_synthetic_gold_standard.py

Construct and analyse the final human-validated synthetic gold-standard
benchmark used to assess synthetic annotation quality and downstream models.

This script is deliberately separate from:

1. analyze_processed_synthetic_dataset.py
   Describes the full processed synthetic classifier dataset.

2. evaluate_synthetic_annotation.py
   Compares original LLM annotations with human validation decisions.

The present script answers a different question:

    What does the final human-approved synthetic benchmark contain?

Gold-standard construction rules
--------------------------------
The manual validation workbook is treated as authoritative.

- status="confirmed"
    Keep the human-approved expectation and labels.

- status="wrong_span"
    Keep the corrected expectation span and human-approved labels.

- status="missing_expectation"
    Add the human-added expectation and labels.

- status="not_an_expectation"
    Exclude the row from the final gold standard.

- status="ambiguous"
    Exclude the row from the primary benchmark and report it separately.

Expected input
--------------
Resolved relative to the repository root:

    data/annotations/synthetic_validation/
        synthetic_test_validation.xlsx

Default output
--------------
    results/synthetic_gold_standard/
        data/
        figures/
        reports/
        tables/csv/
        tables/latex/

Main outputs
------------
Data:
    synthetic_gold_standard.csv
    gold_standard_posts.csv
    excluded_ambiguous_cases.csv
    removed_non_expectations.csv

Tables:
    dataset_at_a_glance
    annotation_status_summary
    annotation_action_summary
    annotation_change_summary
    expectations_per_post_statistics
    expectations_per_post_frequency
    text_length_statistics
    class_imbalance
    label_entropy
    label and metadata distributions
    missing_values
    duplicate_summary
    integrity_checks

Reports:
    synthetic_gold_standard_report.md
    synthetic_gold_standard_summary.json
    thesis_statistics.json
    data_integrity_report.md

Run from anywhere inside the repository:
    python thesis/src/data/analysis/analyze_synthetic_gold_standard.py

Optional overrides:
    python ... --manual-file path/to/workbook.xlsx
               --output-dir path/to/results
               --repo-root path/to/repository
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import unicodedata
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------

DEFAULT_MANUAL_FILE_RELATIVE = Path(
    "data/annotations/synthetic_validation/synthetic_test_validation.xlsx"
)
DEFAULT_OUTPUT_RELATIVE = Path("results/synthetic_gold_standard")

REQUIRED_COLUMNS = [
    "annotation_id",
    "post_id",
    "subreddit",
    "strategy",
    "post_text",
    "expectation_text",
    "dataset_type",
    "is_expectation",
    "outcome_type",
    "certainty",
    "temporal",
    "source",
    "status",
    "annotation_action",
    "annotator_notes",
]

LABEL_COLUMNS = ["outcome_type", "certainty", "temporal", "source"]
METADATA_COLUMNS = ["strategy", "subreddit"]
TEXT_COLUMNS = ["post_text", "expectation_text", "annotator_notes"]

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

VALID_STATUSES = [
    "confirmed",
    "wrong_span",
    "not_an_expectation",
    "missing_expectation",
    "ambiguous",
]

VALID_ACTIONS = [
    "keep",
    "modify",
    "remove",
    "add_new",
]

EXPECTED_ACTIONS: Mapping[str, set[str]] = {
    "confirmed": {"keep"},
    "wrong_span": {"modify"},
    "not_an_expectation": {"remove"},
    "missing_expectation": {"add_new"},
    "ambiguous": {"keep", "modify"},
}

EXPECTED_IS_EXPECTATION: Mapping[str, bool] = {
    "confirmed": True,
    "wrong_span": True,
    "not_an_expectation": False,
    "missing_expectation": True,
}

INCLUDED_GOLD_STATUSES = {
    "confirmed",
    "wrong_span",
    "missing_expectation",
}

EXCLUDED_AMBIGUOUS_STATUS = "ambiguous"
REMOVED_STATUS = "not_an_expectation"

GOLD_ORIGIN_ORDER = [
    "confirmed_original",
    "corrected_span",
    "human_added",
]

MOJIBAKE_MARKERS = (
    "â€™",
    "â€˜",
    "â€œ",
    "â€\x9d",
    "â€“",
    "â€”",
    "â€¦",
    "Â",
    "Ã",
    "ðŸ",
)


# -----------------------------------------------------------------------------
# PATH AND FILE UTILITIES
# -----------------------------------------------------------------------------


def find_repository_root(start: Path) -> Path:
    """Find a likely repository root by walking upwards from *start*."""

    start = start.resolve()
    candidates = [start, *start.parents]

    for candidate in candidates:
        has_data = (candidate / "data").exists()
        has_project_marker = (
            (candidate / "src").exists()
            or (candidate / "results").exists()
            or (candidate / "thesis").exists()
        )
        if has_data and has_project_marker:
            return candidate

    return Path.cwd().resolve()


def resolve_path(
    root: Path,
    value: Path | None,
    default_relative: Path,
) -> Path:
    """Resolve a CLI path, treating relative paths as repository-relative."""

    selected = value if value is not None else default_relative
    return (
        selected.resolve()
        if selected.is_absolute()
        else (root / selected).resolve()
    )


def ensure_directories(output_root: Path) -> dict[str, Path]:
    """Create and return the output directory structure."""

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
    """Raise a clear error if a required input file does not exist."""

    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")


def calculate_sha256(path: Path) -> str:
    """Calculate the SHA-256 fingerprint of a file."""

    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


# -----------------------------------------------------------------------------
# NORMALIZATION AND GENERAL HELPERS
# -----------------------------------------------------------------------------


def canonicalize_identifier(value: Any) -> str:
    """Normalize identifiers from Excel into stable strings."""

    if pd.isna(value):
        return ""

    if isinstance(value, float) and value.is_integer():
        return str(int(value))

    text = str(value).strip()

    if re.fullmatch(r"-?\d+\.0", text):
        return text[:-2]

    return text


def normalize_token(value: Any) -> str:
    """Normalize categorical status/action tokens."""

    if pd.isna(value):
        return ""

    text = unicodedata.normalize("NFKC", str(value))
    text = text.strip().casefold()
    text = re.sub(r"[\s\-]+", "_", text)
    text = re.sub(r"_+", "_", text)
    return text


def normalize_label(value: Any) -> str:
    """Normalize categorical annotation labels."""

    if pd.isna(value):
        return ""

    text = unicodedata.normalize("NFKC", str(value))
    text = re.sub(r"\s+", " ", text)
    return text.strip().casefold()


def normalize_boolean(value: Any) -> bool | None:
    """Convert common spreadsheet boolean representations."""

    if pd.isna(value):
        return None

    if isinstance(value, bool):
        return value

    if isinstance(value, (int, np.integer)):
        if value == 1:
            return True
        if value == 0:
            return False

    if isinstance(value, float):
        if value == 1.0:
            return True
        if value == 0.0:
            return False

    token = normalize_token(value)

    if token in {"true", "yes", "y", "1", "expectation"}:
        return True

    if token in {"false", "no", "n", "0", "not_expectation"}:
        return False

    return None


def suspicious_text_score(text: str) -> int:
    """Count common mojibake markers in a string."""

    return sum(text.count(marker) for marker in MOJIBAKE_MARKERS)


def repair_mojibake(value: Any) -> Any:
    """Repair common UTF-8 text decoded as Windows-1252 or Latin-1."""

    if not isinstance(value, str):
        return value

    if suspicious_text_score(value) == 0:
        return value

    candidates: list[str] = []

    for encoding in ("cp1252", "latin1"):
        try:
            candidates.append(value.encode(encoding).decode("utf-8"))
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue

    if not candidates:
        return value

    best = min(candidates, key=suspicious_text_score)

    return best if suspicious_text_score(best) < suspicious_text_score(value) else value


def normalize_text(value: Any) -> str:
    """Conservatively normalize text for duplicate and integrity checks."""

    if pd.isna(value):
        return ""

    text = repair_mojibake(str(value))
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def word_count(value: Any) -> int:
    """Count whitespace-delimited words."""

    text = normalize_text(value)
    return len(text.split()) if text else 0


def character_count(value: Any) -> int:
    """Count normalized text characters."""

    return len(normalize_text(value))


def descriptive_statistics(series: pd.Series) -> dict[str, float | int]:
    """Return thesis-friendly descriptive statistics."""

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
    """Create counts and percentages for one categorical variable."""

    counts = df[column].value_counts(dropna=False)

    if order is not None:
        additional = [
            value
            for value in counts.index
            if str(value) not in set(order)
        ]
        counts = counts.reindex([*order, *additional], fill_value=0)

    table = counts.rename_axis(column).reset_index(name="count")
    table[column] = table[column].fillna("<missing>").astype(str)

    total = int(table["count"].sum())
    table["percentage"] = (
        table["count"] / total * 100
        if total
        else pd.Series(dtype=float)
    )

    return table


def latex_escape(value: Any) -> str:
    """Escape common LaTeX special characters."""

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


def json_safe(value: Any) -> Any:
    """Recursively convert pandas and NumPy values to JSON-safe objects."""

    if isinstance(value, dict):
        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        value = float(value)

    if isinstance(value, float) and not math.isfinite(value):
        return None

    if value is pd.NA:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass

    return value


# -----------------------------------------------------------------------------
# INPUT LOADING AND VALIDATION
# -----------------------------------------------------------------------------


def validate_required_columns(df: pd.DataFrame) -> None:
    """Ensure that the manual workbook contains every required column."""

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            "Manual validation workbook is missing required columns: "
            + ", ".join(missing)
        )


def repair_dataframe_text(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Repair mojibake and return an audit of changed cells."""

    repaired = df.copy()
    records: list[dict[str, Any]] = []

    for column in TEXT_COLUMNS:
        if column not in repaired.columns:
            continue

        for row_index, original_value in repaired[column].items():
            repaired_value = repair_mojibake(original_value)

            if (
                isinstance(original_value, str)
                and repaired_value != original_value
            ):
                records.append(
                    {
                        "row_index": int(row_index),
                        "column": column,
                        "original_value": original_value,
                        "repaired_value": repaired_value,
                    }
                )
                repaired.at[row_index, column] = repaired_value

    audit = pd.DataFrame(
        records,
        columns=[
            "row_index",
            "column",
            "original_value",
            "repaired_value",
        ],
    )

    return repaired, audit


def load_manual_workbook(
    path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load, validate, repair, and normalize the manual workbook."""

    df = pd.read_excel(path, engine="openpyxl")
    validate_required_columns(df)

    df, repair_audit = repair_dataframe_text(df)
    df = df.copy()

    df["manual_row_id"] = np.arange(len(df), dtype=int)
    df["annotation_id_normalized"] = df["annotation_id"].map(
        canonicalize_identifier
    )
    df["post_id_normalized"] = df["post_id"].map(
        canonicalize_identifier
    )
    df["status_normalized"] = df["status"].map(normalize_token)
    df["action_normalized"] = df["annotation_action"].map(normalize_token)
    df["is_expectation_normalized"] = df["is_expectation"].map(
        normalize_boolean
    )
    df["strategy_normalized"] = df["strategy"].map(normalize_token)
    df["expectation_text_normalized"] = df["expectation_text"].map(
        normalize_text
    )
    df["post_text_normalized"] = df["post_text"].map(normalize_text)

    for column in LABEL_COLUMNS:
        df[column] = df[column].map(normalize_label)

    return df, repair_audit


# -----------------------------------------------------------------------------
# GOLD-STANDARD CONSTRUCTION
# -----------------------------------------------------------------------------


def build_post_inventory(manual_df: pd.DataFrame) -> pd.DataFrame:
    """Construct one authoritative row per reviewed post."""

    records: list[dict[str, Any]] = []

    for post_id, group in manual_df.groupby(
        "post_id_normalized",
        dropna=False,
        sort=True,
    ):
        metadata_record: dict[str, Any] = {
            "post_id": post_id,
            "reviewed_annotation_rows": len(group),
        }

        for column in ["subreddit", "strategy", "dataset_type", "post_text"]:
            non_empty = (
                group[column]
                .dropna()
                .astype(str)
                .map(str.strip)
            )
            non_empty = non_empty[non_empty.ne("")]
            unique_values = list(dict.fromkeys(non_empty.tolist()))

            metadata_record[column] = (
                unique_values[0]
                if unique_values
                else ""
            )
            metadata_record[f"{column}_unique_values"] = len(unique_values)

        records.append(metadata_record)

    return pd.DataFrame(records)


def build_gold_standard_dataset(
    manual_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Construct the final expectation-level gold dataset."""

    included = manual_df[
        manual_df["status_normalized"].isin(INCLUDED_GOLD_STATUSES)
    ].copy()

    origin_map = {
        "confirmed": "confirmed_original",
        "wrong_span": "corrected_span",
        "missing_expectation": "human_added",
    }

    included["gold_origin"] = included["status_normalized"].map(origin_map)
    included["gold_row_id"] = np.arange(len(included), dtype=int)

    selected_columns = [
        "gold_row_id",
        "annotation_id",
        "post_id_normalized",
        "subreddit",
        "strategy",
        "dataset_type",
        "post_text",
        "expectation_text",
        "outcome_type",
        "certainty",
        "temporal",
        "source",
        "gold_origin",
        "status_normalized",
        "action_normalized",
        "annotator_notes",
        "manual_row_id",
    ]

    gold_df = included[selected_columns].rename(
        columns={
            "post_id_normalized": "post_id",
            "status_normalized": "validation_status",
            "action_normalized": "annotation_action",
        }
    )

    ambiguous_df = manual_df[
        manual_df["status_normalized"].eq(EXCLUDED_AMBIGUOUS_STATUS)
    ].copy()

    removed_df = manual_df[
        manual_df["status_normalized"].eq(REMOVED_STATUS)
    ].copy()

    return gold_df, ambiguous_df, removed_df


def attach_post_expectation_counts(
    post_inventory: pd.DataFrame,
    gold_df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach final gold expectation counts to every reviewed post."""

    counts = (
        gold_df.groupby("post_id")
        .size()
        .rename("gold_expectation_count")
        .reset_index()
    )

    result = post_inventory.merge(
        counts,
        on="post_id",
        how="left",
        validate="one_to_one",
    )

    result["gold_expectation_count"] = (
        result["gold_expectation_count"]
        .fillna(0)
        .astype(int)
    )

    result["has_gold_expectation"] = (
        result["gold_expectation_count"] > 0
    )

    return result


# -----------------------------------------------------------------------------
# ANALYSIS TABLE BUILDERS
# -----------------------------------------------------------------------------


def build_provenance_table(
    manual_path: Path,
    workbook_hash: str,
) -> pd.DataFrame:
    """Create a compact provenance table."""

    rows = [
        ("Source workbook", str(manual_path)),
        ("Source workbook SHA-256", workbook_hash),
        ("Gold construction rule", "confirmed + wrong_span + missing_expectation"),
        ("Ambiguous-case policy", "excluded from primary benchmark"),
        ("Removed-row policy", "not_an_expectation excluded"),
        ("Analysis timestamp UTC", datetime.now(timezone.utc).isoformat()),
        ("Script", Path(__file__).name),
    ]

    return pd.DataFrame(rows, columns=["field", "value"])


def build_dataset_at_a_glance(
    manual_df: pd.DataFrame,
    gold_df: pd.DataFrame,
    post_df: pd.DataFrame,
) -> pd.DataFrame:
    """Create the headline benchmark summary."""

    rows = [
        ("Reviewed posts", int(post_df["post_id"].nunique())),
        (
            "Posts with at least one gold expectation",
            int(post_df["has_gold_expectation"].sum()),
        ),
        (
            "Posts with zero gold expectations",
            int((~post_df["has_gold_expectation"]).sum()),
        ),
        ("Final gold expectation instances", len(gold_df)),
        (
            "Confirmed original expectations",
            int(gold_df["gold_origin"].eq("confirmed_original").sum()),
        ),
        (
            "Corrected-span expectations",
            int(gold_df["gold_origin"].eq("corrected_span").sum()),
        ),
        (
            "Human-added expectations",
            int(gold_df["gold_origin"].eq("human_added").sum()),
        ),
        (
            "Removed non-expectations",
            int(manual_df["status_normalized"].eq("not_an_expectation").sum()),
        ),
        (
            "Ambiguous rows excluded",
            int(manual_df["status_normalized"].eq("ambiguous").sum()),
        ),
        ("Subreddits", int(gold_df["subreddit"].nunique())),
        ("Generation strategies", int(gold_df["strategy"].nunique())),
        ("Outcome classes", int(gold_df["outcome_type"].nunique())),
        ("Certainty classes", int(gold_df["certainty"].nunique())),
        ("Temporal classes", int(gold_df["temporal"].nunique())),
        ("Source classes", int(gold_df["source"].nunique())),
    ]

    return pd.DataFrame(rows, columns=["statistic", "value"])


def build_annotation_status_summary(
    manual_df: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize all manual validation statuses."""

    return distribution_table(
        manual_df,
        "status_normalized",
        VALID_STATUSES,
    ).rename(columns={"status_normalized": "status"})


def build_annotation_action_summary(
    manual_df: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize all annotation actions."""

    return distribution_table(
        manual_df,
        "action_normalized",
        VALID_ACTIONS,
    ).rename(columns={"action_normalized": "annotation_action"})


def build_annotation_change_summary(
    manual_df: pd.DataFrame,
    gold_df: pd.DataFrame,
) -> pd.DataFrame:
    """Create a thesis-facing summary of human annotation changes."""

    changed_rows = manual_df[
        manual_df["status_normalized"].isin(
            {
                "wrong_span",
                "not_an_expectation",
                "missing_expectation",
            }
        )
    ]

    rows = [
        (
            "Reviewed annotation rows",
            len(manual_df),
            100.0 if len(manual_df) else 0.0,
        ),
        (
            "Confirmed without structural change",
            int(manual_df["status_normalized"].eq("confirmed").sum()),
            safe_percentage(
                int(manual_df["status_normalized"].eq("confirmed").sum()),
                len(manual_df),
            ),
        ),
        (
            "Expectations requiring span correction",
            int(manual_df["status_normalized"].eq("wrong_span").sum()),
            safe_percentage(
                int(manual_df["status_normalized"].eq("wrong_span").sum()),
                len(manual_df),
            ),
        ),
        (
            "Removed non-expectations",
            int(manual_df["status_normalized"].eq("not_an_expectation").sum()),
            safe_percentage(
                int(manual_df["status_normalized"].eq("not_an_expectation").sum()),
                len(manual_df),
            ),
        ),
        (
            "Human-added missing expectations",
            int(manual_df["status_normalized"].eq("missing_expectation").sum()),
            safe_percentage(
                int(manual_df["status_normalized"].eq("missing_expectation").sum()),
                len(manual_df),
            ),
        ),
        (
            "Ambiguous rows excluded",
            int(manual_df["status_normalized"].eq("ambiguous").sum()),
            safe_percentage(
                int(manual_df["status_normalized"].eq("ambiguous").sum()),
                len(manual_df),
            ),
        ),
        (
            "Rows requiring a structural edit",
            len(changed_rows),
            safe_percentage(len(changed_rows), len(manual_df)),
        ),
        (
            "Final gold expectation instances",
            len(gold_df),
            math.nan,
        ),
    ]

    return pd.DataFrame(
        rows,
        columns=["measure", "count", "percentage_of_reviewed_rows"],
    )


def safe_percentage(numerator: int | float, denominator: int | float) -> float:
    """Return a percentage while safely handling zero denominators."""

    return float(numerator / denominator * 100) if denominator else 0.0


def build_expectations_per_post_tables(
    post_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build descriptive and frequency tables for expectations per post."""

    counts = post_df["gold_expectation_count"]

    statistics = pd.DataFrame(
        [
            {
                "metric": "gold_expectations_per_reviewed_post",
                **descriptive_statistics(counts),
                "posts_with_zero_expectations": int(counts.eq(0).sum()),
                "posts_with_one_expectation": int(counts.eq(1).sum()),
                "posts_with_multiple_expectations": int(counts.gt(1).sum()),
            }
        ]
    )

    frequency = (
        counts.value_counts()
        .sort_index()
        .rename_axis("expectations_per_post")
        .reset_index(name="post_count")
    )

    frequency["percentage_of_reviewed_posts"] = (
        frequency["post_count"] / len(post_df) * 100
        if len(post_df)
        else 0.0
    )

    return statistics, frequency


def build_text_statistics(
    gold_df: pd.DataFrame,
    post_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Calculate post and expectation text statistics."""

    enriched_gold = gold_df.copy()
    enriched_posts = post_df.copy()

    enriched_gold["expectation_word_count"] = (
        enriched_gold["expectation_text"].map(word_count)
    )
    enriched_gold["expectation_character_count"] = (
        enriched_gold["expectation_text"].map(character_count)
    )

    enriched_posts["post_word_count"] = enriched_posts["post_text"].map(word_count)
    enriched_posts["post_character_count"] = (
        enriched_posts["post_text"].map(character_count)
    )

    rows: list[dict[str, Any]] = []

    metric_sources = {
        "post_word_count": enriched_posts["post_word_count"],
        "post_character_count": enriched_posts["post_character_count"],
        "expectation_word_count": enriched_gold["expectation_word_count"],
        "expectation_character_count": enriched_gold[
            "expectation_character_count"
        ],
    }

    for metric, series in metric_sources.items():
        rows.append({"metric": metric, **descriptive_statistics(series)})

    return enriched_gold, enriched_posts, pd.DataFrame(rows)


def build_missing_values_table(
    gold_df: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize missing and blank values in the final gold dataset."""

    rows: list[dict[str, Any]] = []

    for column in gold_df.columns:
        missing = int(gold_df[column].isna().sum())
        blank = 0

        if (
            pd.api.types.is_object_dtype(gold_df[column])
            or pd.api.types.is_string_dtype(gold_df[column])
        ):
            blank = int(
                gold_df[column]
                .fillna("")
                .astype(str)
                .str.strip()
                .eq("")
                .sum()
                - missing
            )

        blank = max(blank, 0)
        total_problematic = missing + blank

        rows.append(
            {
                "column": column,
                "missing_values": missing,
                "blank_strings": blank,
                "total_problematic": total_problematic,
                "percentage_problematic": safe_percentage(
                    total_problematic,
                    len(gold_df),
                ),
            }
        )

    return pd.DataFrame(rows)


def build_duplicate_summary(
    gold_df: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize exact and semantic duplicate checks."""

    normalized = gold_df.copy()
    normalized["normalized_post_text"] = normalized["post_text"].map(normalize_text)
    normalized["normalized_expectation_text"] = normalized[
        "expectation_text"
    ].map(normalize_text)

    rows = [
        {
            "duplicate_definition": "Exact duplicate across all exported gold columns",
            "duplicate_rows": int(gold_df.duplicated().sum()),
        },
        {
            "duplicate_definition": "Duplicate gold expectation within the same post",
            "duplicate_rows": int(
                normalized.duplicated(
                    subset=["post_id", "normalized_expectation_text"]
                ).sum()
            ),
        },
        {
            "duplicate_definition": "Duplicate expectation text across different posts",
            "duplicate_rows": int(
                normalized.duplicated(
                    subset=["normalized_expectation_text"]
                ).sum()
            ),
        },
        {
            "duplicate_definition": "Duplicate normalized post text across post IDs",
            "duplicate_rows": int(
                normalized.duplicated(
                    subset=["normalized_post_text"]
                ).sum()
            ),
        },
    ]

    return pd.DataFrame(rows)


def build_class_imbalance(
    distributions: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Calculate largest-to-smallest non-zero class ratios."""

    rows: list[dict[str, Any]] = []

    for label in LABEL_COLUMNS:
        table = distributions[label]
        non_zero = table[table["count"] > 0].copy()

        if non_zero.empty:
            rows.append(
                {
                    "label": label,
                    "largest_class": None,
                    "largest_count": 0,
                    "smallest_class": None,
                    "smallest_count": 0,
                    "imbalance_ratio": math.nan,
                }
            )
            continue

        largest = non_zero.loc[non_zero["count"].idxmax()]
        smallest = non_zero.loc[non_zero["count"].idxmin()]

        rows.append(
            {
                "label": label,
                "largest_class": largest[label],
                "largest_count": int(largest["count"]),
                "smallest_class": smallest[label],
                "smallest_count": int(smallest["count"]),
                "imbalance_ratio": (
                    float(largest["count"] / smallest["count"])
                    if smallest["count"]
                    else math.nan
                ),
            }
        )

    return pd.DataFrame(rows)


def build_label_entropy(
    distributions: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Calculate Shannon entropy and normalized entropy per label."""

    rows: list[dict[str, Any]] = []

    for label in LABEL_COLUMNS:
        table = distributions[label]
        counts = table["count"].astype(float)
        counts = counts[counts > 0]
        total = float(counts.sum())

        probabilities = counts / total if total else pd.Series(dtype=float)
        entropy = float(
            -(probabilities * np.log2(probabilities)).sum()
        ) if total else math.nan

        class_count = int(len(counts))
        maximum_entropy = (
            float(math.log2(class_count))
            if class_count > 1
            else 0.0
        )
        normalized_entropy = (
            entropy / maximum_entropy
            if maximum_entropy > 0
            else 0.0
        )

        rows.append(
            {
                "label": label,
                "observed_classes": class_count,
                "entropy_bits": entropy,
                "maximum_entropy_bits": maximum_entropy,
                "normalized_entropy": normalized_entropy,
            }
        )

    return pd.DataFrame(rows)


def build_integrity_checks(
    manual_df: pd.DataFrame,
    gold_df: pd.DataFrame,
    post_df: pd.DataFrame,
    repair_audit: pd.DataFrame,
) -> pd.DataFrame:
    """Build machine- and human-readable integrity checks."""

    checks: list[dict[str, Any]] = []

    def add(
        name: str,
        passed: bool,
        details: str,
        severity: str = "error",
    ) -> None:
        checks.append(
            {
                "check": name,
                "status": "PASS" if passed else "FAIL",
                "severity_if_failed": severity,
                "details": details,
            }
        )

    unknown_statuses = sorted(
        set(manual_df["status_normalized"])
        - set(VALID_STATUSES)
    )
    add(
        "Only expected annotation statuses are present",
        not unknown_statuses,
        "Unexpected statuses="
        + (", ".join(unknown_statuses) if unknown_statuses else "none"),
    )

    unknown_actions = sorted(
        set(manual_df["action_normalized"])
        - set(VALID_ACTIONS)
    )
    add(
        "Only expected annotation actions are present",
        not unknown_actions,
        "Unexpected actions="
        + (", ".join(unknown_actions) if unknown_actions else "none"),
    )

    inconsistent_actions = 0

    for row in manual_df.itertuples(index=False):
        allowed = EXPECTED_ACTIONS.get(row.status_normalized, set())
        if allowed and row.action_normalized not in allowed:
            inconsistent_actions += 1

    add(
        "Statuses and annotation actions are consistent",
        inconsistent_actions == 0,
        f"Inconsistent rows={inconsistent_actions}",
    )

    inconsistent_booleans = 0

    for row in manual_df.itertuples(index=False):
        expected = EXPECTED_IS_EXPECTATION.get(row.status_normalized)
        if (
            expected is not None
            and row.is_expectation_normalized is not expected
        ):
            inconsistent_booleans += 1

    add(
        "Statuses and is_expectation decisions are consistent",
        inconsistent_booleans == 0,
        f"Inconsistent rows={inconsistent_booleans}",
    )

    missing_annotation_ids = int(
        manual_df["annotation_id_normalized"].eq("").sum()
    )
    duplicate_annotation_ids = int(
        manual_df["annotation_id_normalized"]
        .replace("", pd.NA)
        .duplicated()
        .sum()
    )

    add(
        "Annotation IDs are present",
        missing_annotation_ids == 0,
        f"Missing annotation IDs={missing_annotation_ids}",
    )
    add(
        "Annotation IDs are unique",
        duplicate_annotation_ids == 0,
        f"Duplicate annotation IDs={duplicate_annotation_ids}",
    )

    missing_post_ids = int(manual_df["post_id_normalized"].eq("").sum())
    add(
        "Post IDs are present",
        missing_post_ids == 0,
        f"Rows with missing post IDs={missing_post_ids}",
    )

    metadata_inconsistencies = 0

    for column in ["subreddit", "strategy", "dataset_type", "post_text"]:
        unique_count_column = f"{column}_unique_values"
        metadata_inconsistencies += int(
            (post_df[unique_count_column] > 1).sum()
        )

    add(
        "Post-level metadata are internally consistent",
        metadata_inconsistencies == 0,
        f"Post/field inconsistencies={metadata_inconsistencies}",
    )

    required_gold_columns = [
        "post_id",
        "subreddit",
        "strategy",
        "post_text",
        "expectation_text",
        *LABEL_COLUMNS,
    ]

    missing_gold_cells = int(
        gold_df[required_gold_columns].isna().sum().sum()
    )
    blank_gold_cells = int(
        sum(
            gold_df[column]
            .fillna("")
            .astype(str)
            .str.strip()
            .eq("")
            .sum()
            for column in required_gold_columns
        )
    )

    add(
        "No missing values in required gold columns",
        missing_gold_cells == 0,
        f"Missing required cells={missing_gold_cells}",
    )
    add(
        "No blank values in required gold columns",
        blank_gold_cells == 0,
        f"Blank required cells={blank_gold_cells}",
    )

    for column, expected_values in EXPECTED_LABELS.items():
        observed = set(gold_df[column].dropna().astype(str))
        unexpected = sorted(observed - set(expected_values))

        add(
            f"Only expected labels in {column}",
            not unexpected,
            "Unexpected labels="
            + (", ".join(unexpected) if unexpected else "none"),
        )

    duplicate_gold_within_post = int(
        gold_df.assign(
            normalized_expectation=gold_df["expectation_text"].map(normalize_text)
        )
        .duplicated(subset=["post_id", "normalized_expectation"])
        .sum()
    )

    add(
        "No duplicate gold expectations within the same post",
        duplicate_gold_within_post == 0,
        f"Duplicate rows={duplicate_gold_within_post}",
    )

    expected_gold_rows = int(
        manual_df["status_normalized"].isin(INCLUDED_GOLD_STATUSES).sum()
    )

    add(
        "Gold row count matches construction rules",
        len(gold_df) == expected_gold_rows,
        f"Gold rows={len(gold_df)}; expected included rows={expected_gold_rows}",
    )

    included_and_excluded = (
        len(gold_df)
        + int(manual_df["status_normalized"].eq("not_an_expectation").sum())
        + int(manual_df["status_normalized"].eq("ambiguous").sum())
    )

    add(
        "All reviewed rows are accounted for",
        included_and_excluded == len(manual_df),
        f"Accounted rows={included_and_excluded}; reviewed rows={len(manual_df)}",
    )

    unknown_origins = sorted(
        set(gold_df["gold_origin"])
        - set(GOLD_ORIGIN_ORDER)
    )

    add(
        "Only expected gold-origin categories are present",
        not unknown_origins,
        "Unexpected origins="
        + (", ".join(unknown_origins) if unknown_origins else "none"),
    )

    add(
        "Text encoding repair audit completed",
        True,
        f"Text cells repaired={len(repair_audit)}",
        severity="warning",
    )

    return pd.DataFrame(checks)


# -----------------------------------------------------------------------------
# TABLE AND PLOT SAVING
# -----------------------------------------------------------------------------


def save_table(
    df: pd.DataFrame,
    stem: str,
    directories: Mapping[str, Path],
    caption: str,
    label: str,
    float_format: str = "%.3f",
) -> None:
    """Save one table as CSV and booktabs-style LaTeX."""

    csv_path = directories["tables_csv"] / f"{stem}.csv"
    latex_path = directories["tables_latex"] / f"{stem}.tex"

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    latex_df = df.copy()

    for column in latex_df.select_dtypes(
        include=["object", "string"]
    ).columns:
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
        plt.barh(
            plot_df[category_column].astype(str),
            plot_df[value_column],
        )
        plt.xlabel(y_label)
        plt.ylabel(x_label)
        plt.gca().invert_yaxis()
    else:
        plt.bar(
            plot_df[category_column].astype(str),
            plot_df[value_column],
        )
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
        plt.text(
            0.5,
            0.5,
            "No values available",
            ha="center",
            va="center",
        )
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


# -----------------------------------------------------------------------------
# REPORT BUILDERS
# -----------------------------------------------------------------------------


def create_markdown_report(
    output_path: Path,
    provenance: pd.DataFrame,
    dataset_glance: pd.DataFrame,
    annotation_change_summary: pd.DataFrame,
    status_summary: pd.DataFrame,
    action_summary: pd.DataFrame,
    expectations_statistics: pd.DataFrame,
    expectations_frequency: pd.DataFrame,
    text_statistics: pd.DataFrame,
    distributions: Mapping[str, pd.DataFrame],
    class_imbalance: pd.DataFrame,
    label_entropy: pd.DataFrame,
    missing_values: pd.DataFrame,
    duplicate_summary: pd.DataFrame,
    integrity_checks: pd.DataFrame,
) -> None:
    """Write the complete human-readable benchmark report."""

    def markdown_table(table: pd.DataFrame) -> str:
        if table.empty:
            return "_No rows to report._"
        return table.to_markdown(index=False)

    passed = int((integrity_checks["status"] == "PASS").sum())
    failed = int((integrity_checks["status"] == "FAIL").sum())

    sections = [
        "# Synthetic Gold-Standard Benchmark Report",
        "",
        "This report describes the final human-validated synthetic benchmark. "
        "Confirmed expectations, corrected spans, and human-added missing "
        "expectations are included. Non-expectations and ambiguous cases are "
        "excluded from the primary benchmark.",
        "",
        "## Dataset at a Glance",
        "",
        markdown_table(dataset_glance),
        "",
        "## 1. Provenance and Construction Policy",
        "",
        markdown_table(provenance),
        "",
        "## 2. Human Annotation Summary",
        "",
        "### Annotation Changes",
        "",
        markdown_table(annotation_change_summary),
        "",
        "### Validation Statuses",
        "",
        markdown_table(status_summary),
        "",
        "### Annotation Actions",
        "",
        markdown_table(action_summary),
        "",
        "## 3. Final Benchmark Statistics",
        "",
        "### Expectations per Reviewed Post",
        "",
        markdown_table(expectations_statistics),
        "",
        "### Expectations-per-Post Frequency",
        "",
        markdown_table(expectations_frequency),
        "",
        "### Text-Length Statistics",
        "",
        markdown_table(text_statistics),
        "",
        "## 4. Gold Label and Metadata Distributions",
        "",
    ]

    for name, table in distributions.items():
        sections.extend(
            [
                f"### {name.replace('_', ' ').title()}",
                "",
                markdown_table(table),
                "",
            ]
        )

    sections.extend(
        [
            "## 5. Class Balance",
            "",
            "### Largest-to-Smallest Class Ratios",
            "",
            markdown_table(class_imbalance),
            "",
            "### Label Entropy",
            "",
            markdown_table(label_entropy),
            "",
            "## 6. Data Quality",
            "",
            "### Missing and Blank Values",
            "",
            markdown_table(missing_values),
            "",
            "### Duplicate Checks",
            "",
            markdown_table(duplicate_summary),
            "",
            "## 7. Integrity Checks",
            "",
            f"**Checks passed:** {passed}  ",
            f"**Checks failed:** {failed}",
            "",
            markdown_table(integrity_checks),
            "",
            "## Reporting Guidance",
            "",
            "Use the dataset-at-a-glance, annotation-change, label-distribution, "
            "expectations-per-post, and text-statistics tables to describe the "
            "gold benchmark in the Data or Methodology chapter. Refer back to "
            "class imbalance and entropy when interpreting per-class, macro-F1, "
            "and weighted-F1 results. Discuss annotation corrections, ambiguous "
            "case exclusion, and minority-class support as limitations or "
            "implications in the Discussion chapter.",
        ]
    )

    output_path.write_text("\n".join(sections), encoding="utf-8")


def create_integrity_markdown(
    output_path: Path,
    checks: pd.DataFrame,
) -> None:
    """Write a concise standalone integrity report."""

    lines = ["# Synthetic Gold-Standard Integrity Report", ""]

    for row in checks.itertuples(index=False):
        lines.append(f"## {row.status}: {row.check}")
        lines.append("")
        lines.append(str(row.details))
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


# -----------------------------------------------------------------------------
# COMMAND-LINE INTERFACE
# -----------------------------------------------------------------------------


def parse_arguments() -> argparse.Namespace:
    """Parse optional path overrides."""

    parser = argparse.ArgumentParser(
        description=(
            "Construct and analyse the final human-validated "
            "synthetic gold-standard benchmark."
        )
    )

    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--manual-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)

    return parser.parse_args()


# -----------------------------------------------------------------------------
# MAIN PIPELINE
# -----------------------------------------------------------------------------


def main() -> int:
    """Run the complete synthetic gold-standard analysis."""

    args = parse_arguments()

    script_location = Path(__file__).resolve().parent
    repository_root = (
        args.repo_root.resolve()
        if args.repo_root is not None
        else find_repository_root(script_location)
    )

    manual_path = resolve_path(
        repository_root,
        args.manual_file,
        DEFAULT_MANUAL_FILE_RELATIVE,
    )
    output_root = resolve_path(
        repository_root,
        args.output_dir,
        DEFAULT_OUTPUT_RELATIVE,
    )

    print("=" * 78)
    print("SYNTHETIC GOLD-STANDARD BENCHMARK ANALYSIS")
    print("=" * 78)
    print(f"Repository root:       {repository_root}")
    print(f"Manual workbook:       {manual_path}")
    print(f"Output directory:      {output_root}")

    require_file(manual_path, "manual synthetic validation workbook")
    directories = ensure_directories(output_root)

    print("\n[1/8] Loading and normalizing the manual validation workbook...")
    manual_df, repair_audit = load_manual_workbook(manual_path)
    workbook_hash = calculate_sha256(manual_path)

    print(f"      Reviewed annotation rows: {len(manual_df):,}")
    print(f"      Reviewed posts: {manual_df['post_id_normalized'].nunique():,}")
    print(f"      Text cells repaired: {len(repair_audit):,}")

    print("\n[2/8] Constructing the final human-validated benchmark...")
    post_inventory = build_post_inventory(manual_df)
    gold_df, ambiguous_df, removed_df = build_gold_standard_dataset(manual_df)
    post_df = attach_post_expectation_counts(post_inventory, gold_df)

    print(f"      Final gold expectations: {len(gold_df):,}")
    print(
        "      Confirmed original: "
        f"{int(gold_df['gold_origin'].eq('confirmed_original').sum()):,}"
    )
    print(
        "      Corrected spans: "
        f"{int(gold_df['gold_origin'].eq('corrected_span').sum()):,}"
    )
    print(
        "      Human-added expectations: "
        f"{int(gold_df['gold_origin'].eq('human_added').sum()):,}"
    )
    print(f"      Removed non-expectations: {len(removed_df):,}")
    print(f"      Ambiguous rows excluded: {len(ambiguous_df):,}")

    print("\n[3/8] Computing benchmark and annotation statistics...")
    provenance = build_provenance_table(manual_path, workbook_hash)
    dataset_glance = build_dataset_at_a_glance(
        manual_df,
        gold_df,
        post_df,
    )
    status_summary = build_annotation_status_summary(manual_df)
    action_summary = build_annotation_action_summary(manual_df)
    annotation_change_summary = build_annotation_change_summary(
        manual_df,
        gold_df,
    )
    expectations_statistics, expectations_frequency = (
        build_expectations_per_post_tables(post_df)
    )
    enriched_gold_df, enriched_post_df, text_statistics = (
        build_text_statistics(gold_df, post_df)
    )

    print(
        "      Mean gold expectations per reviewed post: "
        f"{expectations_statistics.loc[0, 'mean']:.3f}"
    )
    print(
        "      Median gold expectations per reviewed post: "
        f"{expectations_statistics.loc[0, 'median']:.3f}"
    )

    print("\n[4/8] Computing gold label and metadata distributions...")
    distributions: OrderedDict[str, pd.DataFrame] = OrderedDict()

    for column in [*LABEL_COLUMNS, *METADATA_COLUMNS, "gold_origin"]:
        order = (
            EXPECTED_LABELS.get(column)
            if column in EXPECTED_LABELS
            else GOLD_ORIGIN_ORDER if column == "gold_origin"
            else None
        )
        distributions[column] = distribution_table(
            gold_df,
            column,
            order,
        )
        print(f"      {column}: {len(distributions[column])} categories")

    class_imbalance = build_class_imbalance(distributions)
    label_entropy = build_label_entropy(distributions)

    for row in class_imbalance.itertuples(index=False):
        print(
            f"      {row.label}: imbalance ratio="
            f"{row.imbalance_ratio:.2f}"
        )

    for row in label_entropy.itertuples(index=False):
        print(
            f"      {row.label}: normalized entropy="
            f"{row.normalized_entropy:.3f}"
        )

    print("\n[5/8] Computing data-quality tables...")
    missing_values = build_missing_values_table(gold_df)
    duplicate_summary = build_duplicate_summary(gold_df)

    print("\n[6/8] Running integrity checks...")
    integrity_checks = build_integrity_checks(
        manual_df,
        gold_df,
        post_df,
        repair_audit,
    )
    failed_checks = integrity_checks[
        integrity_checks["status"].eq("FAIL")
    ]

    for row in integrity_checks.itertuples(index=False):
        print(f"      [{row.status}] {row.check}: {row.details}")

    print("\n[7/8] Writing benchmark data, CSV tables, and LaTeX tables...")

    enriched_gold_df.to_csv(
        directories["data"] / "synthetic_gold_standard.csv",
        index=False,
        encoding="utf-8-sig",
    )
    enriched_post_df.to_csv(
        directories["data"] / "gold_standard_posts.csv",
        index=False,
        encoding="utf-8-sig",
    )
    ambiguous_df.to_csv(
        directories["data"] / "excluded_ambiguous_cases.csv",
        index=False,
        encoding="utf-8-sig",
    )
    removed_df.to_csv(
        directories["data"] / "removed_non_expectations.csv",
        index=False,
        encoding="utf-8-sig",
    )
    repair_audit.to_csv(
        directories["data"] / "text_encoding_repairs.csv",
        index=False,
        encoding="utf-8-sig",
    )

    table_specs = [
        (
            provenance,
            "dataset_provenance",
            "Provenance and construction policy for the synthetic gold standard.",
            "tab:synthetic-gold-provenance",
        ),
        (
            dataset_glance,
            "dataset_at_a_glance",
            "Synthetic gold-standard benchmark at a glance.",
            "tab:synthetic-gold-glance",
        ),
        (
            annotation_change_summary,
            "annotation_change_summary",
            "Human validation changes used to construct the synthetic gold standard.",
            "tab:synthetic-gold-changes",
        ),
        (
            status_summary,
            "annotation_status_summary",
            "Manual validation statuses in the synthetic benchmark.",
            "tab:synthetic-gold-status",
        ),
        (
            action_summary,
            "annotation_action_summary",
            "Manual annotation actions in the synthetic benchmark.",
            "tab:synthetic-gold-actions",
        ),
        (
            expectations_statistics,
            "expectations_per_post_statistics",
            "Descriptive statistics for gold expectations per reviewed post.",
            "tab:synthetic-gold-expectations-per-post-stats",
        ),
        (
            expectations_frequency,
            "expectations_per_post_frequency",
            "Frequency distribution of gold expectations per reviewed post.",
            "tab:synthetic-gold-expectations-per-post-frequency",
        ),
        (
            text_statistics,
            "text_length_statistics",
            "Post and expectation text-length statistics for the synthetic gold standard.",
            "tab:synthetic-gold-text-lengths",
        ),
        (
            class_imbalance,
            "class_imbalance",
            "Largest-to-smallest class ratios in the synthetic gold standard.",
            "tab:synthetic-gold-imbalance",
        ),
        (
            label_entropy,
            "label_entropy",
            "Shannon entropy of synthetic gold-standard label distributions.",
            "tab:synthetic-gold-entropy",
        ),
        (
            missing_values,
            "missing_values",
            "Missing and blank values in the synthetic gold standard.",
            "tab:synthetic-gold-missing",
        ),
        (
            duplicate_summary,
            "duplicate_summary",
            "Duplicate checks for the synthetic gold standard.",
            "tab:synthetic-gold-duplicates",
        ),
        (
            integrity_checks,
            "data_integrity_checks",
            "Integrity checks for construction of the synthetic gold standard.",
            "tab:synthetic-gold-integrity",
        ),
    ]

    for table, stem, caption, label in table_specs:
        save_table(
            table,
            stem,
            directories,
            caption,
            label,
        )

    for column, table in distributions.items():
        save_table(
            table,
            f"distribution_{column}",
            directories,
            (
                f"Distribution of {column.replace('_', ' ')} "
                "in the synthetic gold standard."
            ),
            f"tab:synthetic-gold-{column.replace('_', '-')}",
        )

    print("\n[8/8] Generating figures and reports...")

    save_histogram(
        enriched_post_df["gold_expectation_count"],
        "Gold Expectations per Reviewed Post",
        "Gold expectation instances per reviewed post",
        directories["figures"] / "expectations_per_post.png",
        integer_bins=True,
    )
    save_histogram(
        enriched_post_df["post_word_count"],
        "Reviewed Synthetic Post Length Distribution",
        "Post length (words)",
        directories["figures"] / "post_word_length_distribution.png",
    )
    save_histogram(
        enriched_gold_df["expectation_word_count"],
        "Gold Expectation Length Distribution",
        "Expectation length (words)",
        directories["figures"] / "expectation_word_length_distribution.png",
    )

    for column, table in distributions.items():
        horizontal = column in {"subreddit", "source", "gold_origin"}

        save_bar_chart(
            table,
            column,
            "count",
            f"{column.replace('_', ' ').title()} Distribution",
            column.replace("_", " ").title(),
            "Gold expectation instances",
            directories["figures"] / f"distribution_{column}.png",
            horizontal=horizontal,
        )

    save_bar_chart(
        status_summary,
        "status",
        "count",
        "Manual Validation Statuses",
        "Validation status",
        "Reviewed annotation rows",
        directories["figures"] / "annotation_status_distribution.png",
    )
    save_bar_chart(
        action_summary,
        "annotation_action",
        "count",
        "Manual Annotation Actions",
        "Annotation action",
        "Reviewed annotation rows",
        directories["figures"] / "annotation_action_distribution.png",
    )

    report_payload = {
        "analysis": {
            "script": Path(__file__).name,
            "analysis_time_utc": datetime.now(timezone.utc).isoformat(),
            "repository_root": str(repository_root),
            "manual_workbook": str(manual_path),
            "manual_workbook_sha256": workbook_hash,
            "output_directory": str(output_root),
        },
        "construction_policy": {
            "included_statuses": sorted(INCLUDED_GOLD_STATUSES),
            "excluded_ambiguous_status": EXCLUDED_AMBIGUOUS_STATUS,
            "removed_status": REMOVED_STATUS,
        },
        "dataset_at_a_glance": dataset_glance.to_dict(orient="records"),
        "annotation_statistics": {
            "status_summary": status_summary.to_dict(orient="records"),
            "action_summary": action_summary.to_dict(orient="records"),
            "change_summary": annotation_change_summary.to_dict(
                orient="records"
            ),
        },
        "benchmark_statistics": {
            "expectations_per_post_statistics": (
                expectations_statistics.to_dict(orient="records")
            ),
            "expectations_per_post_frequency": (
                expectations_frequency.to_dict(orient="records")
            ),
            "text_statistics": text_statistics.to_dict(orient="records"),
            "distributions": {
                column: table.to_dict(orient="records")
                for column, table in distributions.items()
            },
            "class_imbalance": class_imbalance.to_dict(orient="records"),
            "label_entropy": label_entropy.to_dict(orient="records"),
            "missing_values": missing_values.to_dict(orient="records"),
            "duplicate_summary": duplicate_summary.to_dict(orient="records"),
        },
        "integrity_checks": integrity_checks.to_dict(orient="records"),
        "all_integrity_checks_passed": failed_checks.empty,
    }

    (
        directories["reports"]
        / "synthetic_gold_standard_summary.json"
    ).write_text(
        json.dumps(
            json_safe(report_payload),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    thesis_statistics = {
        "source_workbook_sha256": workbook_hash,
        "reviewed_posts": int(post_df["post_id"].nunique()),
        "posts_with_gold_expectations": int(
            post_df["has_gold_expectation"].sum()
        ),
        "posts_without_gold_expectations": int(
            (~post_df["has_gold_expectation"]).sum()
        ),
        "final_gold_expectations": len(gold_df),
        "confirmed_original_expectations": int(
            gold_df["gold_origin"].eq("confirmed_original").sum()
        ),
        "corrected_span_expectations": int(
            gold_df["gold_origin"].eq("corrected_span").sum()
        ),
        "human_added_expectations": int(
            gold_df["gold_origin"].eq("human_added").sum()
        ),
        "removed_non_expectations": len(removed_df),
        "ambiguous_rows_excluded": len(ambiguous_df),
        "expectations_per_post": expectations_statistics.iloc[0].to_dict(),
        "text_statistics": text_statistics.to_dict(orient="records"),
        "label_distributions": {
            column: distributions[column].to_dict(orient="records")
            for column in LABEL_COLUMNS
        },
        "metadata_distributions": {
            column: distributions[column].to_dict(orient="records")
            for column in [*METADATA_COLUMNS, "gold_origin"]
        },
        "class_imbalance": class_imbalance.to_dict(orient="records"),
        "label_entropy": label_entropy.to_dict(orient="records"),
        "all_integrity_checks_passed": failed_checks.empty,
    }

    (
        directories["reports"]
        / "thesis_statistics.json"
    ).write_text(
        json.dumps(
            json_safe(thesis_statistics),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    create_markdown_report(
        directories["reports"] / "synthetic_gold_standard_report.md",
        provenance,
        dataset_glance,
        annotation_change_summary,
        status_summary,
        action_summary,
        expectations_statistics,
        expectations_frequency,
        text_statistics,
        distributions,
        class_imbalance,
        label_entropy,
        missing_values,
        duplicate_summary,
        integrity_checks,
    )

    create_integrity_markdown(
        directories["reports"] / "data_integrity_report.md",
        integrity_checks,
    )

    print("\n" + "=" * 78)

    if failed_checks.empty:
        print(
            "ANALYSIS COMPLETED SUCCESSFULLY — "
            "ALL INTEGRITY CHECKS PASSED"
        )
    else:
        print(
            "ANALYSIS COMPLETED WITH "
            f"{len(failed_checks)} FAILED INTEGRITY CHECK(S)"
        )

    print("=" * 78)
    print(f"Gold-standard data: {directories['data']}")
    print(f"Figures:            {directories['figures']}")
    print(f"CSV tables:         {directories['tables_csv']}")
    print(f"LaTeX tables:       {directories['tables_latex']}")
    print(f"Reports:             {directories['reports']}")

    return 0 if failed_checks.empty else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(
            "\nERROR: Synthetic gold-standard analysis failed.",
            file=sys.stderr,
        )
        print(f"Reason: {error}", file=sys.stderr)
        raise
