"""
evaluate_synthetic_annotation.py

Evaluate LLM-generated synthetic annotations against human-validated
gold annotations.

The evaluation is divided into two distinct stages:

1. Expectation extraction evaluation
   - exact span matches
   - wrong span boundaries
   - false-positive expectations
   - missed expectations
   - ambiguous cases

2. Label classification evaluation
   - outcome_type
   - certainty
   - temporal
   - source

Classification agreement is evaluated only for expectations whose
human-approved span exactly matches the original LLM span after
conservative text normalization.

Run from the project root with:

    python -m src.evaluation.evaluate_synthetic_annotation

Expected inputs
---------------
Manual validation workbook:

    data/annotations/synthetic_validation/
        synthetic_test_validation.xlsx

Original LLM annotations:

    data/processed/classification_splits/test.csv

Output directory
----------------

    results/synthetic_annotation_evaluation/

Important assumptions
---------------------
1. Every original LLM extraction reviewed by the human annotator appears
   in the validation workbook.

2. Rows with status="missing_expectation" represent expectations added
   by the human annotator and therefore have no corresponding LLM row.

3. For rows with status="wrong_span", expectation_text contains the
   final human-corrected expectation span.

4. Ambiguous cases are reported separately and excluded from the primary
   extraction and classification metrics.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections.abc import Iterable
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
)


# -----------------------------------------------------------------------------
# PATH CONFIGURATION
# -----------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

# src/evaluation/evaluate_synthetic_annotation.py
# parents[0] = evaluation
# parents[1] = src
# parents[2] = project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"

MANUAL_FILE = (
    DATA_DIR
    / "annotations"
    / "synthetic_validation"
    / "synthetic_test_validation.xlsx"
)

LLM_FILE = (
    DATA_DIR
    / "processed"
    / "classification_splits"
    / "test.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "synthetic_annotation" 
    / "evaluation"
)

EXTRACTION_DIR = OUTPUT_DIR / "extraction"
CLASSIFICATION_DIR = OUTPUT_DIR / "classification"
CONFUSION_MATRIX_DIR = (
    CLASSIFICATION_DIR
    / "confusion_matrices"
)

STRATEGY_CONFUSION_MATRIX_DIR = (
    CLASSIFICATION_DIR
    / "confusion_matrices_by_strategy"
)

DIAGNOSTICS_DIR = OUTPUT_DIR / "diagnostics"
LATEX_DIR = OUTPUT_DIR / "latex"

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------

TEXT_COLUMNS = [
    "post_text",
    "expectation_text",
    "annotator_notes",
    "input_text",
]

MANUAL_REQUIRED_COLUMNS = {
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
}

LLM_REQUIRED_COLUMNS = {
    "post_id",
    "subreddit",
    "strategy",
    "post_text",
    "expectation_text",
    "outcome_type",
    "certainty",
    "temporal",
    "source",
    "dataset_type",
    "input_text",
}

LABEL_DIMENSIONS = {
    "outcome_type": (
        "gold_outcome_type",
        "llm_outcome_type",
    ),
    "certainty": (
        "gold_certainty",
        "llm_certainty",
    ),
    "temporal": (
        "gold_temporal",
        "llm_temporal",
    ),
    "source": (
        "gold_source",
        "llm_source",
    ),
}

STATUS_TO_EXTRACTION_RESULT = {
    "confirmed": "exact_match",
    "wrong_span": "wrong_span",
    "not_an_expectation": "false_positive",
    "missing_expectation": "missed_expectation",
    "ambiguous": "ambiguous",
}

EXPECTED_ACTIONS = {
    "confirmed": {"keep"},
    "wrong_span": {"modify"},
    "not_an_expectation": {"remove"},
    "missing_expectation": {"add_new"},
    "ambiguous": {"keep", "modify"},
}

EXPECTED_IS_EXPECTATION = {
    "confirmed": True,
    "wrong_span": True,
    "not_an_expectation": False,
    "missing_expectation": True,
}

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

LOW_SIMILARITY_WARNING_THRESHOLD = 0.35


# -----------------------------------------------------------------------------
# GENERAL HELPERS
# -----------------------------------------------------------------------------

def print_section(title: str) -> None:
    """Print a formatted terminal section heading."""

    print("\n" + "-" * 68)
    print(title)
    print("-" * 68)


def create_output_directories() -> None:
    """Create all evaluation output directories."""

    for directory in (
        OUTPUT_DIR,
        EXTRACTION_DIR,
        CLASSIFICATION_DIR,
        CONFUSION_MATRIX_DIR,
        STRATEGY_CONFUSION_MATRIX_DIR,
        DIAGNOSTICS_DIR,
        LATEX_DIR,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


def save_json(
    data: dict[str, Any],
    path: Path,
) -> None:
    """Save a dictionary as formatted UTF-8 JSON."""

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )


def safe_divide(
    numerator: int | float,
    denominator: int | float,
) -> float:
    """Return a safe division result."""

    if denominator == 0:
        return 0.0

    return float(numerator / denominator)


def safe_f1(
    precision: float,
    recall: float,
) -> float:
    """Calculate F1 safely."""

    if precision + recall == 0:
        return 0.0

    return float(
        2 * precision * recall
        / (precision + recall)
    )


def make_json_safe(value: Any) -> Any:
    """Convert NumPy and non-finite values into JSON-safe values."""

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, tuple):
        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        value = float(value)

    if isinstance(value, float) and not math.isfinite(value):
        return None

    if pd.isna(value):
        return None

    return value

def safe_filename(value: Any) -> str:
    """
    Convert a value into a safe filename component.

    Examples:
        "Few Shot" -> "few_shot"
        "CoT / JSON" -> "cot_json"
    """

    text = normalize_token(value)

    text = re.sub(
        r"[^a-z0-9_]+",
        "_",
        text,
    )

    text = re.sub(
        r"_+",
        "_",
        text,
    )

    text = text.strip("_")

    return text or "unknown"


# -----------------------------------------------------------------------------
# TEXT AND IDENTIFIER NORMALIZATION
# -----------------------------------------------------------------------------

def canonicalize_identifier(value: Any) -> str:
    """
    Convert identifiers from CSV and Excel into a consistent string.

    This prevents values such as 101 and 101.0 from being treated as
    different post identifiers.
    """

    if pd.isna(value):
        return ""

    if isinstance(value, float) and value.is_integer():
        return str(int(value))

    text = str(value).strip()

    if re.fullmatch(r"-?\d+\.0", text):
        return text[:-2]

    return text


def normalize_token(value: Any) -> str:
    """
    Normalize status/action tokens.

    Examples:
        "Wrong Span" -> "wrong_span"
        "add-new"    -> "add_new"
    """

    if pd.isna(value):
        return ""

    text = unicodedata.normalize(
        "NFKC",
        str(value),
    )

    text = text.strip().casefold()
    text = re.sub(r"[\s\-]+", "_", text)
    text = re.sub(r"_+", "_", text)

    return text


def normalize_boolean(value: Any) -> bool | None:
    """Convert common boolean representations to True, False or None."""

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

    true_values = {
        "true",
        "yes",
        "y",
        "1",
        "expectation",
    }

    false_values = {
        "false",
        "no",
        "n",
        "0",
        "not_expectation",
    }

    if token in true_values:
        return True

    if token in false_values:
        return False

    return None


def suspicious_text_score(text: str) -> int:
    """Count common mojibake markers in a string."""

    return sum(
        text.count(marker)
        for marker in MOJIBAKE_MARKERS
    )


def repair_mojibake(value: Any) -> Any:
    """
    Repair common UTF-8 text decoded as Windows-1252.

    The repair is applied only when:
    - suspicious mojibake markers are present; and
    - the candidate repair reduces the number of suspicious markers.

    Non-string values are returned unchanged.
    """

    if not isinstance(value, str):
        return value

    original = value

    if suspicious_text_score(original) == 0:
        return original

    candidates: list[str] = []

    for encoding in ("cp1252", "latin1"):
        try:
            candidate = original.encode(
                encoding,
            ).decode(
                "utf-8",
            )

            candidates.append(candidate)

        except (
            UnicodeEncodeError,
            UnicodeDecodeError,
        ):
            continue

    if not candidates:
        return original

    best_candidate = min(
        candidates,
        key=suspicious_text_score,
    )

    if (
        suspicious_text_score(best_candidate)
        <
        suspicious_text_score(original)
    ):
        return best_candidate

    return original


def normalize_span(value: Any) -> str:
    """
    Conservatively normalize an expectation span for exact matching.

    The function:
    - repairs common mojibake;
    - performs Unicode normalization;
    - replaces non-breaking spaces;
    - collapses repeated whitespace;
    - removes surrounding whitespace.

    It deliberately does not lowercase the text or remove punctuation.
    """

    if pd.isna(value):
        return ""

    text = repair_mojibake(
        str(value)
    )

    text = unicodedata.normalize(
        "NFKC",
        text,
    )

    text = text.replace(
        "\u00a0",
        " ",
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


def normalize_label(value: Any) -> str:
    """
    Normalize a categorical annotation label.

    Label matching is case-insensitive and ignores repeated whitespace.
    """

    if pd.isna(value):
        return ""

    text = repair_mojibake(
        str(value)
    )

    text = unicodedata.normalize(
        "NFKC",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip().casefold()


def span_similarity(
    first_span: str,
    second_span: str,
) -> float:
    """Calculate character-level similarity between two normalized spans."""

    if not first_span or not second_span:
        return 0.0

    return float(
        SequenceMatcher(
            None,
            first_span,
            second_span,
        ).ratio()
    )


# -----------------------------------------------------------------------------
# DATA LOADING
# -----------------------------------------------------------------------------

def read_csv_with_encoding_fallback(
    path: Path,
) -> tuple[pd.DataFrame, str]:
    """
    Read a CSV using a small ordered set of likely encodings.

    UTF-8 is preferred. Windows-1252 and Latin-1 are fallbacks for older
    or incorrectly exported CSV files.
    """

    attempted_errors: list[str] = []

    for encoding in (
        "utf-8-sig",
        "utf-8",
        "cp1252",
        "latin1",
    ):
        try:
            dataframe = pd.read_csv(
                path,
                encoding=encoding,
            )

            return dataframe, encoding

        except UnicodeDecodeError as error:
            attempted_errors.append(
                f"{encoding}: {error}"
            )

    error_text = "\n".join(
        attempted_errors
    )

    raise UnicodeError(
        f"Unable to decode CSV file:\n{path}\n\n"
        f"Attempted encodings:\n{error_text}"
    )


def validate_required_columns(
    dataframe: pd.DataFrame,
    required_columns: Iterable[str],
    dataframe_name: str,
) -> None:
    """Validate that a DataFrame contains every required column."""

    required = set(required_columns)
    available = set(dataframe.columns)

    missing = sorted(
        required - available
    )

    if missing:
        raise ValueError(
            f"{dataframe_name} is missing required columns:\n"
            f"{missing}\n\n"
            f"Available columns:\n"
            f"{sorted(available)}"
        )


def repair_dataframe_text(
    dataframe: pd.DataFrame,
    dataset_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Repair mojibake in known text columns.

    Returns:
        repaired DataFrame;
        audit DataFrame describing every changed cell.
    """

    repaired_df = dataframe.copy()
    repair_records: list[dict[str, Any]] = []

    for column in TEXT_COLUMNS:
        if column not in repaired_df.columns:
            continue

        for row_index, original_value in repaired_df[column].items():
            repaired_value = repair_mojibake(
                original_value
            )

            if (
                isinstance(original_value, str)
                and repaired_value != original_value
            ):
                repair_records.append(
                    {
                        "dataset": dataset_name,
                        "row_index": row_index,
                        "column": column,
                        "original_value": original_value,
                        "repaired_value": repaired_value,
                    }
                )

                repaired_df.at[
                    row_index,
                    column,
                ] = repaired_value

    repairs_df = pd.DataFrame(
        repair_records,
        columns=[
            "dataset",
            "row_index",
            "column",
            "original_value",
            "repaired_value",
        ],
    )

    return repaired_df, repairs_df


def load_data() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    str,
]:
    """Load, validate and normalize the two input datasets."""

    print_section("LOADING DATA")

    if not MANUAL_FILE.exists():
        raise FileNotFoundError(
            f"Manual annotation file not found:\n{MANUAL_FILE}"
        )

    if not LLM_FILE.exists():
        raise FileNotFoundError(
            f"Original LLM annotation file not found:\n{LLM_FILE}"
        )

    manual_df = pd.read_excel(
        MANUAL_FILE,
        engine="openpyxl",
    )

    llm_df, csv_encoding = (
        read_csv_with_encoding_fallback(
            LLM_FILE
        )
    )

    validate_required_columns(
        manual_df,
        MANUAL_REQUIRED_COLUMNS,
        "Manual validation workbook",
    )

    validate_required_columns(
        llm_df,
        LLM_REQUIRED_COLUMNS,
        "Original LLM test data",
    )

    manual_df, manual_repairs = (
        repair_dataframe_text(
            manual_df,
            "manual",
        )
    )

    llm_df, llm_repairs = (
        repair_dataframe_text(
            llm_df,
            "llm",
        )
    )

    encoding_repairs_df = pd.concat(
        [
            manual_repairs,
            llm_repairs,
        ],
        ignore_index=True,
    )

    manual_df = manual_df.copy()
    llm_df = llm_df.copy()

    llm_missing_strategy_mask = (
        llm_df["strategy"].isna()
        |
        llm_df["strategy"]
        .astype(str)
        .str.strip()
        .eq("")
    )

    if llm_missing_strategy_mask.any():
        missing_count = int(
            llm_missing_strategy_mask.sum()
        )

        raise ValueError(
            f"The original LLM data contains {missing_count} "
            "row(s) with no strategy value. Strategy values are "
            "required for strategy-level evaluation."
        )

    manual_df["manual_row_id"] = np.arange(
        len(manual_df)
    )

    llm_df["llm_row_id"] = np.arange(
        len(llm_df)
    )

    for dataframe in (
        manual_df,
        llm_df,
    ):
        dataframe["post_id_normalized"] = (
            dataframe["post_id"]
            .map(canonicalize_identifier)
        )

        dataframe["strategy_normalized"] = (
            dataframe["strategy"]
            .map(normalize_token)
        )

        dataframe["span_normalized"] = (
            dataframe["expectation_text"]
            .map(normalize_span)
        )

        # Strategy is part of the matching key because the same post
        # or expectation span may occur under multiple annotation
        # strategies.
        dataframe["raw_match_key"] = (
            dataframe["post_id_normalized"]
            + "|||"
            + dataframe["strategy_normalized"]
            + "|||"
            + dataframe[
                "expectation_text"
            ].fillna("").astype(str)
        )

        dataframe["normalized_match_key"] = (
            dataframe["post_id_normalized"]
            + "|||"
            + dataframe["strategy_normalized"]
            + "|||"
            + dataframe["span_normalized"]
        )

    manual_df["status_normalized"] = (
        manual_df["status"]
        .map(normalize_token)
    )

    manual_df["action_normalized"] = (
        manual_df["annotation_action"]
        .map(normalize_token)
    )

    manual_df["is_expectation_normalized"] = (
        manual_df["is_expectation"]
        .map(normalize_boolean)
    )

    for label in LABEL_DIMENSIONS:
        manual_df[
            f"{label}_normalized"
        ] = manual_df[label].map(
            normalize_label
        )

        llm_df[
            f"{label}_normalized"
        ] = llm_df[label].map(
            normalize_label
        )

    print(f"Manual rows: {len(manual_df)}")
    print(f"LLM rows: {len(llm_df)}")
    print(f"CSV encoding used: {csv_encoding}")
    print(
        "Text cells repaired: "
        f"{len(encoding_repairs_df)}"
    )

    return (
        manual_df,
        llm_df,
        encoding_repairs_df,
        csv_encoding,
    )


# -----------------------------------------------------------------------------
# MANUAL ANNOTATION VALIDATION
# -----------------------------------------------------------------------------

def validate_manual_annotations(
    manual_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Validate statuses, actions, is_expectation decisions and strategy
    availability.

    Invalid or inconsistent rows are returned for diagnostic reporting.
    """

    issues: list[dict[str, Any]] = []

    valid_statuses = set(
        STATUS_TO_EXTRACTION_RESULT
    )

    for _, row in manual_df.iterrows():
        status = row["status_normalized"]
        action = row["action_normalized"]
        is_expectation = row[
            "is_expectation_normalized"
        ]

        base_record = {
            "manual_row_id": row["manual_row_id"],
            "annotation_id": row["annotation_id"],
            "post_id": row["post_id"],
            "strategy": row["strategy"],
            "expectation_text": row["expectation_text"],
            "status": row["status"],
            "annotation_action": row["annotation_action"],
            "is_expectation": row["is_expectation"],
        }

        # Strategy is required for all strategy-level comparisons.
        #
        # This is particularly important for missing_expectation rows:
        # those rows do not have a corresponding LLM row from which the
        # strategy could otherwise be recovered.
        if (
            pd.isna(
                row["strategy"]
            )
            or not str(
                row["strategy"]
            ).strip()
        ):
            issues.append(
                {
                    **base_record,
                    "issue_type": "missing_strategy",
                    "issue_detail": (
                        "The row has no strategy value, so it "
                        "cannot be included in strategy-level "
                        "comparisons."
                    ),
                }
            )

        if status not in valid_statuses:
            issues.append(
                {
                    **base_record,
                    "issue_type": "unknown_status",
                    "issue_detail": (
                        f"Unrecognized status: {status!r}"
                    ),
                }
            )

            continue

        allowed_actions = EXPECTED_ACTIONS[
            status
        ]

        if action not in allowed_actions:
            issues.append(
                {
                    **base_record,
                    "issue_type": "inconsistent_action",
                    "issue_detail": (
                        f"Status {status!r} expects one of "
                        f"{sorted(allowed_actions)}, but received "
                        f"{action!r}."
                    ),
                }
            )

        expected_boolean = (
            EXPECTED_IS_EXPECTATION.get(
                status
            )
        )

        if (
            expected_boolean is not None
            and is_expectation
            is not expected_boolean
        ):
            issues.append(
                {
                    **base_record,
                    "issue_type": (
                        "inconsistent_is_expectation"
                    ),
                    "issue_detail": (
                        f"Status {status!r} expects "
                        f"is_expectation={expected_boolean}, "
                        f"but received {is_expectation!r}."
                    ),
                }
            )

        if (
            status != "missing_expectation"
            and not row["span_normalized"]
        ):
            issues.append(
                {
                    **base_record,
                    "issue_type": "empty_expectation_span",
                    "issue_detail": (
                        "A reviewed LLM extraction has an empty "
                        "expectation_text value."
                    ),
                }
            )

        if (
            status == "missing_expectation"
            and not row["span_normalized"]
        ):
            issues.append(
                {
                    **base_record,
                    "issue_type": "empty_expectation_span",
                    "issue_detail": (
                        "A manually added missing expectation has "
                        "an empty expectation_text value."
                    ),
                }
            )

    return pd.DataFrame(
        issues,
        columns=[
            "manual_row_id",
            "annotation_id",
            "post_id",
            "strategy",
            "expectation_text",
            "status",
            "annotation_action",
            "is_expectation",
            "issue_type",
            "issue_detail",
        ],
    )


# -----------------------------------------------------------------------------
# RECONCILIATION OF MANUAL AND ORIGINAL LLM ROWS
# -----------------------------------------------------------------------------

def assign_exact_pairs(
    manual_df: pd.DataFrame,
    llm_df: pd.DataFrame,
) -> tuple[
    dict[int, dict[str, Any]],
    set[int],
]:
    """
    Assign exact normalized span matches one-to-one.

    Human-added missing expectations are deliberately excluded because
    no original LLM row exists for them.
    """

    pairings: dict[int, dict[str, Any]] = {}
    used_llm_rows: set[int] = set()

    eligible_manual = manual_df[
        manual_df["status_normalized"]
        != "missing_expectation"
    ].copy()

    priority_order = {
        "confirmed": 0,
        "not_an_expectation": 1,
        "ambiguous": 2,
        "wrong_span": 3,
    }

    eligible_manual["matching_priority"] = (
        eligible_manual["status_normalized"]
        .map(priority_order)
        .fillna(99)
    )

    eligible_manual = eligible_manual.sort_values(
        [
            "matching_priority",
            "manual_row_id",
        ]
    )

    llm_groups = {
        key: group["llm_row_id"].tolist()
        for key, group in llm_df.groupby(
            "normalized_match_key",
            dropna=False,
        )
    }

    for _, manual_row in eligible_manual.iterrows():
        manual_row_id = int(
            manual_row["manual_row_id"]
        )

        key = manual_row[
            "normalized_match_key"
        ]

        candidates = [
            int(candidate)
            for candidate in llm_groups.get(
                key,
                [],
            )
            if int(candidate) not in used_llm_rows
        ]

        if not candidates:
            continue

        llm_row_id = candidates[0]

        pairings[manual_row_id] = {
            "llm_row_id": llm_row_id,
            "pair_method": "normalized_exact",
            "span_similarity": 1.0,
        }

        used_llm_rows.add(
            llm_row_id
        )

    return pairings, used_llm_rows


def assign_wrong_span_pairs(
    manual_df: pd.DataFrame,
    llm_df: pd.DataFrame,
    pairings: dict[int, dict[str, Any]],
    used_llm_rows: set[int],
) -> None:
    """
    Pair unresolved wrong-span rows with unused LLM spans in the same post.

    Pairing is used for auditability and for displaying the original
    LLM span beside the corrected human span. It does not convert a
    wrong-span decision into an exact match.
    """

    unresolved_manual = manual_df[
        (
            manual_df["status_normalized"]
            .isin(
                [
                    "wrong_span",
                    "ambiguous",
                ]
            )
        )
        &
        (
            ~manual_df["manual_row_id"]
            .isin(pairings)
        )
    ].copy()

    candidate_pairs: list[
        tuple[
            float,
            int,
            int,
        ]
    ] = []

    for _, manual_row in unresolved_manual.iterrows():
        manual_row_id = int(
            manual_row["manual_row_id"]
        )

        same_post_llm = llm_df[
            (
                llm_df["post_id_normalized"]
                ==
                manual_row["post_id_normalized"]
            )
            &
            (
                llm_df["strategy_normalized"]
                ==
                manual_row["strategy_normalized"]
            )
        ]

        for _, llm_row in same_post_llm.iterrows():
            llm_row_id = int(
                llm_row["llm_row_id"]
            )

            if llm_row_id in used_llm_rows:
                continue

            similarity = span_similarity(
                manual_row["span_normalized"],
                llm_row["span_normalized"],
            )

            candidate_pairs.append(
                (
                    similarity,
                    manual_row_id,
                    llm_row_id,
                )
            )

    # Greedy maximum-similarity one-to-one assignment.
    candidate_pairs.sort(
        reverse=True,
        key=lambda item: item[0],
    )

    assigned_manual: set[int] = set()

    for (
        similarity,
        manual_row_id,
        llm_row_id,
    ) in candidate_pairs:
        if manual_row_id in assigned_manual:
            continue

        if llm_row_id in used_llm_rows:
            continue

        pairings[manual_row_id] = {
            "llm_row_id": llm_row_id,
            "pair_method": "same_post_similarity",
            "span_similarity": similarity,
        }

        assigned_manual.add(
            manual_row_id
        )

        used_llm_rows.add(
            llm_row_id
        )


def build_extraction_cases(
    manual_df: pd.DataFrame,
    llm_df: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """
    Build the complete extraction comparison table.

    Returns:
        extraction cases;
        unresolved manual rows;
        unused/unreviewed LLM rows.
    """

    pairings, used_llm_rows = (
        assign_exact_pairs(
            manual_df,
            llm_df,
        )
    )

    assign_wrong_span_pairs(
        manual_df,
        llm_df,
        pairings,
        used_llm_rows,
    )

    llm_lookup = (
        llm_df
        .set_index("llm_row_id")
        .to_dict(orient="index")
    )

    extraction_records: list[
        dict[str, Any]
    ] = []

    for _, manual_row in manual_df.iterrows():
        manual_row_id = int(
            manual_row["manual_row_id"]
        )

        status = manual_row[
            "status_normalized"
        ]

        extraction_result = (
            STATUS_TO_EXTRACTION_RESULT.get(
                status,
                "invalid_status",
            )
        )

        pairing = pairings.get(
            manual_row_id
        )

        llm_row: dict[str, Any] = {}

        if pairing is not None:
            llm_row = llm_lookup[
                pairing["llm_row_id"]
            ]

        llm_span = llm_row.get(
            "expectation_text",
            pd.NA,
        )

        gold_span = manual_row[
            "expectation_text"
        ]

        raw_exact_match = bool(
            pairing is not None
            and str(llm_span) == str(gold_span)
        )

        normalized_exact_match = bool(
            pairing is not None
            and normalize_span(llm_span)
            == normalize_span(gold_span)
        )

        extraction_records.append(
            {
                "manual_row_id": manual_row_id,
                "annotation_id": manual_row["annotation_id"],
                "llm_row_id": (
                    pairing["llm_row_id"]
                    if pairing is not None
                    else pd.NA
                ),
                "post_id": manual_row["post_id"],
                "subreddit": manual_row["subreddit"],
                "strategy": manual_row["strategy"],
                "dataset_type": manual_row["dataset_type"],
                "post_text": manual_row["post_text"],
                "llm_expectation_text": llm_span,
                "gold_expectation_text": gold_span,
                "status": manual_row["status"],
                "annotation_action": (
                    manual_row["annotation_action"]
                ),
                "is_expectation": (
                    manual_row["is_expectation"]
                ),
                "extraction_result": extraction_result,
                "pair_method": (
                    pairing["pair_method"]
                    if pairing is not None
                    else "no_llm_pair"
                ),
                "span_similarity": (
                    pairing["span_similarity"]
                    if pairing is not None
                    else pd.NA
                ),
                "raw_exact_match": raw_exact_match,
                "normalized_exact_match": (
                    normalized_exact_match
                ),
                "annotator_notes": (
                    manual_row["annotator_notes"]
                ),
            }
        )

    extraction_cases_df = pd.DataFrame(
        extraction_records
    )

    unresolved_manual_df = (
        extraction_cases_df[
            (
                extraction_cases_df[
                    "extraction_result"
                ]
                != "missed_expectation"
            )
            &
            (
                extraction_cases_df[
                    "llm_row_id"
                ].isna()
            )
        ]
        .copy()
    )

    unused_llm_df = (
        llm_df[
            ~llm_df["llm_row_id"]
            .isin(used_llm_rows)
        ]
        .copy()
    )

    return (
        extraction_cases_df,
        unresolved_manual_df,
        unused_llm_df,
    )


# -----------------------------------------------------------------------------
# EXTRACTION METRICS
# -----------------------------------------------------------------------------

def calculate_extraction_metrics(
    extraction_cases_df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Calculate strict exact-span extraction metrics.

    A wrong-span case contributes:
    - one false positive, because the proposed span is not exact;
    - one false negative, because the correct gold span was not extracted.

    Ambiguous cases are excluded from primary metrics.
    """

    counts = (
        extraction_cases_df[
            "extraction_result"
        ]
        .value_counts()
        .to_dict()
    )

    exact_matches = int(
        counts.get(
            "exact_match",
            0,
        )
    )

    wrong_spans = int(
        counts.get(
            "wrong_span",
            0,
        )
    )

    false_positives = int(
        counts.get(
            "false_positive",
            0,
        )
    )

    missed_expectations = int(
        counts.get(
            "missed_expectation",
            0,
        )
    )

    ambiguous = int(
        counts.get(
            "ambiguous",
            0,
        )
    )

    strict_fp = (
        false_positives
        + wrong_spans
    )

    strict_fn = (
        missed_expectations
        + wrong_spans
    )

    precision = safe_divide(
        exact_matches,
        exact_matches + strict_fp,
    )

    recall = safe_divide(
        exact_matches,
        exact_matches + strict_fn,
    )

    f1 = safe_f1(
        precision,
        recall,
    )

    total_llm_extractions = (
        exact_matches
        + wrong_spans
        + false_positives
    )

    total_gold_expectations = (
        exact_matches
        + wrong_spans
        + missed_expectations
    )

    detection_true_positives = (
        exact_matches
        + wrong_spans
    )

    detection_precision = safe_divide(
        detection_true_positives,
        detection_true_positives
        + false_positives,
    )

    detection_recall = safe_divide(
        detection_true_positives,
        detection_true_positives
        + missed_expectations,
    )

    detection_f1 = safe_f1(
        detection_precision,
        detection_recall,
    )

    return {
        "exact_matches": exact_matches,
        "wrong_spans": wrong_spans,
        "false_positive_expectations": false_positives,
        "missed_expectations": missed_expectations,
        "ambiguous_cases_excluded": ambiguous,
        "evaluated_llm_extractions": total_llm_extractions,
        "evaluated_gold_expectations": total_gold_expectations,
        "strict_false_positives": strict_fp,
        "strict_false_negatives": strict_fn,
        "exact_span_precision": precision,
        "exact_span_recall": recall,
        "exact_span_f1": f1,
        "expectation_detection_precision": (
            detection_precision
        ),
        "expectation_detection_recall": (
            detection_recall
        ),
        "expectation_detection_f1": detection_f1,
    }


def calculate_extraction_by_strategy(
    extraction_cases_df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate extraction metrics separately for each strategy."""

    records: list[dict[str, Any]] = []

    strategies = (
        extraction_cases_df["strategy"]
        .dropna()
        .astype(str)
        .sort_values()
        .unique()
    )

    for strategy in strategies:
        subset = extraction_cases_df[
            extraction_cases_df["strategy"]
            .astype(str)
            ==
            strategy
        ]

        metrics = calculate_extraction_metrics(
            subset
        )

        records.append(
            {
                "strategy": strategy,
                **metrics,
            }
        )

    return pd.DataFrame(
        records
    )

def save_extraction_strategy_plots(
    strategy_df: pd.DataFrame,
) -> None:
    """
    Save thesis-facing extraction comparison figures by strategy.
    """

    if strategy_df.empty:
        return

    metric_columns = [
        "exact_span_precision",
        "exact_span_recall",
        "exact_span_f1",
    ]

    available_metrics = [
        column
        for column in metric_columns
        if column in strategy_df.columns
    ]

    if available_metrics:
        plot_df = strategy_df[
            [
                "strategy",
                *available_metrics,
            ]
        ].melt(
            id_vars="strategy",
            var_name="metric",
            value_name="score",
        )

        plot_df["metric"] = (
            plot_df["metric"]
            .replace(
                {
                    "exact_span_precision": (
                        "Exact-span precision"
                    ),
                    "exact_span_recall": (
                        "Exact-span recall"
                    ),
                    "exact_span_f1": (
                        "Exact-span F1"
                    ),
                }
            )
        )

        plt.figure(
            figsize=(9, 5)
        )

        sns.barplot(
            data=plot_df,
            x="strategy",
            y="score",
            hue="metric",
        )

        plt.ylim(0, 1)
        plt.xlabel("Strategy")
        plt.ylabel("Score")
        plt.title(
            "Expectation Extraction Performance by Strategy"
        )
        plt.xticks(rotation=20)
        plt.legend(
            title="Metric",
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
        )
        plt.tight_layout()

        plt.savefig(
            EXTRACTION_DIR
            / "extraction_metrics_by_strategy.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.savefig(
            EXTRACTION_DIR
            / "extraction_metrics_by_strategy.pdf",
            bbox_inches="tight",
        )

        plt.close()

    count_columns = [
        "exact_matches",
        "wrong_spans",
        "false_positive_expectations",
        "missed_expectations",
    ]

    available_counts = [
        column
        for column in count_columns
        if column in strategy_df.columns
    ]

    if available_counts:
        count_plot_df = strategy_df[
            [
                "strategy",
                *available_counts,
            ]
        ].melt(
            id_vars="strategy",
            var_name="result",
            value_name="count",
        )

        count_plot_df["result"] = (
            count_plot_df["result"]
            .replace(
                {
                    "exact_matches": "Exact matches",
                    "wrong_spans": "Wrong spans",
                    "false_positive_expectations": (
                        "False positives"
                    ),
                    "missed_expectations": (
                        "Missed expectations"
                    ),
                }
            )
        )

        plt.figure(
            figsize=(9, 5)
        )

        sns.barplot(
            data=count_plot_df,
            x="strategy",
            y="count",
            hue="result",
        )

        plt.xlabel("Strategy")
        plt.ylabel("Number of cases")
        plt.title(
            "Expectation Extraction Outcomes by Strategy"
        )
        plt.xticks(rotation=20)
        plt.legend(
            title="Outcome",
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
        )
        plt.tight_layout()

        plt.savefig(
            EXTRACTION_DIR
            / "extraction_counts_by_strategy.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.savefig(
            EXTRACTION_DIR
            / "extraction_counts_by_strategy.pdf",
            bbox_inches="tight",
        )

        plt.close()

def save_extraction_outputs(
    extraction_cases_df: pd.DataFrame,
) -> tuple[
    dict[str, Any],
    pd.DataFrame,
]:
    """Generate and save all extraction evaluation outputs."""

    print_section(
        "EXPECTATION EXTRACTION EVALUATION"
    )

    metrics = calculate_extraction_metrics(
        extraction_cases_df
    )

    strategy_df = (
        calculate_extraction_by_strategy(
            extraction_cases_df
        )
    )

    status_counts_df = (
        extraction_cases_df[
            "extraction_result"
        ]
        .value_counts(dropna=False)
        .rename_axis("extraction_result")
        .reset_index(name="count")
    )

    extraction_cases_df.to_csv(
        EXTRACTION_DIR
        / "extraction_cases.csv",
        index=False,
        encoding="utf-8-sig",
    )

    status_counts_df.to_csv(
        EXTRACTION_DIR
        / "extraction_status_counts.csv",
        index=False,
        encoding="utf-8-sig",
    )

    strategy_df.to_csv(
        EXTRACTION_DIR
        / "extraction_by_strategy.csv",
        index=False,
        encoding="utf-8-sig",
    )

    save_extraction_strategy_plots(
        strategy_df
    )

    summary_df = pd.DataFrame(
        [metrics]
    )

    summary_df.to_csv(
        EXTRACTION_DIR
        / "extraction_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    save_json(
        make_json_safe(metrics),
        EXTRACTION_DIR
        / "extraction_metrics.json",
    )

    case_outputs = {
        "wrong_span": "wrong_span_cases.csv",
        "false_positive": (
            "false_positive_expectations.csv"
        ),
        "missed_expectation": (
            "missed_expectations.csv"
        ),
        "ambiguous": "ambiguous_cases.csv",
    }

    for result, filename in case_outputs.items():
        subset = extraction_cases_df[
            extraction_cases_df[
                "extraction_result"
            ]
            ==
            result
        ]

        subset.to_csv(
            EXTRACTION_DIR / filename,
            index=False,
            encoding="utf-8-sig",
        )

    print(
        "Exact matches: "
        f"{metrics['exact_matches']}"
    )

    print(
        "Wrong spans: "
        f"{metrics['wrong_spans']}"
    )

    print(
        "False positives: "
        f"{metrics['false_positive_expectations']}"
    )

    print(
        "Missed expectations: "
        f"{metrics['missed_expectations']}"
    )

    print(
        "Ambiguous cases excluded: "
        f"{metrics['ambiguous_cases_excluded']}"
    )

    print(
        "Exact-span precision: "
        f"{metrics['exact_span_precision']:.4f}"
    )

    print(
        "Exact-span recall: "
        f"{metrics['exact_span_recall']:.4f}"
    )

    print(
        "Exact-span F1: "
        f"{metrics['exact_span_f1']:.4f}"
    )

    print("\nExtraction metrics by strategy:")

    if strategy_df.empty:
        print("No strategy-level extraction results available.")

    else:
        extraction_print_columns = [
            "strategy",
            "exact_matches",
            "wrong_spans",
            "false_positive_expectations",
            "missed_expectations",
            "exact_span_precision",
            "exact_span_recall",
            "exact_span_f1",
        ]

        extraction_print_columns = [
            column
            for column in extraction_print_columns
            if column in strategy_df.columns
        ]

        print(
            strategy_df[
                extraction_print_columns
            ].to_string(
                index=False,
                float_format=lambda value: (
                    f"{value:.4f}"
                ),
            )
        )

    return metrics, strategy_df


# -----------------------------------------------------------------------------
# CLASSIFICATION MATCHED DATA
# -----------------------------------------------------------------------------

def build_matched_classification_data(
    extraction_cases_df: pd.DataFrame,
    manual_df: pd.DataFrame,
    llm_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build gold/LLM label pairs for confirmed exact span matches only.

    Wrong-span, false-positive, missed and ambiguous cases are excluded.
    """

    exact_pairs = extraction_cases_df[
        (
            extraction_cases_df[
                "extraction_result"
            ]
            ==
            "exact_match"
        )
        &
        (
            extraction_cases_df[
                "normalized_exact_match"
            ]
        )
        &
        (
            extraction_cases_df[
                "llm_row_id"
            ].notna()
        )
    ].copy()

    manual_columns = [
        "manual_row_id",
        "annotation_id",
        "outcome_type",
        "certainty",
        "temporal",
        "source",
    ]

    llm_columns = [
        "llm_row_id",
        "outcome_type",
        "certainty",
        "temporal",
        "source",
    ]

    manual_labels = manual_df[
        manual_columns
    ].rename(
        columns={
            "outcome_type": "gold_outcome_type",
            "certainty": "gold_certainty",
            "temporal": "gold_temporal",
            "source": "gold_source",
        }
    )

    llm_labels = llm_df[
        llm_columns
    ].rename(
        columns={
            "outcome_type": "llm_outcome_type",
            "certainty": "llm_certainty",
            "temporal": "llm_temporal",
            "source": "llm_source",
        }
    )

    exact_pairs["llm_row_id"] = (
        exact_pairs["llm_row_id"]
        .astype(int)
    )

    matched_df = exact_pairs.merge(
        manual_labels,
        on=[
            "manual_row_id",
            "annotation_id",
        ],
        how="left",
        validate="one_to_one",
    )

    matched_df = matched_df.merge(
        llm_labels,
        on="llm_row_id",
        how="left",
        validate="one_to_one",
    )

    
    for dimension, (
        gold_column,
        llm_column,
    ) in LABEL_DIMENSIONS.items():

        gold_normalized_column = (
            f"gold_{dimension}_normalized"
        )

        llm_normalized_column = (
            f"llm_{dimension}_normalized"
        )

        correct_column = (
            f"{dimension}_correct"
        )

        matched_df[
            gold_normalized_column
        ] = matched_df[
            gold_column
        ].map(
            normalize_label
        )

        matched_df[
            llm_normalized_column
        ] = matched_df[
            llm_column
        ].map(
            normalize_label
        )

        missing_mask = (
            matched_df[
                gold_normalized_column
            ].eq("")
            |
            matched_df[
                llm_normalized_column
            ].eq("")
        )

        # Use pandas' nullable Boolean dtype so that the column
        # can contain True, False and pd.NA.
        correctness = (
            matched_df[
                gold_normalized_column
            ]
            .eq(
                matched_df[
                    llm_normalized_column
                ]
            )
            .astype("boolean")
        )

        correctness = correctness.mask(
            missing_mask,
            pd.NA,
        )

        matched_df[
            correct_column
        ] = correctness


    # A row is complete only when both gold and LLM labels are
    # available for all four annotation dimensions.
    complete_label_mask = pd.Series(
        True,
        index=matched_df.index,
        dtype=bool,
    )

    for dimension in LABEL_DIMENSIONS:

        complete_label_mask &= (
            matched_df[
                f"gold_{dimension}_normalized"
            ].ne("")
            &
            matched_df[
                f"llm_{dimension}_normalized"
            ].ne("")
        )

    matched_df[
        "complete_label_pair"
    ] = complete_label_mask


    # Calculate exact agreement across all four labels using
    # pandas' nullable Boolean dtype.
    all_labels_correct = pd.Series(
        True,
        index=matched_df.index,
        dtype="boolean",
    )

    for dimension in LABEL_DIMENSIONS:

        dimension_correct = matched_df[
            f"{dimension}_correct"
        ]

        all_labels_correct &= (
            dimension_correct.fillna(False)
        )

    # Rows with incomplete labels should not be treated as either
    # correct or incorrect; they are excluded from exact agreement.
    all_labels_correct = (
        all_labels_correct.mask(
            ~complete_label_mask,
            pd.NA,
        )
    )

    matched_df[
        "all_labels_correct"
    ] = all_labels_correct

    return matched_df


# -----------------------------------------------------------------------------
# CLASSIFICATION METRICS
# -----------------------------------------------------------------------------

def safely_calculate_kappa(
    gold_values: pd.Series,
    predicted_values: pd.Series,
) -> float:
    """
    Calculate Cohen's kappa while safely handling degenerate subsets.
    """

    if len(gold_values) == 0:
        return float("nan")

    try:
        return float(
            cohen_kappa_score(
                gold_values,
                predicted_values,
            )
        )

    except ValueError:
        return float("nan")


def evaluate_label_dimension(
    matched_df: pd.DataFrame,
    dimension: str,
    output_directory: Path,
    save_confusion_plot: bool = True,
) -> dict[str, Any]:
    """Evaluate one annotation label dimension."""

    gold_column = (
        f"gold_{dimension}_normalized"
    )

    llm_column = (
        f"llm_{dimension}_normalized"
    )

    valid_mask = (
        matched_df[gold_column].ne("")
        &
        matched_df[llm_column].ne("")
    )

    subset = matched_df[
        valid_mask
    ].copy()

    evaluated_n = len(subset)

    excluded_missing = (
        len(matched_df)
        - evaluated_n
    )

    if evaluated_n == 0:
        empty_report = pd.DataFrame()

        empty_report.to_csv(
            output_directory
            / f"classification_report_{dimension}.csv",
            encoding="utf-8-sig",
        )

        return {
            "label": dimension,
            "evaluated_n": 0,
            "excluded_missing": excluded_missing,
            "accuracy": float("nan"),
            "deviation": float("nan"),
            "macro_precision": float("nan"),
            "macro_recall": float("nan"),
            "macro_f1": float("nan"),
            "weighted_f1": float("nan"),
            "cohen_kappa": float("nan"),
        }

    gold_values = subset[
        gold_column
    ]

    llm_values = subset[
        llm_column
    ]

    report = classification_report(
        gold_values,
        llm_values,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(
        report
    ).T

    report_df.to_csv(
        output_directory
        / f"classification_report_{dimension}.csv",
        encoding="utf-8-sig",
    )

    accuracy = float(
        accuracy_score(
            gold_values,
            llm_values,
        )
    )

    kappa = safely_calculate_kappa(
        gold_values,
        llm_values,
    )

    labels = sorted(
        set(gold_values.tolist())
        |
        set(llm_values.tolist())
    )

    matrix = confusion_matrix(
        gold_values,
        llm_values,
        labels=labels,
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels,
    )

    matrix_df.to_csv(
        output_directory
        / f"confusion_matrix_{dimension}.csv",
        encoding="utf-8-sig",
    )

    if save_confusion_plot:
        figure_width = max(
            6,
            0.8 * len(labels) + 2,
        )

        figure_height = max(
            5,
            0.7 * len(labels) + 2,
        )

        plt.figure(
            figsize=(
                figure_width,
                figure_height,
            )
        )

        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            xticklabels=labels,
            yticklabels=labels,
            cbar=False,
        )

        plt.xlabel("LLM annotation")
        plt.ylabel("Human gold annotation")

        plt.title(
            "Confusion Matrix — "
            f"{dimension.replace('_', ' ').title()}"
        )

        plt.tight_layout()

        plt.savefig(
            CONFUSION_MATRIX_DIR
            / f"confusion_matrix_{dimension}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.savefig(
            CONFUSION_MATRIX_DIR
            / f"confusion_matrix_{dimension}.pdf",
            bbox_inches="tight",
        )

        plt.close()

    return {
        "label": dimension,
        "evaluated_n": evaluated_n,
        "excluded_missing": excluded_missing,
        "accuracy": accuracy,
        "deviation": 1 - accuracy,
        "macro_precision": report[
            "macro avg"
        ]["precision"],
        "macro_recall": report[
            "macro avg"
        ]["recall"],
        "macro_f1": report[
            "macro avg"
        ]["f1-score"],
        "weighted_f1": report[
            "weighted avg"
        ]["f1-score"],
        "cohen_kappa": kappa,
    }


def calculate_classification_by_strategy(
    matched_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate classification agreement separately by strategy.

    The same global class set is used for every strategy within each
    label dimension. This ensures that macro-F1 values are comparable
    across strategies.
    """

    records: list[dict[str, Any]] = []

    strategies = (
        matched_df["strategy"]
        .dropna()
        .astype(str)
        .sort_values()
        .unique()
    )

    global_labels: dict[str, list[str]] = {}

    for dimension in LABEL_DIMENSIONS:
        gold_column = (
            f"gold_{dimension}_normalized"
        )

        llm_column = (
            f"llm_{dimension}_normalized"
        )

        global_valid = matched_df[
            matched_df[gold_column].ne("")
            &
            matched_df[llm_column].ne("")
        ]

        global_labels[dimension] = sorted(
            set(
                global_valid[
                    gold_column
                ].tolist()
            )
            |
            set(
                global_valid[
                    llm_column
                ].tolist()
            )
        )

    for strategy in strategies:
        subset = matched_df[
            matched_df["strategy"]
            .astype(str)
            ==
            strategy
        ].copy()

        dimension_f1_scores: list[float] = []

        record: dict[str, Any] = {
            "strategy": strategy,
            "matched_expectations": len(subset),
        }

        for dimension in LABEL_DIMENSIONS:
            gold_column = (
                f"gold_{dimension}_normalized"
            )

            llm_column = (
                f"llm_{dimension}_normalized"
            )

            valid = subset[
                subset[gold_column].ne("")
                &
                subset[llm_column].ne("")
            ]

            labels = global_labels[
                dimension
            ]

            if valid.empty or not labels:
                evaluated_n = 0
                accuracy = float("nan")
                macro_f1 = float("nan")
                weighted_f1 = float("nan")
                kappa = float("nan")

            else:
                evaluated_n = len(valid)

                accuracy = float(
                    accuracy_score(
                        valid[gold_column],
                        valid[llm_column],
                    )
                )

                report = classification_report(
                    valid[gold_column],
                    valid[llm_column],
                    labels=labels,
                    output_dict=True,
                    zero_division=0,
                )

                macro_f1 = float(
                    report[
                        "macro avg"
                    ]["f1-score"]
                )

                weighted_f1 = float(
                    report[
                        "weighted avg"
                    ]["f1-score"]
                )

                kappa = safely_calculate_kappa(
                    valid[gold_column],
                    valid[llm_column],
                )

                dimension_f1_scores.append(
                    macro_f1
                )

            record[
                f"{dimension}_evaluated_n"
            ] = evaluated_n

            record[
                f"{dimension}_accuracy"
            ] = accuracy

            record[
                f"{dimension}_macro_f1"
            ] = macro_f1

            record[
                f"{dimension}_weighted_f1"
            ] = weighted_f1

            record[
                f"{dimension}_cohen_kappa"
            ] = kappa

        complete_subset = subset[
            subset["complete_label_pair"]
        ]

        record[
            "complete_label_pairs"
        ] = len(
            complete_subset
        )

        if complete_subset.empty:
            exact_label_accuracy = (
                float("nan")
            )

        else:
            exact_label_accuracy = float(
                complete_subset[
                    "all_labels_correct"
                ]
                .astype(bool)
                .mean()
            )

        record[
            "exact_label_accuracy"
        ] = exact_label_accuracy

        record[
            "exact_label_deviation"
        ] = (
            1 - exact_label_accuracy
            if not math.isnan(
                exact_label_accuracy
            )
            else float("nan")
        )

        record[
            "mean_dimension_macro_f1"
        ] = (
            float(
                np.mean(
                    dimension_f1_scores
                )
            )
            if dimension_f1_scores
            else float("nan")
        )

        records.append(
            record
        )

    return pd.DataFrame(
        records
    )

def calculate_overall_per_class_metrics(
    matched_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create one combined long-format table containing per-class
    precision, recall, F1 and support for all label dimensions.
    """

    records: list[dict[str, Any]] = []

    for dimension in LABEL_DIMENSIONS:
        gold_column = (
            f"gold_{dimension}_normalized"
        )

        llm_column = (
            f"llm_{dimension}_normalized"
        )

        valid_mask = (
            matched_df[gold_column].ne("")
            &
            matched_df[llm_column].ne("")
        )

        subset = matched_df.loc[
            valid_mask,
            [
                gold_column,
                llm_column,
            ],
        ].copy()

        if subset.empty:
            continue

        labels = sorted(
            set(
                subset[gold_column].tolist()
            )
            |
            set(
                subset[llm_column].tolist()
            )
        )

        report = classification_report(
            subset[gold_column],
            subset[llm_column],
            labels=labels,
            output_dict=True,
            zero_division=0,
        )

        for class_label in labels:
            class_metrics = report[
                class_label
            ]

            records.append(
                {
                    "dimension": dimension,
                    "class": class_label,
                    "precision": float(
                        class_metrics[
                            "precision"
                        ]
                    ),
                    "recall": float(
                        class_metrics[
                            "recall"
                        ]
                    ),
                    "f1": float(
                        class_metrics[
                            "f1-score"
                        ]
                    ),
                    "support": int(
                        class_metrics[
                            "support"
                        ]
                    ),
                }
            )

    return pd.DataFrame(
        records,
        columns=[
            "dimension",
            "class",
            "precision",
            "recall",
            "f1",
            "support",
        ],
    )


def calculate_per_class_metrics_by_strategy(
    matched_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate per-class classification metrics separately for every
    strategy and label dimension.

    A fixed global class set is used within each dimension so that
    results are directly comparable across strategies.
    """

    records: list[dict[str, Any]] = []

    strategy_values = (
        matched_df["strategy"]
        .dropna()
        .astype(str)
        .sort_values()
        .unique()
    )

    global_labels: dict[str, list[str]] = {}

    for dimension in LABEL_DIMENSIONS:
        gold_column = (
            f"gold_{dimension}_normalized"
        )

        llm_column = (
            f"llm_{dimension}_normalized"
        )

        global_valid = matched_df[
            matched_df[gold_column].ne("")
            &
            matched_df[llm_column].ne("")
        ]

        global_labels[dimension] = sorted(
            set(
                global_valid[
                    gold_column
                ].tolist()
            )
            |
            set(
                global_valid[
                    llm_column
                ].tolist()
            )
        )

    for strategy in strategy_values:
        strategy_subset = matched_df[
            matched_df["strategy"]
            .astype(str)
            ==
            strategy
        ].copy()

        for dimension in LABEL_DIMENSIONS:
            gold_column = (
                f"gold_{dimension}_normalized"
            )

            llm_column = (
                f"llm_{dimension}_normalized"
            )

            valid_mask = (
                strategy_subset[
                    gold_column
                ].ne("")
                &
                strategy_subset[
                    llm_column
                ].ne("")
            )

            evaluation_df = (
                strategy_subset.loc[
                    valid_mask,
                    [
                        gold_column,
                        llm_column,
                    ],
                ]
                .copy()
            )

            labels = global_labels[
                dimension
            ]

            if not labels:
                continue

            if evaluation_df.empty:
                for class_label in labels:
                    records.append(
                        {
                            "strategy": strategy,
                            "dimension": dimension,
                            "class": class_label,
                            "precision": 0.0,
                            "recall": 0.0,
                            "f1": 0.0,
                            "support": 0,
                            "predicted_count": 0,
                        }
                    )

                continue

            report = classification_report(
                evaluation_df[
                    gold_column
                ],
                evaluation_df[
                    llm_column
                ],
                labels=labels,
                output_dict=True,
                zero_division=0,
            )

            predicted_counts = (
                evaluation_df[
                    llm_column
                ]
                .value_counts()
                .to_dict()
            )

            for class_label in labels:
                class_metrics = report[
                    class_label
                ]

                records.append(
                    {
                        "strategy": strategy,
                        "dimension": dimension,
                        "class": class_label,
                        "precision": float(
                            class_metrics[
                                "precision"
                            ]
                        ),
                        "recall": float(
                            class_metrics[
                                "recall"
                            ]
                        ),
                        "f1": float(
                            class_metrics[
                                "f1-score"
                            ]
                        ),
                        "support": int(
                            class_metrics[
                                "support"
                            ]
                        ),
                        "predicted_count": int(
                            predicted_counts.get(
                                class_label,
                                0,
                            )
                        ),
                    }
                )

    return pd.DataFrame(
        records,
        columns=[
            "strategy",
            "dimension",
            "class",
            "precision",
            "recall",
            "f1",
            "support",
            "predicted_count",
        ],
    )

def save_confusion_matrices_by_strategy(
    matched_df: pd.DataFrame,
) -> None:
    """
    Save a confusion matrix for each strategy and label dimension.

    A fixed global class set is used for every strategy within each
    label dimension. This ensures that confusion-matrix axes are
    directly comparable between strategies.

    Outputs are placed in one subdirectory per strategy.
    """

    # Build one global label set for each annotation dimension.
    #
    # This block belongs here: immediately after the docstring and
    # before strategy_values is calculated.
    global_labels: dict[
        str,
        list[str],
    ] = {}

    for dimension in LABEL_DIMENSIONS:
        gold_column = (
            f"gold_{dimension}_normalized"
        )

        llm_column = (
            f"llm_{dimension}_normalized"
        )

        global_valid = matched_df[
            matched_df[
                gold_column
            ].ne("")
            &
            matched_df[
                llm_column
            ].ne("")
        ]

        global_labels[
            dimension
        ] = sorted(
            set(
                global_valid[
                    gold_column
                ].tolist()
            )
            |
            set(
                global_valid[
                    llm_column
                ].tolist()
            )
        )

    strategy_values = (
        matched_df["strategy"]
        .dropna()
        .astype(str)
        .sort_values()
        .unique()
    )

    for strategy in strategy_values:
        strategy_subset = matched_df[
            matched_df["strategy"]
            .astype(str)
            ==
            strategy
        ].copy()

        strategy_directory = (
            STRATEGY_CONFUSION_MATRIX_DIR
            / safe_filename(strategy)
        )

        strategy_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        for dimension in LABEL_DIMENSIONS:
            gold_column = (
                f"gold_{dimension}_normalized"
            )

            llm_column = (
                f"llm_{dimension}_normalized"
            )

            valid_mask = (
                strategy_subset[
                    gold_column
                ].ne("")
                &
                strategy_subset[
                    llm_column
                ].ne("")
            )

            evaluation_df = (
                strategy_subset.loc[
                    valid_mask,
                    [
                        gold_column,
                        llm_column,
                    ],
                ]
                .copy()
            )

            labels = global_labels[
                dimension
            ]

            if (
                evaluation_df.empty
                or not labels
            ):
                continue

            gold_values = evaluation_df[
                gold_column
            ]

            predicted_values = evaluation_df[
                llm_column
            ]

            matrix = confusion_matrix(
                gold_values,
                predicted_values,
                labels=labels,
            )

            matrix_df = pd.DataFrame(
                matrix,
                index=labels,
                columns=labels,
            )

            matrix_df.index.name = (
                "human_gold"
            )

            matrix_df.columns.name = (
                "llm_prediction"
            )

            matrix_df.to_csv(
                strategy_directory
                / (
                    f"confusion_matrix_"
                    f"{dimension}.csv"
                ),
                encoding="utf-8-sig",
            )

            figure_width = max(
                6,
                0.8 * len(labels) + 2,
            )

            figure_height = max(
                5,
                0.7 * len(labels) + 2,
            )

            plt.figure(
                figsize=(
                    figure_width,
                    figure_height,
                )
            )

            sns.heatmap(
                matrix,
                annot=True,
                fmt="d",
                xticklabels=labels,
                yticklabels=labels,
                cbar=False,
            )

            plt.xlabel(
                "LLM annotation"
            )

            plt.ylabel(
                "Human gold annotation"
            )

            plt.title(
                (
                    "Confusion Matrix — "
                    f"{dimension.replace('_', ' ').title()}"
                    "\n"
                    f"Strategy: {strategy}"
                )
            )

            plt.tight_layout()

            plt.savefig(
                strategy_directory
                / (
                    f"confusion_matrix_"
                    f"{dimension}.png"
                ),
                dpi=300,
                bbox_inches="tight",
            )

            plt.savefig(
                strategy_directory
                / (
                    f"confusion_matrix_"
                    f"{dimension}.pdf"
                ),
                bbox_inches="tight",
            )

            plt.close()


def save_classification_plots(
    metric_summary_df: pd.DataFrame,
    disagreement_dimension_df: pd.DataFrame,
    strategy_df: pd.DataFrame,
) -> None:
    """
    Save classification summary and strategy-comparison plots.

    Every figure is saved in both PNG and PDF format.
    """

    # -----------------------------------------------------------------------------
    # Overall macro F1 by annotation dimension
    # -----------------------------------------------------------------------------

    if not metric_summary_df.empty:
        macro_f1_plot_df = (
            metric_summary_df.dropna(
                subset=["macro_f1"]
            )
        )

        if not macro_f1_plot_df.empty:
            plt.figure(
                figsize=(7, 4.5)
            )

            sns.barplot(
                data=macro_f1_plot_df,
                x="label",
                y="macro_f1",
            )

            plt.ylim(0, 1)

            plt.title(
                "Macro F1 by Annotation Dimension"
            )

            plt.ylabel(
                "Macro F1"
            )

            plt.xlabel(
                "Label dimension"
            )

            plt.xticks(
                rotation=20
            )

            plt.tight_layout()

            plt.savefig(
                CLASSIFICATION_DIR
                / "macro_f1_by_label.png",
                dpi=300,
                bbox_inches="tight",
            )

            plt.savefig(
                CLASSIFICATION_DIR
                / "macro_f1_by_label.pdf",
                bbox_inches="tight",
            )

            plt.close()

    # -----------------------------------------------------------------------------
    # Overall disagreement rate by annotation dimension
    # -----------------------------------------------------------------------------

    if not disagreement_dimension_df.empty:
        disagreement_plot_df = (
            disagreement_dimension_df.dropna(
                subset=[
                    "disagreement_rate"
                ]
            )
        )

        if not disagreement_plot_df.empty:
            plt.figure(
                figsize=(7, 4.5)
            )

            sns.barplot(
                data=disagreement_plot_df,
                x="label",
                y="disagreement_rate",
            )

            plt.ylim(0, 1)

            plt.title(
                "Disagreement Rate by Label Dimension"
            )

            plt.ylabel(
                "Disagreement rate"
            )

            plt.xlabel(
                "Label dimension"
            )

            plt.xticks(
                rotation=20
            )

            plt.tight_layout()

            plt.savefig(
                CLASSIFICATION_DIR
                / "disagreement_by_dimension.png",
                dpi=300,
                bbox_inches="tight",
            )

            plt.savefig(
                CLASSIFICATION_DIR
                / "disagreement_by_dimension.pdf",
                bbox_inches="tight",
            )

            plt.close()

    # -----------------------------------------------------------------------------
    # Strategy-level plots
    # -----------------------------------------------------------------------------

    if strategy_df.empty:
        return

    # -----------------------------------------------------------------------------
    # Exact-label deviation by strategy
    # -----------------------------------------------------------------------------

    deviation_plot_df = (
        strategy_df.dropna(
            subset=[
                "exact_label_deviation"
            ]
        )
    )

    if not deviation_plot_df.empty:
        plt.figure(
            figsize=(7, 4.5)
        )

        sns.barplot(
            data=deviation_plot_df,
            x="strategy",
            y="exact_label_deviation",
        )

        plt.ylim(0, 1)

        plt.title(
            "Exact-Label Deviation by Strategy"
        )

        plt.ylabel(
            "Deviation rate"
        )

        plt.xlabel(
            "Strategy"
        )

        plt.xticks(
            rotation=20
        )

        plt.tight_layout()

        plt.savefig(
            CLASSIFICATION_DIR
            / "strategy_deviation.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.savefig(
            CLASSIFICATION_DIR
            / "strategy_deviation.pdf",
            bbox_inches="tight",
        )

        plt.close()

    # -----------------------------------------------------------------------------
    # Mean dimension macro F1 by strategy
    # -----------------------------------------------------------------------------

    mean_macro_plot_df = (
        strategy_df.dropna(
            subset=[
                "mean_dimension_macro_f1"
            ]
        )
    )

    if not mean_macro_plot_df.empty:
        plt.figure(
            figsize=(7, 4.5)
        )

        sns.barplot(
            data=mean_macro_plot_df,
            x="strategy",
            y="mean_dimension_macro_f1",
        )

        plt.ylim(0, 1)

        plt.title(
            "Mean Annotation Macro F1 by Strategy"
        )

        plt.ylabel(
            "Mean macro F1"
        )

        plt.xlabel(
            "Strategy"
        )

        plt.xticks(
            rotation=20
        )

        plt.tight_layout()

        plt.savefig(
            CLASSIFICATION_DIR
            / "strategy_macro_f1.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.savefig(
            CLASSIFICATION_DIR
            / "strategy_macro_f1.pdf",
            bbox_inches="tight",
        )

        plt.close()

    # -----------------------------------------------------------------------------
    # Macro F1 by strategy and annotation dimension
    # -----------------------------------------------------------------------------

    strategy_metric_columns = [
        "outcome_type_macro_f1",
        "certainty_macro_f1",
        "temporal_macro_f1",
        "source_macro_f1",
    ]

    available_columns = [
        column
        for column in strategy_metric_columns
        if column in strategy_df.columns
    ]

    if available_columns:
        detailed_plot_df = strategy_df[
            [
                "strategy",
                *available_columns,
            ]
        ].melt(
            id_vars="strategy",
            var_name="dimension",
            value_name="macro_f1",
        )

        detailed_plot_df[
            "dimension"
        ] = detailed_plot_df[
            "dimension"
        ].replace(
            {
                "outcome_type_macro_f1": (
                    "Outcome type"
                ),
                "certainty_macro_f1": (
                    "Certainty"
                ),
                "temporal_macro_f1": (
                    "Temporal"
                ),
                "source_macro_f1": (
                    "Source"
                ),
            }
        )

        detailed_plot_df = (
            detailed_plot_df.dropna(
                subset=["macro_f1"]
            )
        )

        if not detailed_plot_df.empty:
            plt.figure(
                figsize=(10, 5.5)
            )

            sns.barplot(
                data=detailed_plot_df,
                x="strategy",
                y="macro_f1",
                hue="dimension",
            )

            plt.ylim(0, 1)

            plt.xlabel(
                "Strategy"
            )

            plt.ylabel(
                "Macro F1"
            )

            plt.title(
                "Classification Macro F1 by "
                "Strategy and Label Dimension"
            )

            plt.xticks(
                rotation=20
            )

            plt.legend(
                title="Label dimension",
                bbox_to_anchor=(
                    1.02,
                    1,
                ),
                loc="upper left",
            )

            plt.tight_layout()

            plt.savefig(
                CLASSIFICATION_DIR
                / (
                    "strategy_macro_f1_"
                    "by_dimension.png"
                ),
                dpi=300,
                bbox_inches="tight",
            )

            plt.savefig(
                CLASSIFICATION_DIR
                / (
                    "strategy_macro_f1_"
                    "by_dimension.pdf"
                ),
                bbox_inches="tight",
            )

            plt.close()


def save_classification_outputs(
    matched_df: pd.DataFrame,
) -> dict[str, Any]:
    """Generate and save all label-classification outputs."""

    print_section(
        "LABEL CLASSIFICATION EVALUATION"
    )

    matched_df.to_csv(
        CLASSIFICATION_DIR
        / "matched_expectations.csv",
        index=False,
        encoding="utf-8-sig",
    )

    metric_records: list[
        dict[str, Any]
    ] = []

    disagreement_records: list[
        dict[str, Any]
    ] = []

    for dimension in LABEL_DIMENSIONS:
        metrics = evaluate_label_dimension(
            matched_df,
            dimension,
            CLASSIFICATION_DIR,
        )

        metric_records.append(
            metrics
        )

        correct_column = (
            f"{dimension}_correct"
        )

        evaluated_mask = matched_df[
            correct_column
        ].notna()

        disagreement_count = int(
            (
                matched_df.loc[
                    evaluated_mask,
                    correct_column,
                ]
                ==
                False
            ).sum()
        )

        evaluated_n = int(
            evaluated_mask.sum()
        )

        disagreement_records.append(
            {
                "label": dimension,
                "evaluated_n": evaluated_n,
                "disagreement_count": (
                    disagreement_count
                ),
                "disagreement_rate": safe_divide(
                    disagreement_count,
                    evaluated_n,
                ),
            }
        )

    metric_summary_df = pd.DataFrame(
        metric_records
    )

    disagreement_dimension_df = pd.DataFrame(
        disagreement_records
    )

    complete_pairs = matched_df[
        matched_df["complete_label_pair"]
    ].copy()

    if complete_pairs.empty:
        overall_exact_label_accuracy = (
            float("nan")
        )

    else:
        overall_exact_label_accuracy = float(
            complete_pairs[
                "all_labels_correct"
            ]
            .astype(bool)
            .mean()
        )

    exact_summary = {
        "matched_expectations": len(
            matched_df
        ),
        "complete_label_pairs": len(
            complete_pairs
        ),
        "excluded_incomplete_label_pairs": (
            len(matched_df)
            - len(complete_pairs)
        ),
        "all_label_exact_match_accuracy": (
            overall_exact_label_accuracy
        ),
        "all_label_deviation_rate": (
            1 - overall_exact_label_accuracy
            if not math.isnan(
                overall_exact_label_accuracy
            )
            else float("nan")
        ),
    }

    exact_summary_df = pd.DataFrame(
        [exact_summary]
    )

    disagreement_df = matched_df[
        (
            matched_df[
                "complete_label_pair"
            ]
        )
        &
        (
            matched_df[
                "all_labels_correct"
            ]
            ==
            False
        )
    ].copy()

    strategy_df = (
        calculate_classification_by_strategy(
            matched_df
        )
    )

    overall_per_class_df = (
        calculate_overall_per_class_metrics(
            matched_df
        )
    )

    per_class_by_strategy_df = (
        calculate_per_class_metrics_by_strategy(
            matched_df
        )
    )

    metric_summary_df.to_csv(
        CLASSIFICATION_DIR
        / "metric_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    exact_summary_df.to_csv(
        CLASSIFICATION_DIR
        / "exact_label_agreement.csv",
        index=False,
        encoding="utf-8-sig",
    )

    disagreement_df.to_csv(
        CLASSIFICATION_DIR
        / "disagreement_cases.csv",
        index=False,
        encoding="utf-8-sig",
    )

    disagreement_dimension_df.to_csv(
        CLASSIFICATION_DIR
        / "disagreement_by_dimension.csv",
        index=False,
        encoding="utf-8-sig",
    )

    strategy_df.to_csv(
        CLASSIFICATION_DIR
        / "classification_by_strategy.csv",
        index=False,
        encoding="utf-8-sig",
    )

    overall_per_class_df.to_csv(
        CLASSIFICATION_DIR
        / "overall_per_class_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    per_class_by_strategy_df.to_csv(
        CLASSIFICATION_DIR
        / "per_class_by_strategy.csv",
        index=False,
        encoding="utf-8-sig",
    )

    save_classification_plots(
        metric_summary_df,
        disagreement_dimension_df,
        strategy_df,
    )

    save_confusion_matrices_by_strategy(
        matched_df
    )

    classification_summary = {
        **exact_summary,
        "dimensions": metric_records,
        "strategy_metrics": (
            strategy_df.to_dict(
                orient="records"
            )
        ),
        "overall_per_class_metrics": (
            overall_per_class_df.to_dict(
                orient="records"
            )
        ),
        "per_class_by_strategy": (
            per_class_by_strategy_df.to_dict(
                orient="records"
            )
        ),
    }

    save_json(
        make_json_safe(
            classification_summary
        ),
        CLASSIFICATION_DIR
        / "classification_metrics.json",
    )

    print(
        "Exactly matched expectations used for "
        f"classification: {len(matched_df)}"
    )

    print(
        "Complete four-label pairs: "
        f"{len(complete_pairs)}"
    )

    if math.isnan(
        overall_exact_label_accuracy
    ):
        print(
            "All-label exact-match accuracy: "
            "not available"
        )

    else:
        print(
            "All-label exact-match accuracy: "
            f"{overall_exact_label_accuracy:.4f}"
        )

    print("\nDimension metrics:")
    print(
        metric_summary_df.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        )
    )

    print("\nClassification metrics by strategy:")

    if strategy_df.empty:
        print(
            "No strategy-level classification "
            "results available."
        )

    else:
        strategy_print_columns = [
            "strategy",
            "matched_expectations",
            "complete_label_pairs",
            "exact_label_accuracy",
            "mean_dimension_macro_f1",
            "outcome_type_macro_f1",
            "certainty_macro_f1",
            "temporal_macro_f1",
            "source_macro_f1",
        ]

        strategy_print_columns = [
            column
            for column in strategy_print_columns
            if column in strategy_df.columns
        ]

        print(
            strategy_df[
                strategy_print_columns
            ].to_string(
                index=False,
                float_format=lambda value: (
                    f"{value:.4f}"
                ),
            )
        )

    print("\nOverall per-class metrics:")

    if overall_per_class_df.empty:
        print(
            "No per-class classification "
            "results available."
        )

    else:
        print(
            overall_per_class_df.to_string(
                index=False,
                float_format=lambda value: (
                    f"{value:.4f}"
                ),
            )
        )

    print(
        "\nPer-class metrics by strategy "
        "saved to:"
    )

    print(
        CLASSIFICATION_DIR
        / "per_class_by_strategy.csv"
    )

    print(
        "\nStrategy-level confusion matrices "
        "saved under:"
    )

    print(
        STRATEGY_CONFUSION_MATRIX_DIR
    )

    return classification_summary


# -----------------------------------------------------------------------------
# LATEX TABLE GENERATION
# -----------------------------------------------------------------------------

def format_latex_value(
    value: Any,
    decimals: int = 3,
) -> str:
    """
    Format values for thesis-facing LaTeX tables.

    Counts are shown as integers.
    Metric values are shown to the requested number of decimals.
    Missing values are represented with an em dash.
    """

    if pd.isna(value):
        return "—"

    if isinstance(
        value,
        (
            int,
            np.integer,
        ),
    ):
        return str(int(value))

    if isinstance(
        value,
        (
            float,
            np.floating,
        ),
    ):
        if float(value).is_integer():
            return str(int(value))

        return f"{float(value):.{decimals}f}"

    return str(value)


def save_dataframe_as_latex(
    dataframe: pd.DataFrame,
    output_path: Path,
    caption: str,
    label: str,
    column_format: str | None = None,
    longtable: bool = False,
) -> None:
    """
    Save a DataFrame as a thesis-ready LaTeX table.

    The generated file contains a complete table or longtable environment,
    so it can be included in the thesis using \\input{...}.
    """

    latex_text = dataframe.to_latex(
        index=False,
        escape=True,
        caption=caption,
        label=label,
        position="htbp" if not longtable else None,
        column_format=column_format,
        longtable=longtable,
        multicolumn=False,
        multicolumn_format="c",
        na_rep="—",
    )

    header = (
        "% ------------------------------------------------------------\n"
        "% Automatically generated by evaluate_synthetic_annotation.py\n"
        "% Do not edit manually; rerun the evaluation script instead.\n"
        "% ------------------------------------------------------------\n\n"
    )

    output_path.write_text(
        header + latex_text,
        encoding="utf-8",
    )


def generate_extraction_summary_latex() -> Path:
    """
    Generate the main thesis table for expectation extraction results.
    """

    summary_df = pd.read_csv(
        EXTRACTION_DIR
        / "extraction_summary.csv"
    )

    metric_rows = [
        (
            "Exact span matches",
            summary_df.loc[
                0,
                "exact_matches",
            ],
        ),
        (
            "Wrong span boundaries",
            summary_df.loc[
                0,
                "wrong_spans",
            ],
        ),
        (
            "False-positive expectations",
            summary_df.loc[
                0,
                "false_positive_expectations",
            ],
        ),
        (
            "Missed expectations",
            summary_df.loc[
                0,
                "missed_expectations",
            ],
        ),
        (
            "Ambiguous cases excluded",
            summary_df.loc[
                0,
                "ambiguous_cases_excluded",
            ],
        ),
        (
            "Exact-span precision",
            summary_df.loc[
                0,
                "exact_span_precision",
            ],
        ),
        (
            "Exact-span recall",
            summary_df.loc[
                0,
                "exact_span_recall",
            ],
        ),
        (
            "Exact-span F1",
            summary_df.loc[
                0,
                "exact_span_f1",
            ],
        ),
        (
            "Expectation-detection precision",
            summary_df.loc[
                0,
                "expectation_detection_precision",
            ],
        ),
        (
            "Expectation-detection recall",
            summary_df.loc[
                0,
                "expectation_detection_recall",
            ],
        ),
        (
            "Expectation-detection F1",
            summary_df.loc[
                0,
                "expectation_detection_f1",
            ],
        ),
    ]

    thesis_df = pd.DataFrame(
        metric_rows,
        columns=[
            "Measure",
            "Value",
        ],
    )

    thesis_df["Value"] = thesis_df[
        "Value"
    ].map(
        format_latex_value
    )

    output_path = (
        LATEX_DIR
        / "synthetic_annotation_extraction.tex"
    )

    save_dataframe_as_latex(
        dataframe=thesis_df,
        output_path=output_path,
        caption=(
            "Expectation extraction agreement between the "
            "LLM annotations and human validation."
        ),
        label=(
            "tab:synthetic-annotation-extraction"
        ),
        column_format="lr",
    )

    return output_path


def generate_classification_summary_latex() -> Path:
    """
    Generate the main label-classification performance table.
    """

    metrics_df = pd.read_csv(
        CLASSIFICATION_DIR
        / "metric_summary.csv"
    )

    thesis_df = metrics_df[
        [
            "label",
            "evaluated_n",
            "accuracy",
            "macro_f1",
            "weighted_f1",
            "cohen_kappa",
        ]
    ].copy()

    thesis_df = thesis_df.rename(
        columns={
            "label": "Label dimension",
            "evaluated_n": "N",
            "accuracy": "Accuracy",
            "macro_f1": "Macro F1",
            "weighted_f1": "Weighted F1",
            "cohen_kappa": "Cohen's kappa",
        }
    )

    label_names = {
        "outcome_type": "Outcome type",
        "certainty": "Certainty",
        "temporal": "Temporal",
        "source": "Source",
    }

    thesis_df[
        "Label dimension"
    ] = thesis_df[
        "Label dimension"
    ].replace(
        label_names
    )

    for column in (
        "Accuracy",
        "Macro F1",
        "Weighted F1",
        "Cohen's kappa",
    ):
        thesis_df[column] = thesis_df[
            column
        ].map(
            format_latex_value
        )

    thesis_df["N"] = thesis_df[
        "N"
    ].map(
        lambda value: format_latex_value(
            value,
            decimals=0,
        )
    )

    output_path = (
        LATEX_DIR
        / "synthetic_annotation_classification.tex"
    )

    save_dataframe_as_latex(
        dataframe=thesis_df,
        output_path=output_path,
        caption=(
            "Classification agreement between LLM and human "
            "annotations for exactly matched expectation spans."
        ),
        label=(
            "tab:synthetic-annotation-classification"
        ),
        column_format="lrrrrr",
    )

    return output_path


def generate_exact_agreement_latex() -> Path:
    """
    Generate the table describing exact agreement across all labels.
    """

    exact_df = pd.read_csv(
        CLASSIFICATION_DIR
        / "exact_label_agreement.csv"
    )

    metric_rows = [
        (
            "Matched expectation spans",
            exact_df.loc[
                0,
                "matched_expectations",
            ],
        ),
        (
            "Complete four-label pairs",
            exact_df.loc[
                0,
                "complete_label_pairs",
            ],
        ),
        (
            "Incomplete label pairs excluded",
            exact_df.loc[
                0,
                "excluded_incomplete_label_pairs",
            ],
        ),
        (
            "All-label exact-match accuracy",
            exact_df.loc[
                0,
                "all_label_exact_match_accuracy",
            ],
        ),
        (
            "All-label deviation rate",
            exact_df.loc[
                0,
                "all_label_deviation_rate",
            ],
        ),
    ]

    thesis_df = pd.DataFrame(
        metric_rows,
        columns=[
            "Measure",
            "Value",
        ],
    )

    thesis_df["Value"] = thesis_df[
        "Value"
    ].map(
        format_latex_value
    )

    output_path = (
        LATEX_DIR
        / "synthetic_annotation_exact_agreement.tex"
    )

    save_dataframe_as_latex(
        dataframe=thesis_df,
        output_path=output_path,
        caption=(
            "Exact agreement across all four annotation "
            "dimensions for matched expectation spans."
        ),
        label=(
            "tab:synthetic-annotation-exact-agreement"
        ),
        column_format="lr",
    )

    return output_path


def generate_extraction_strategy_latex() -> Path:
    """
    Generate extraction results by prompting strategy.
    """

    strategy_df = pd.read_csv(
        EXTRACTION_DIR
        / "extraction_by_strategy.csv"
    )

    thesis_df = strategy_df[
        [
            "strategy",
            "exact_matches",
            "wrong_spans",
            "false_positive_expectations",
            "missed_expectations",
            "exact_span_precision",
            "exact_span_recall",
            "exact_span_f1",
        ]
    ].copy()

    thesis_df = thesis_df.rename(
        columns={
            "strategy": "Strategy",
            "exact_matches": "Exact",
            "wrong_spans": "Wrong span",
            "false_positive_expectations": "False positive",
            "missed_expectations": "Missed",
            "exact_span_precision": "Precision",
            "exact_span_recall": "Recall",
            "exact_span_f1": "F1",
        }
    )

    for column in (
        "Precision",
        "Recall",
        "F1",
    ):
        thesis_df[column] = thesis_df[
            column
        ].map(
            format_latex_value
        )

    for column in (
        "Exact",
        "Wrong span",
        "False positive",
        "Missed",
    ):
        thesis_df[column] = thesis_df[
            column
        ].map(
            lambda value: format_latex_value(
                value,
                decimals=0,
            )
        )

    output_path = (
        LATEX_DIR
        / "synthetic_annotation_extraction_by_strategy.tex"
    )

    save_dataframe_as_latex(
        dataframe=thesis_df,
        output_path=output_path,
        caption=(
            "Expectation extraction performance by "
            "synthetic annotation strategy."
        ),
        label=(
            "tab:synthetic-annotation-extraction-strategy"
        ),
        column_format="lrrrrrrr",
    )

    return output_path


def generate_classification_strategy_latex() -> Path:
    """
    Generate classification results by prompting strategy.
    """

    strategy_df = pd.read_csv(
        CLASSIFICATION_DIR
        / "classification_by_strategy.csv"
    )

    requested_columns = [
        "strategy",
        "matched_expectations",
        "exact_label_accuracy",
        "mean_dimension_macro_f1",
        "outcome_type_macro_f1",
        "certainty_macro_f1",
        "temporal_macro_f1",
        "source_macro_f1",
    ]

    available_columns = [
        column
        for column in requested_columns
        if column in strategy_df.columns
    ]

    thesis_df = strategy_df[
        available_columns
    ].copy()

    thesis_df = thesis_df.rename(
        columns={
            "strategy": "Strategy",
            "matched_expectations": "N",
            "exact_label_accuracy": (
                "Exact-label accuracy"
            ),
            "mean_dimension_macro_f1": (
                "Mean macro F1"
            ),
            "outcome_type_macro_f1": (
                "Outcome F1"
            ),
            "certainty_macro_f1": (
                "Certainty F1"
            ),
            "temporal_macro_f1": (
                "Temporal F1"
            ),
            "source_macro_f1": (
                "Source F1"
            ),
        }
    )

    for column in thesis_df.columns:
        if column not in {
            "Strategy",
            "N",
        }:
            thesis_df[column] = thesis_df[
                column
            ].map(
                format_latex_value
            )

    if "N" in thesis_df.columns:
        thesis_df["N"] = thesis_df[
            "N"
        ].map(
            lambda value: format_latex_value(
                value,
                decimals=0,
            )
        )

    output_path = (
        LATEX_DIR
        / "synthetic_annotation_classification_by_strategy.tex"
    )

    column_format = (
        "l"
        + "r" * (
            len(thesis_df.columns) - 1
        )
    )

    save_dataframe_as_latex(
        dataframe=thesis_df,
        output_path=output_path,
        caption=(
            "Annotation classification performance by "
            "synthetic annotation strategy."
        ),
        label=(
            "tab:synthetic-annotation-classification-strategy"
        ),
        column_format=column_format,
    )

    return output_path

def generate_per_class_strategy_latex() -> Path:
    """
    Generate a longtable containing per-class classification metrics
    for every strategy and label dimension.

    This table is most suitable for a thesis appendix.
    """

    source_path = (
        CLASSIFICATION_DIR
        / "per_class_by_strategy.csv"
    )

    per_class_df = pd.read_csv(
        source_path
    )

    thesis_df = per_class_df.copy()

    thesis_df = thesis_df.rename(
        columns={
            "strategy": "Strategy",
            "dimension": "Dimension",
            "class": "Class",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "support": "Gold N",
            "predicted_count": "Predicted N",
        }
    )

    dimension_names = {
        "outcome_type": "Outcome type",
        "certainty": "Certainty",
        "temporal": "Temporal",
        "source": "Source",
    }

    thesis_df["Dimension"] = (
        thesis_df["Dimension"]
        .replace(
            dimension_names
        )
    )

    for column in (
        "Precision",
        "Recall",
        "F1",
    ):
        thesis_df[column] = (
            thesis_df[column]
            .map(
                format_latex_value
            )
        )

    for column in (
    "Gold N",
    "Predicted N",
    ):
        thesis_df[column] = (
            thesis_df[column]
            .map(
                lambda value: (
                    format_latex_value(
                        value,
                        decimals=0,
                    )
                )
            )
        )

    thesis_df = thesis_df.sort_values(
        [
            "Strategy",
            "Dimension",
            "Class",
        ]
    )

    output_path = (
        LATEX_DIR
        / (
            "synthetic_annotation_"
            "per_class_by_strategy.tex"
        )
    )

    save_dataframe_as_latex(
        dataframe=thesis_df,
        output_path=output_path,
        caption=(
            "Per-class annotation performance by "
            "synthetic annotation strategy."
        ),
        label=(
            "tab:synthetic-annotation-"
            "per-class-strategy"
        ),
        column_format="lllrrrrr",
        longtable=True,
    )

    return output_path

def generate_latex_tables() -> list[Path]:
    """
    Generate all thesis-facing LaTeX tables.
    """

    print_section(
        "GENERATING LATEX TABLES"
    )

    generated_files = [
        generate_extraction_summary_latex(),
        generate_classification_summary_latex(),
        generate_exact_agreement_latex(),
        generate_extraction_strategy_latex(),
        generate_classification_strategy_latex(),
        generate_per_class_strategy_latex(),
    ]

    for path in generated_files:
        print(f"Saved: {path}")

    return generated_files

# -----------------------------------------------------------------------------
# DIAGNOSTICS
# -----------------------------------------------------------------------------

def build_duplicate_diagnostics(
    manual_df: pd.DataFrame,
    llm_df: pd.DataFrame,
) -> pd.DataFrame:
    """Identify duplicate normalized post/span keys."""

    records: list[pd.DataFrame] = []

    for dataset_name, dataframe in (
        ("manual", manual_df),
        ("llm", llm_df),
    ):
        duplicates = dataframe[
            dataframe[
                "normalized_match_key"
            ].duplicated(
                keep=False
            )
        ].copy()

        if duplicates.empty:
            continue

        duplicates.insert(
            0,
            "dataset",
            dataset_name,
        )

        records.append(
            duplicates
        )

    if not records:
        return pd.DataFrame()

    return pd.concat(
        records,
        ignore_index=True,
    )


def save_diagnostics(
    manual_df: pd.DataFrame,
    llm_df: pd.DataFrame,
    encoding_repairs_df: pd.DataFrame,
    annotation_issues_df: pd.DataFrame,
    extraction_cases_df: pd.DataFrame,
    unresolved_manual_df: pd.DataFrame,
    unused_llm_df: pd.DataFrame,
    csv_encoding: str,
) -> dict[str, Any]:
    """Save data-quality and reconciliation diagnostics."""

    print_section(
        "DATA AND MATCHING DIAGNOSTICS"
    )

    duplicate_df = (
        build_duplicate_diagnostics(
            manual_df,
            llm_df,
        )
    )

    low_similarity_df = (
        extraction_cases_df[
            (
                extraction_cases_df[
                    "pair_method"
                ]
                ==
                "same_post_similarity"
            )
            &
            (
                extraction_cases_df[
                    "span_similarity"
                ].fillna(0)
                <
                LOW_SIMILARITY_WARNING_THRESHOLD
            )
        ]
        .copy()
    )

    annotation_issues_df.to_csv(
        DIAGNOSTICS_DIR
        / "inconsistent_annotations.csv",
        index=False,
        encoding="utf-8-sig",
    )

    encoding_repairs_df.to_csv(
        DIAGNOSTICS_DIR
        / "encoding_repairs.csv",
        index=False,
        encoding="utf-8-sig",
    )

    unresolved_manual_df.to_csv(
        DIAGNOSTICS_DIR
        / "unresolved_manual_rows.csv",
        index=False,
        encoding="utf-8-sig",
    )

    unused_llm_df.to_csv(
        DIAGNOSTICS_DIR
        / "unused_llm_rows.csv",
        index=False,
        encoding="utf-8-sig",
    )

    duplicate_df.to_csv(
        DIAGNOSTICS_DIR
        / "duplicate_span_keys.csv",
        index=False,
        encoding="utf-8-sig",
    )

    low_similarity_df.to_csv(
        DIAGNOSTICS_DIR
        / "low_similarity_span_pairs.csv",
        index=False,
        encoding="utf-8-sig",
    )

    diagnostics = {
        "manual_rows": len(manual_df),
        "llm_rows": len(llm_df),
        "csv_encoding_used": csv_encoding,
        "encoding_repairs": len(
            encoding_repairs_df
        ),
        "annotation_consistency_issues": len(
            annotation_issues_df
        ),
        "duplicate_key_rows": len(
            duplicate_df
        ),
        "unresolved_manual_rows": len(
            unresolved_manual_df
        ),
        "unused_llm_rows": len(
            unused_llm_df
        ),
        "low_similarity_span_pairs": len(
            low_similarity_df
        ),
    }

    save_json(
        make_json_safe(diagnostics),
        DIAGNOSTICS_DIR
        / "data_validation_summary.json",
    )

    for name, value in diagnostics.items():
        print(f"{name}: {value}")

    return diagnostics


# -----------------------------------------------------------------------------
# PIPELINE VALIDATION
# -----------------------------------------------------------------------------

def enforce_reconciliation_integrity(
    annotation_issues_df: pd.DataFrame,
    unresolved_manual_df: pd.DataFrame,
    unused_llm_df: pd.DataFrame,
) -> None:
    """
    Stop the evaluation when matching integrity is compromised.

    Missing-expectation rows are expected to have no LLM pair and are
    excluded before unresolved_manual_df is created.
    """

    critical_issue_types = [
        "unknown_status",
        "inconsistent_action",
        "inconsistent_is_expectation",
        "empty_expectation_span",
        "missing_strategy",
    ]

    critical_annotation_issues = (
        annotation_issues_df[
            annotation_issues_df[
                "issue_type"
            ].isin(
                critical_issue_types
            )
        ]
    )

    messages: list[str] = []

    if not critical_annotation_issues.empty:
        issue_counts = (
            critical_annotation_issues[
                "issue_type"
            ]
            .value_counts()
            .to_dict()
        )

        issue_summary = ", ".join(
            (
                f"{issue_type}={count}"
                for issue_type, count
                in sorted(
                    issue_counts.items()
                )
            )
        )

        messages.append(
            f"{len(critical_annotation_issues)} inconsistent "
            "manual annotation rows were found "
            f"({issue_summary})."
        )

    if not unresolved_manual_df.empty:
        messages.append(
            f"{len(unresolved_manual_df)} reviewed manual rows "
            "could not be paired with an original LLM row."
        )

    if not unused_llm_df.empty:
        messages.append(
            f"{len(unused_llm_df)} original LLM rows were not "
            "represented in the manual validation workbook."
        )

    if messages:
        joined_messages = "\n- ".join(
            messages
        )

        raise ValueError(
            "Evaluation integrity checks failed:\n\n"
            f"- {joined_messages}\n\n"
            "Diagnostic files were saved under:\n"
            f"{DIAGNOSTICS_DIR}\n\n"
            "Resolve these rows before interpreting the metrics."
        )


# -----------------------------------------------------------------------------
# FINAL SUMMARY
# -----------------------------------------------------------------------------

def print_final_summary(
    extraction_metrics: dict[str, Any],
    classification_summary: dict[str, Any],
) -> None:
    """Print a concise evaluation summary."""

    print_section("FINAL SUMMARY")

    print("\nExpectation extraction:")
    print(
        "  Exact-span precision: "
        f"{extraction_metrics['exact_span_precision']:.4f}"
    )
    print(
        "  Exact-span recall: "
        f"{extraction_metrics['exact_span_recall']:.4f}"
    )
    print(
        "  Exact-span F1: "
        f"{extraction_metrics['exact_span_f1']:.4f}"
    )
    print(
        "  Wrong spans: "
        f"{extraction_metrics['wrong_spans']}"
    )
    print(
        "  False positives: "
        f"{extraction_metrics['false_positive_expectations']}"
    )
    print(
        "  Missed expectations: "
        f"{extraction_metrics['missed_expectations']}"
    )

    exact_label_accuracy = (
        classification_summary[
            "all_label_exact_match_accuracy"
        ]
    )

    print("\nLabel classification:")
    print(
        "  Exactly matched expectations: "
        f"{classification_summary['matched_expectations']}"
    )
    print(
        "  Complete label pairs: "
        f"{classification_summary['complete_label_pairs']}"
    )

    if (
        exact_label_accuracy is None
        or (
            isinstance(
                exact_label_accuracy,
                float,
            )
            and math.isnan(
                exact_label_accuracy
            )
        )
    ):
        print(
            "  All-label exact-match accuracy: "
            "not available"
        )

    else:
        print(
            "  All-label exact-match accuracy: "
            f"{exact_label_accuracy:.4f}"
        )

    print("\nFinished.")
    print(f"Outputs saved to:\n{OUTPUT_DIR}")


# -----------------------------------------------------------------------------
# MAIN PIPELINE
# -----------------------------------------------------------------------------

def main() -> None:
    """Run the full synthetic annotation evaluation."""

    create_output_directories()

    print_section(
        "SYNTHETIC ANNOTATION EVALUATION"
    )

    print(f"Project root:\n{PROJECT_ROOT}")
    print(f"\nManual validation file:\n{MANUAL_FILE}")
    print(f"\nOriginal LLM file:\n{LLM_FILE}")
    print(f"\nOutput directory:\n{OUTPUT_DIR}")

    (
        manual_df,
        llm_df,
        encoding_repairs_df,
        csv_encoding,
    ) = load_data()

    annotation_issues_df = (
        validate_manual_annotations(
            manual_df
        )
    )

    (
        extraction_cases_df,
        unresolved_manual_df,
        unused_llm_df,
    ) = build_extraction_cases(
        manual_df,
        llm_df,
    )

    diagnostics = save_diagnostics(
        manual_df=manual_df,
        llm_df=llm_df,
        encoding_repairs_df=(
            encoding_repairs_df
        ),
        annotation_issues_df=(
            annotation_issues_df
        ),
        extraction_cases_df=(
            extraction_cases_df
        ),
        unresolved_manual_df=(
            unresolved_manual_df
        ),
        unused_llm_df=unused_llm_df,
        csv_encoding=csv_encoding,
    )

    # Save extraction cases before enforcing integrity so any matching
    # problems can be inspected directly.
    extraction_cases_df.to_csv(
        EXTRACTION_DIR
        / "extraction_cases.csv",
        index=False,
        encoding="utf-8-sig",
    )

    enforce_reconciliation_integrity(
        annotation_issues_df=(
            annotation_issues_df
        ),
        unresolved_manual_df=(
            unresolved_manual_df
        ),
        unused_llm_df=unused_llm_df,
    )

    extraction_metrics, _ = (
        save_extraction_outputs(
            extraction_cases_df
        )
    )

    matched_df = (
        build_matched_classification_data(
            extraction_cases_df,
            manual_df,
            llm_df,
        )
    )

    classification_summary = (
        save_classification_outputs(
            matched_df
        )
    )

    generate_latex_tables()

    combined_summary = {
        "extraction": extraction_metrics,
        "classification": (
            classification_summary
        ),
        "diagnostics": diagnostics,
    }

    save_json(
        make_json_safe(combined_summary),
        OUTPUT_DIR
        / "evaluation_summary.json",
    )

    print_final_summary(
        extraction_metrics,
        classification_summary,
    )


if __name__ == "__main__":
    main()