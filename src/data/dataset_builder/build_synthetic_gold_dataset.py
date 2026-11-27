"""
build_synthetic_gold_dataset.py

Build the final synthetic gold-standard CSV used for classifier evaluation.

Input
-----
data/annotations/synthetic_validation/synthetic_test_validation.xlsx

The input workbook is the complete manual-validation record. It contains:

- confirmed expectations,
- corrected expectation spans,
- manually added expectations,
- removed non-expectations,
- final human-assigned labels,
- validation metadata.

Output
------
data/processed/synthetic_test_gold.csv

The output contains only genuine, manually validated expectation instances.
It includes the final corrected expectation spans and human gold labels used
for classifier evaluation.

The output intentionally does NOT contain ``input_text``. The classification
pipeline creates ``input_text`` through ``prepare_dataframe()`` in
``src/classification/dataset.py``. This ensures that the same input formatting
is used during both training and evaluation.

Rows marked as non-expectations are excluded. Validation-only columns such as
``is_expectation``, ``status``, ``annotation_action``, and
``annotator_notes`` are also excluded.

The script performs strict integrity checks before writing the output so that
annotation inconsistencies are not silently propagated into classifier
evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Final

import pandas as pd


# -----------------------------------------------------------------------------
# Project paths
# -----------------------------------------------------------------------------

BASE_DIR: Final[Path] = Path(__file__).resolve().parent

PROJECT_ROOT: Final[Path] = (BASE_DIR / ".." / ".." / "..").resolve()

DATA_DIR: Final[Path] = PROJECT_ROOT / "data"

SYNTHETIC_VALIDATION_DIR: Final[Path] = (
    DATA_DIR
    / "annotations"
    / "synthetic_validation"
)

PROCESSED_DATA_DIR: Final[Path] = DATA_DIR / "processed"

DEFAULT_INPUT_PATH: Final[Path] = (
    SYNTHETIC_VALIDATION_DIR
    / "synthetic_test_validation.xlsx"
)

DEFAULT_OUTPUT_PATH: Final[Path] = (
    PROCESSED_DATA_DIR
    / "synthetic_test_gold.csv"
)


# -----------------------------------------------------------------------------
# Dataset schema
# -----------------------------------------------------------------------------

# Columns expected in the complete manual-validation workbook.
EXPECTED_INPUT_COLUMNS: Final[list[str]] = [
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

# Columns included in the final classifier-evaluation gold standard.
#
# The order is intentionally compatible with the original synthetic test
# dataset, with annotation_id added for traceability.
#
# input_text is not included because prepare_dataframe() creates it later.
GOLD_OUTPUT_COLUMNS: Final[list[str]] = [
    "annotation_id",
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
]

LABEL_COLUMNS: Final[list[str]] = [
    "outcome_type",
    "certainty",
    "temporal",
    "source",
]


# -----------------------------------------------------------------------------
# Allowed annotation values
# -----------------------------------------------------------------------------

ALLOWED_OUTCOME_TYPES: Final[set[str]] = {
    "positive",
    "negative",
    "neutral",
}

ALLOWED_CERTAINTY_VALUES: Final[set[str]] = {
    "low",
    "medium",
    "high",
}

ALLOWED_TEMPORAL_VALUES: Final[set[str]] = {
    "prospective",
    "retrospective",
}

ALLOWED_SOURCE_VALUES: Final[set[str]] = {
    "professional",
    "personal",
    "self_efficacy",
    "social",
    "media",
    "not_specified",
}

ALLOWED_DATASET_TYPES: Final[set[str]] = {
    "synthetic",
}

# Each validation status must correspond to exactly one annotation action.
EXPECTED_STATUS_ACTION_PAIRS: Final[dict[str, str]] = {
    "confirmed": "keep",
    "wrong_span": "modify",
    "missing_expectation": "add_new",
    "not_an_expectation": "remove",
}

# Controlled categorical columns can safely be stripped and lowercased.
NORMALIZED_CATEGORICAL_COLUMNS: Final[list[str]] = [
    "dataset_type",
    "is_expectation",
    "outcome_type",
    "certainty",
    "temporal",
    "source",
    "status",
    "annotation_action",
]


# -----------------------------------------------------------------------------
# Command-line arguments
# -----------------------------------------------------------------------------

def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Create the filtered synthetic gold-standard CSV used for "
            "classifier evaluation."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=(
            "Path to the completed manual-validation XLSX file. "
            f"Default: {DEFAULT_INPUT_PATH}"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=(
            "Path for the resulting gold-standard CSV. "
            f"Default: {DEFAULT_OUTPUT_PATH}"
        ),
    )

    parser.add_argument(
        "--sheet",
        default="0",
        help=(
            "Excel sheet name or zero-based sheet index. "
            "Default: first sheet."
        ),
    )

    return parser.parse_args()


def resolve_sheet_argument(sheet_argument: str | int) -> str | int:
    """
    Convert a numeric sheet argument to an integer index.

    Examples
    --------
    --sheet 0
        Reads the first sheet.

    --sheet annotations
        Reads the sheet named 'annotations'.
    """

    if isinstance(sheet_argument, int):
        return sheet_argument

    value = str(sheet_argument).strip()

    if value.isdigit():
        return int(value)

    return value


# -----------------------------------------------------------------------------
# Console and file utilities
# -----------------------------------------------------------------------------

def print_heading(title: str) -> None:
    """Print a visible console heading."""

    border = "=" * 72
    print(f"\n{border}")
    print(title)
    print(border)


def format_row_numbers(mask: pd.Series) -> str:
    """
    Return Excel-style row numbers selected by a Boolean mask.

    DataFrame index 0 corresponds to Excel row 2 because Excel row 1 contains
    the column headers.
    """

    matching_indices = mask[mask].index
    return ", ".join(str(index + 2) for index in matching_indices)


def calculate_sha256(path: Path) -> str:
    """Calculate the SHA-256 checksum of a file."""

    digest = hashlib.sha256()

    with path.open("rb") as file_handle:
        for block in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


# -----------------------------------------------------------------------------
# Data normalization
# -----------------------------------------------------------------------------

def normalize_dataset(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize identifiers and controlled categorical fields.

    Free-text fields such as post_text, expectation_text, and annotator_notes
    are preserved exactly as written.
    """

    dataframe = dataframe.copy()

    for column in NORMALIZED_CATEGORICAL_COLUMNS:
        dataframe[column] = (
            dataframe[column]
            .astype(str)
            .str.strip()
            .str.lower()
        )

    for column in ("annotation_id", "post_id"):
        dataframe[column] = (
            dataframe[column]
            .astype(str)
            .str.strip()
        )

    return dataframe


# -----------------------------------------------------------------------------
# Validation helpers
# -----------------------------------------------------------------------------

def check_allowed_values(
    dataframe: pd.DataFrame,
    column: str,
    allowed_values: set[str],
    *,
    include_blank: bool = False,
) -> list[str]:
    """
    Check a categorical column for unexpected values.

    Returns
    -------
    list[str]
        Human-readable validation errors. An empty list means that no invalid
        values were found.
    """

    valid_values = set(allowed_values)

    if include_blank:
        valid_values.add("")

    invalid_mask = ~dataframe[column].isin(valid_values)

    if not invalid_mask.any():
        return []

    invalid_values = sorted(
        dataframe.loc[invalid_mask, column]
        .astype(str)
        .unique()
        .tolist()
    )

    rows = format_row_numbers(invalid_mask)

    return [
        (
            f"Column '{column}' contains invalid value(s) "
            f"{invalid_values} in Excel row(s): {rows}."
        )
    ]


def validate_input_columns(dataframe: pd.DataFrame) -> None:
    """Ensure that all required input columns are present."""

    missing_columns = [
        column
        for column in EXPECTED_INPUT_COLUMNS
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            "The input workbook is missing required column(s): "
            + ", ".join(missing_columns)
        )

    unexpected_columns = [
        column
        for column in dataframe.columns
        if column not in EXPECTED_INPUT_COLUMNS
    ]

    if unexpected_columns:
        print(
            "\nWarning: the workbook contains additional column(s). "
            "They will not be included in the gold-standard CSV:"
        )

        for column in unexpected_columns:
            print(f"  - {column}")


def validate_dataset(dataframe: pd.DataFrame) -> None:
    """
    Run strict integrity checks on the manual-validation dataset.

    Raises
    ------
    ValueError
        If one or more validation problems are found.
    """

    errors: list[str] = []

    # -----------------------------------------------------------------------------
    # General checks
    # -----------------------------------------------------------------------------

    if dataframe.empty:
        errors.append("The input workbook contains no annotation rows.")

    blank_annotation_id = dataframe["annotation_id"].eq("")

    if blank_annotation_id.any():
        errors.append(
            "Blank annotation_id value(s) found in Excel row(s): "
            f"{format_row_numbers(blank_annotation_id)}."
        )

    duplicate_annotation_id = (
        dataframe["annotation_id"].ne("")
        & dataframe["annotation_id"].duplicated(keep=False)
    )

    if duplicate_annotation_id.any():
        duplicate_values = sorted(
            dataframe.loc[
                duplicate_annotation_id,
                "annotation_id",
            ]
            .unique()
            .tolist()
        )

        errors.append(
            "Duplicate annotation_id value(s) found: "
            f"{duplicate_values}. Excel row(s): "
            f"{format_row_numbers(duplicate_annotation_id)}."
        )

    blank_post_id = dataframe["post_id"].eq("")

    if blank_post_id.any():
        errors.append(
            "Blank post_id value(s) found in Excel row(s): "
            f"{format_row_numbers(blank_post_id)}."
        )

    blank_post_text = (
        dataframe["post_text"]
        .astype(str)
        .str.strip()
        .eq("")
    )

    if blank_post_text.any():
        errors.append(
            "Blank post_text value(s) found in Excel row(s): "
            f"{format_row_numbers(blank_post_text)}."
        )

    # -----------------------------------------------------------------------------
    # Controlled-value checks
    # -----------------------------------------------------------------------------

    errors.extend(
        check_allowed_values(
            dataframe,
            "dataset_type",
            ALLOWED_DATASET_TYPES,
        )
    )

    errors.extend(
        check_allowed_values(
            dataframe,
            "is_expectation",
            {"yes", "no"},
        )
    )

    errors.extend(
        check_allowed_values(
            dataframe,
            "status",
            set(EXPECTED_STATUS_ACTION_PAIRS),
        )
    )

    errors.extend(
        check_allowed_values(
            dataframe,
            "annotation_action",
            set(EXPECTED_STATUS_ACTION_PAIRS.values()),
        )
    )

    # -----------------------------------------------------------------------------
    # Status/action consistency
    # -----------------------------------------------------------------------------

    for status, expected_action in EXPECTED_STATUS_ACTION_PAIRS.items():
        wrong_action_mask = (
            dataframe["status"].eq(status)
            & ~dataframe["annotation_action"].eq(expected_action)
        )

        if wrong_action_mask.any():
            errors.append(
                f"Status '{status}' must use annotation_action "
                f"'{expected_action}'. Inconsistency found in Excel row(s): "
                f"{format_row_numbers(wrong_action_mask)}."
            )

        wrong_status_mask = (
            dataframe["annotation_action"].eq(expected_action)
            & ~dataframe["status"].eq(status)
        )

        if wrong_status_mask.any():
            errors.append(
                f"annotation_action '{expected_action}' must correspond to "
                f"status '{status}'. Inconsistency found in Excel row(s): "
                f"{format_row_numbers(wrong_status_mask)}."
            )

    # -----------------------------------------------------------------------------
    # Expectation/removal consistency
    # -----------------------------------------------------------------------------

    retained_mask = dataframe["is_expectation"].eq("yes")
    removed_mask = dataframe["is_expectation"].eq("no")

    invalid_retained_decision = retained_mask & (
        dataframe["status"].eq("not_an_expectation")
        | dataframe["annotation_action"].eq("remove")
    )

    if invalid_retained_decision.any():
        errors.append(
            "Rows marked is_expectation='yes' cannot have "
            "status='not_an_expectation' or annotation_action='remove'. "
            f"Excel row(s): "
            f"{format_row_numbers(invalid_retained_decision)}."
        )

    invalid_removed_decision = removed_mask & (
        ~dataframe["status"].eq("not_an_expectation")
        | ~dataframe["annotation_action"].eq("remove")
    )

    if invalid_removed_decision.any():
        errors.append(
            "Rows marked is_expectation='no' must have "
            "status='not_an_expectation' and annotation_action='remove'. "
            f"Excel row(s): "
            f"{format_row_numbers(invalid_removed_decision)}."
        )

    # -----------------------------------------------------------------------------
    # Retained expectation checks
    # -----------------------------------------------------------------------------

    blank_expectation_text = (
        dataframe["expectation_text"]
        .astype(str)
        .str.strip()
        .eq("")
    )

    retained_with_blank_text = retained_mask & blank_expectation_text

    if retained_with_blank_text.any():
        errors.append(
            "Retained expectations must have non-empty expectation_text. "
            f"Excel row(s): "
            f"{format_row_numbers(retained_with_blank_text)}."
        )

    for column in LABEL_COLUMNS:
        missing_label_mask = retained_mask & dataframe[column].eq("")

        if missing_label_mask.any():
            errors.append(
                f"Retained expectations have blank '{column}' labels in "
                f"Excel row(s): {format_row_numbers(missing_label_mask)}."
            )

    # Validate label values only for retained expectations.
    retained_data = dataframe.loc[retained_mask]

    errors.extend(
        check_allowed_values(
            retained_data,
            "outcome_type",
            ALLOWED_OUTCOME_TYPES,
        )
    )

    errors.extend(
        check_allowed_values(
            retained_data,
            "certainty",
            ALLOWED_CERTAINTY_VALUES,
        )
    )

    errors.extend(
        check_allowed_values(
            retained_data,
            "temporal",
            ALLOWED_TEMPORAL_VALUES,
        )
    )

    errors.extend(
        check_allowed_values(
            retained_data,
            "source",
            ALLOWED_SOURCE_VALUES,
        )
    )

    # -----------------------------------------------------------------------------
    # Removed non-expectation checks
    # -----------------------------------------------------------------------------

    # Labels are undefined for rows judged not to be expectations. Therefore,
    # removed rows should have blank outcome labels in the validation workbook.
    removed_rows_with_labels = (
        removed_mask
        & dataframe[LABEL_COLUMNS].ne("").any(axis=1)
    )

    if removed_rows_with_labels.any():
        errors.append(
            "Rows marked as non-expectations should have blank outcome "
            "labels. Non-empty labels found in Excel row(s): "
            f"{format_row_numbers(removed_rows_with_labels)}."
        )

    # -----------------------------------------------------------------------------
    # Final result
    # -----------------------------------------------------------------------------

    if errors:
        numbered_errors = "\n".join(
            f"{number}. {message}"
            for number, message in enumerate(errors, start=1)
        )

        raise ValueError(
            "The gold-standard dataset was not created because validation "
            f"failed:\n\n{numbered_errors}"
        )


# -----------------------------------------------------------------------------
# Gold-standard dataset creation
# -----------------------------------------------------------------------------

def build_gold_dataset(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Create the classifier-evaluation gold-standard dataset.

    Retained rows include:

    - confirmed expectations,
    - corrected spans,
    - manually added expectations.

    Rows judged not to be expectations are excluded.

    Validation-only fields and input_text are not included in the output.
    """

    retained_mask = (
        dataframe["is_expectation"].eq("yes")
        & dataframe["annotation_action"].ne("remove")
    )

    gold_dataframe = (
        dataframe.loc[retained_mask, GOLD_OUTPUT_COLUMNS]
        .copy()
        .reset_index(drop=True)
    )

    return gold_dataframe


# -----------------------------------------------------------------------------
# Reporting
# -----------------------------------------------------------------------------

def print_summary(
    validation_dataframe: pd.DataFrame,
    gold_dataframe: pd.DataFrame,
) -> None:
    """Print a summary of the resulting gold-standard dataset."""

    total_rows = len(validation_dataframe)
    retained_rows = len(gold_dataframe)
    removed_rows = total_rows - retained_rows

    status_counts = (
        validation_dataframe["status"]
        .value_counts()
        .reindex(
            EXPECTED_STATUS_ACTION_PAIRS.keys(),
            fill_value=0,
        )
    )

    print_heading("DATASET SUMMARY")

    print(f"Total validation rows:       {total_rows:,}")
    print(f"Retained gold expectations:  {retained_rows:,}")
    print(f"Removed non-expectations:    {removed_rows:,}")
    print(
        f"Unique posts represented:    "
        f"{gold_dataframe['post_id'].nunique():,}"
    )

    print("\nValidation decisions:")

    for status, count in status_counts.items():
        print(f"  {status:<24} {count:>6,}")

    print("\nGold-standard label distributions:")

    for column in LABEL_COLUMNS:
        print(f"\n  {column}:")

        counts = gold_dataframe[column].value_counts(dropna=False)

        for value, count in counts.items():
            print(f"    {str(value):<24} {count:>6,}")

    print("\nGold-standard output columns:")

    for column in gold_dataframe.columns:
        print(f"  - {column}")

    print(
        "\nNote: input_text is intentionally absent. "
        "prepare_dataframe() will create it during evaluation."
    )


# -----------------------------------------------------------------------------
# Output
# -----------------------------------------------------------------------------

def write_gold_csv(
    gold_dataframe: pd.DataFrame,
    output_path: Path,
) -> None:
    """Write the final gold-standard dataset to UTF-8 CSV."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    gold_dataframe.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
        lineterminator="\n",
    )


# -----------------------------------------------------------------------------
# Main program
# -----------------------------------------------------------------------------

def main() -> int:
    """Run the complete gold-standard dataset build process."""

    arguments = parse_arguments()

    input_path = arguments.input.expanduser().resolve()
    output_path = arguments.output.expanduser().resolve()
    sheet = resolve_sheet_argument(arguments.sheet)

    print_heading("BUILD SYNTHETIC GOLD-STANDARD DATASET")

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Input file:   {input_path}")
    print(f"Output file:  {output_path}")
    print(f"Excel sheet:  {sheet}")

    if not input_path.exists():
        print(
            f"\nERROR: Input file not found:\n{input_path}",
            file=sys.stderr,
        )
        return 1

    if not input_path.is_file():
        print(
            f"\nERROR: The input path is not a file:\n{input_path}",
            file=sys.stderr,
        )
        return 1

    if input_path == output_path:
        print(
            "\nERROR: Input and output paths must be different.",
            file=sys.stderr,
        )
        return 1

    try:
        print("\nReading manual-validation workbook...")

        # dtype=str prevents IDs and labels from being converted to numeric
        # values or Booleans.
        #
        # keep_default_na=False keeps blank Excel cells as empty strings
        # instead of converting them to NaN.
        validation_dataframe = pd.read_excel(
            input_path,
            sheet_name=sheet,
            dtype=str,
            keep_default_na=False,
            engine="openpyxl",
        )

        # Remove accidental whitespace from Excel column names.
        validation_dataframe.columns = (
            validation_dataframe.columns
            .astype(str)
            .str.strip()
        )

        print(
            f"Loaded {len(validation_dataframe):,} rows and "
            f"{len(validation_dataframe.columns):,} columns."
        )

        print("\nChecking input schema...")
        validate_input_columns(validation_dataframe)
        print("Input schema is valid.")

        print("\nNormalizing controlled categorical values...")
        validation_dataframe = normalize_dataset(
            validation_dataframe
        )
        print("Controlled values normalized.")

        print("\nRunning annotation integrity checks...")
        validate_dataset(validation_dataframe)
        print("All annotation integrity checks passed.")

        print("\nFiltering validated expectation instances...")
        gold_dataframe = build_gold_dataset(
            validation_dataframe
        )

        if gold_dataframe.empty:
            raise ValueError(
                "No valid expectation instances remained after filtering."
            )

        print_summary(
            validation_dataframe,
            gold_dataframe,
        )

        print_heading("WRITING OUTPUT")

        write_gold_csv(
            gold_dataframe,
            output_path,
        )

        output_size = output_path.stat().st_size
        output_hash = calculate_sha256(output_path)

        print("Gold-standard CSV written successfully.")
        print(f"Rows written:  {len(gold_dataframe):,}")
        print(f"Columns:       {len(gold_dataframe.columns):,}")
        print(f"File size:     {output_size:,} bytes")
        print(f"SHA-256:       {output_hash}")
        print(f"Output path:   {output_path}")

        print("\nBuild completed successfully.")
        return 0

    except ImportError as error:
        print(
            "\nERROR: A required Python package is missing.\n"
            "Install the dependencies with:\n\n"
            "    pip install pandas openpyxl\n\n"
            f"Technical details: {error}",
            file=sys.stderr,
        )
        return 1

    except (ValueError, OSError) as error:
        print(
            f"\nERROR:\n{error}",
            file=sys.stderr,
        )

        print(
            "\nNo gold-standard CSV was produced. Correct the reported "
            "problem(s) and run the script again.",
            file=sys.stderr,
        )
        return 1

    except Exception as error:
        print(
            "\nUNEXPECTED ERROR: The script stopped because of an "
            f"unanticipated problem:\n"
            f"{type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())