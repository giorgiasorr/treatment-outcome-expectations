"""
build_real_world_annotation.py

Build the final real-world annotation file from the curated annotation workbook.

The script:

1. Loads data/annotations/curated/annotation_batch_500_curated.xlsx.
2. Normalizes controlled-value columns.
3. Validates:
   - required columns
   - allowed values for is_expectation, is_pilot, and action
   - consistency between is_expectation and action
   - expectation_text presence for expectation rows
   - expectation_text absence for non-expectation rows
   - whether expectation_text occurs verbatim in post_text
   - duplicate post IDs and exact duplicate expectation spans
   - any non-empty annotation labels against their allowed values
4. Removes:
   - pilot rows
   - non-expectation rows
   - rows marked remove
   - rows marked duplicate_remove
5. Keeps only valid expectation rows marked keep or duplicate_keep.
6. Rebuilds unique IDs as:
      <post_id>_1, <post_id>_2, ...
7. Saves:
   - real_world_annotation_annotator1.xlsx
   - real_world_annotation_annotator2.xlsx
   - real_world_annotation.csv
   - real_world_annotation_validation_issues.csv
   - real_world_annotation_summary.json

Run from the thesis project root:

    python -m src.data.dataset_builder.build_real_world_annotation

By default, validation errors do not stop output creation. Use --strict to stop
when blocking validation errors are found.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable
from openpyxl import load_workbook
from openpyxl.worksheet.datavalidation import DataValidation

import pandas as pd


# -----------------------------------------------------------------------------
# PATHS
# -----------------------------------------------------------------------------

DEFAULT_INPUT_PATH = Path(
    "data/annotations/curated/annotation_batch_500_curated.xlsx"
)
DEFAULT_OUTPUT_DIR = Path("data/annotations/curated")
DEFAULT_OUTPUT_XLSX_ANNOTATOR1 = "real_world_annotation_annotator1.xlsx"
DEFAULT_OUTPUT_XLSX_ANNOTATOR2 = "real_world_annotation_annotator2.xlsx"
DEFAULT_OUTPUT_CSV = "real_world_annotation.csv"
DEFAULT_ISSUES_CSV = "real_world_annotation_validation_issues.csv"
DEFAULT_SUMMARY_JSON = "real_world_annotation_summary.json"


# -----------------------------------------------------------------------------
# SCHEMA
# -----------------------------------------------------------------------------

REQUIRED_INPUT_COLUMNS = [
    "id",
    "post_id",
    "post_text",
    "expectation_text",
    "is_expectation",
    "outcome_type",
    "certainty",
    "temporal",
    "source",
    "is_pilot",
    "action",
    "annotator_notes",
]

OUTPUT_COLUMNS = [
    "id",
    "post_id",
    "post_text",
    "expectation_text",
    "outcome_type",
    "certainty",
    "temporal",
    "source",
    "annotator_notes",
]

ALLOWED_IS_EXPECTATION = {"yes", "no"}
ALLOWED_IS_PILOT = {"yes", "no"}
ALLOWED_ACTIONS = {
    "keep",
    "remove",
    "duplicate_keep",
    "duplicate_remove",
}

ALLOWED_LABELS = {
    "outcome_type": {"positive", "negative", "neutral"},
    "certainty": {"low", "medium", "high"},
    "temporal": {"prospective", "retrospective"},
    "source": {
        "professional",
        "personal",
        "self_efficacy",
        "social",
        "media",
        "not_specified",
    },
}

KEEP_ACTIONS = {"keep", "duplicate_keep"}
REMOVE_ACTIONS = {"remove", "duplicate_remove"}


# -----------------------------------------------------------------------------
# VALIDATION ISSUE MODEL
# -----------------------------------------------------------------------------

@dataclass
class ValidationIssue:
    source_row: int
    severity: str
    code: str
    column: str
    value: str
    message: str


# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the cleaned final real-world annotation dataset."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=f"Input workbook path. Default: {DEFAULT_INPUT_PATH}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Stop without writing the final annotation files when blocking "
            "validation errors are found."
        ),
    )
    return parser.parse_args()


def normalize_scalar(value: object) -> str:
    """
    Convert a cell to a stripped string.

    Missing values become an empty string.
    """
    if pd.isna(value):
        return ""
    return str(value).strip()


def normalize_control_value(value: object) -> str:
    """
    Normalize controlled categorical values to lowercase.

    Examples:
        ' Yes ' -> 'yes'
        'DUPLICATE_KEEP' -> 'duplicate_keep'
    """
    return normalize_scalar(value).lower()


def normalize_text_for_duplicate_check(value: object) -> str:
    """
    Normalize whitespace and case only for duplicate detection.

    The original post_text and expectation_text are preserved in output.
    """
    text = normalize_scalar(value)
    text = re.sub(r"\s+", " ", text)
    return text.casefold()


def display_value(value: object, max_length: int = 120) -> str:
    text = normalize_scalar(value).replace("\n", "\\n")
    if len(text) > max_length:
        return text[: max_length - 3] + "..."
    return text


def add_issue(
    issues: list[ValidationIssue],
    dataframe_index: int,
    severity: str,
    code: str,
    column: str,
    value: object,
    message: str,
) -> None:
    """
    Store an issue.

    source_row uses Excel-style row numbering:
    dataframe index 0 corresponds to Excel row 2 because row 1 is the header.
    """
    issues.append(
        ValidationIssue(
            source_row=int(dataframe_index) + 2,
            severity=severity,
            code=code,
            column=column,
            value=display_value(value),
            message=message,
        )
    )


def require_columns(df: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_INPUT_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(
            "Input file is missing required columns: " + ", ".join(missing)
        )


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize fields used for validation while preserving the substantive text.
    """
    df = df.copy()

    # Preserve original row order for reproducible IDs.
    df["_source_order"] = range(len(df))

    # Text-like identifier fields.
    for column in ["id", "post_id", "post_text", "expectation_text", "annotator_notes"]:
        df[column] = df[column].map(normalize_scalar)

    # Controlled fields.
    for column in ["is_expectation", "is_pilot", "action"]:
        df[column] = df[column].map(normalize_control_value)

    # Annotation labels may still be blank before Stage 2.
    for column in ALLOWED_LABELS:
        df[column] = df[column].map(normalize_control_value)

    return df


# -----------------------------------------------------------------------------
# VALIDATION
# -----------------------------------------------------------------------------

def validate_controlled_values_non_pilot(
    df: pd.DataFrame,
    issues: list[ValidationIssue],
) -> None:
    controlled_columns = {
        "is_expectation": ALLOWED_IS_EXPECTATION,
        "action": ALLOWED_ACTIONS,
    }

    for column, allowed_values in controlled_columns.items():
        for index, value in df[column].items():
            if value not in allowed_values:
                add_issue(
                    issues,
                    index,
                    "error",
                    "invalid_control_value",
                    column,
                    value,
                    f"Allowed values are: {sorted(allowed_values)}.",
                )


def validate_label_values(
    df: pd.DataFrame,
    issues: list[ValidationIssue],
) -> None:
    """
    Empty labels are allowed because this file may be built before Stage 2.
    Any non-empty label must belong to the annotation schema.
    """
    for column, allowed_values in ALLOWED_LABELS.items():
        for index, value in df[column].items():
            if value and value not in allowed_values:
                add_issue(
                    issues,
                    index,
                    "error",
                    "invalid_label_value",
                    column,
                    value,
                    f"Allowed non-empty values are: {sorted(allowed_values)}.",
                )


def validate_row_logic(
    df: pd.DataFrame,
    issues: list[ValidationIssue],
) -> None:
    for index, row in df.iterrows():
        is_expectation = row["is_expectation"]
        action = row["action"]
        expectation_text = row["expectation_text"]
        post_text = row["post_text"]

        # Skip some dependent checks if the controlled values themselves are invalid.
        valid_is_expectation = is_expectation in ALLOWED_IS_EXPECTATION
        valid_action = action in ALLOWED_ACTIONS

        if valid_is_expectation and valid_action:
            if is_expectation == "yes" and action not in KEEP_ACTIONS:
                add_issue(
                    issues,
                    index,
                    "error",
                    "expectation_action_mismatch",
                    "action",
                    action,
                    (
                        "Rows with is_expectation='yes' must use action='keep' "
                        "or action='duplicate_keep'."
                    ),
                )

            if is_expectation == "no" and action not in REMOVE_ACTIONS:
                add_issue(
                    issues,
                    index,
                    "error",
                    "non_expectation_action_mismatch",
                    "action",
                    action,
                    (
                        "Rows with is_expectation='no' must use action='remove' "
                        "or action='duplicate_remove'."
                    ),
                )

        if is_expectation == "yes" and not expectation_text:
            add_issue(
                issues,
                index,
                "error",
                "missing_expectation_text",
                "expectation_text",
                expectation_text,
                "is_expectation='yes' requires a non-empty expectation_text.",
            )

        if is_expectation == "no" and expectation_text:
            add_issue(
                issues,
                index,
                "warning",
                "unexpected_expectation_text",
                "expectation_text",
                expectation_text,
                (
                    "is_expectation='no' normally requires an empty expectation_text. "
                    "The row will be removed from the final dataset."
                ),
            )

        if is_expectation == "yes" and expectation_text and post_text:
            if expectation_text not in post_text:
                add_issue(
                    issues,
                    index,
                    "error",
                    "span_not_verbatim",
                    "expectation_text",
                    expectation_text,
                    (
                        "expectation_text does not occur character-for-character "
                        "inside post_text."
                    ),
                )

        if is_expectation == "yes" and not post_text:
            add_issue(
                issues,
                index,
                "error",
                "missing_post_text",
                "post_text",
                post_text,
                "An expectation row requires non-empty post_text.",
            )

        if not row["post_id"]:
            add_issue(
                issues,
                index,
                "error",
                "missing_post_id",
                "post_id",
                row["post_id"],
                "post_id is required to construct the final unique ID.",
            )


def validate_duplicates(
    df: pd.DataFrame,
    issues: list[ValidationIssue],
    all_rows_df: pd.DataFrame,
) -> dict:
    """
    Report repeated post IDs and exact duplicate expectation spans.

    Important:
    A repeated post_id is not automatically an error because one post may
    contain multiple valid expectations. It is therefore reported separately
    from exact duplicate spans.
    """
    duplicate_summary: dict[str, object] = {}

    # Repeated post IDs among all non-pilot rows.
    non_pilot = df.copy()
    post_id_counts = non_pilot["post_id"].value_counts(dropna=False)
    repeated_post_ids = post_id_counts[post_id_counts > 1]

    duplicate_summary["repeated_post_ids"] = {
        str(post_id): int(count)
        for post_id, count in repeated_post_ids.items()
        if str(post_id)
    }

    for post_id, count in repeated_post_ids.items():
        matching_indices = non_pilot.index[non_pilot["post_id"] == post_id].tolist()
        source_rows = [index + 2 for index in matching_indices]
        for index in matching_indices:
            add_issue(
                issues,
                index,
                "info",
                "repeated_post_id",
                "post_id",
                post_id,
                (
                    f"post_id occurs {count} times in non-pilot rows "
                    f"(source rows: {source_rows}). This may be valid when a post "
                    "contains multiple expectations."
                ),
            )

    # Exact duplicates among rows intended to be retained.
    keep_candidates = non_pilot[
        (non_pilot["is_expectation"] == "yes")
        & (non_pilot["action"].isin(KEEP_ACTIONS))
    ].copy()

    keep_candidates["_normalized_post_text"] = keep_candidates["post_text"].map(
        normalize_text_for_duplicate_check
    )
    keep_candidates["_normalized_expectation_text"] = keep_candidates[
        "expectation_text"
    ].map(normalize_text_for_duplicate_check)

    duplicate_key = [
        "post_id",
        "_normalized_post_text",
        "_normalized_expectation_text",
    ]
    exact_duplicate_mask = keep_candidates.duplicated(
        subset=duplicate_key,
        keep=False,
    )
    exact_duplicates = keep_candidates[exact_duplicate_mask]

    duplicate_groups = []
    if not exact_duplicates.empty:
        for _, group in exact_duplicates.groupby(duplicate_key, dropna=False):
            source_rows = [int(index) + 2 for index in group.index]
            actions = group["action"].tolist()

            duplicate_groups.append(
                {
                    "post_id": group.iloc[0]["post_id"],
                    "source_rows": source_rows,
                    "actions": actions,
                    "expectation_text": group.iloc[0]["expectation_text"],
                }
            )

            kept_count = int(group["action"].isin(KEEP_ACTIONS).sum())
            if kept_count > 1:
                for index, row in group.iterrows():
                    add_issue(
                        issues,
                        index,
                        "error",
                        "exact_duplicate_kept_multiple_times",
                        "action",
                        row["action"],
                        (
                            "This exact post_id + post_text + expectation_text "
                            f"combination is retained more than once at source rows "
                            f"{source_rows}. Mark only one as duplicate_keep/keep and "
                            "the others as duplicate_remove."
                        ),
                    )

    duplicate_summary["exact_duplicate_groups"] = duplicate_groups

    # Validate explicit duplicate actions.
    #
    # The retained annotation dataset excludes pilot rows, but a non-pilot row may
    # legitimately have been marked as a duplicate of a row in the pilot subset.
    # Therefore, this check searches all source rows, including pilots.
    duplicate_action_rows = non_pilot[
        non_pilot["action"].isin({"duplicate_keep", "duplicate_remove"})
    ]

    for index, row in duplicate_action_rows.iterrows():
        same_post_rows = all_rows_df[
            (all_rows_df["post_id"] == row["post_id"])
            & (all_rows_df.index != index)
        ]

        if same_post_rows.empty:
            add_issue(
                issues,
                index,
                "warning",
                "duplicate_action_without_matching_post_id",
                "action",
                row["action"],
                (
                    "The row is marked as a duplicate, but no other source row, "
                    "including pilot rows, has the same post_id."
                ),
            )

    return duplicate_summary


def validate_dataframe(
    df: pd.DataFrame,
) -> tuple[list[ValidationIssue], dict]:
    issues: list[ValidationIssue] = []

    # Validate is_pilot for every row first.
    for index, value in df["is_pilot"].items():
        if value not in ALLOWED_IS_PILOT:
            add_issue(
                issues,
                index,
                "error",
                "invalid_control_value",
                "is_pilot",
                value,
                f"Allowed values are: {sorted(ALLOWED_IS_PILOT)}.",
            )

    # Everything else is relevant only for non-pilot rows.
    non_pilot_df = df[df["is_pilot"] == "no"].copy()

    validate_controlled_values_non_pilot(non_pilot_df, issues)
    validate_label_values(non_pilot_df, issues)
    validate_row_logic(non_pilot_df, issues)
    duplicate_summary = validate_duplicates(
        non_pilot_df,
        issues,
        all_rows_df=df,
    )

    return issues, duplicate_summary


# -----------------------------------------------------------------------------
# BUILD FINAL DATASET
# -----------------------------------------------------------------------------

def build_final_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Retain only non-pilot expectation rows selected for keeping.
    """
    keep_mask = (
        (df["is_pilot"] == "no")
        & (df["is_expectation"] == "yes")
        & (df["action"].isin(KEEP_ACTIONS))
    )

    final_df = df.loc[keep_mask].copy()
    final_df = final_df.sort_values("_source_order", kind="stable").reset_index(drop=True)

    # Assign deterministic expectation numbers within each post.
    #
    # Always using _1, even for posts with only one expectation, keeps the ID
    # format uniform and prevents future collisions if another expectation is added.
    final_df["_expectation_number"] = (
        final_df.groupby("post_id", sort=False).cumcount() + 1
    )
    final_df["id"] = (
        final_df["post_id"].astype(str)
        + "_"
        + final_df["_expectation_number"].astype(str)
    )

    final_df["annotator_notes"] = ""

    # Defensive uniqueness check.
    if final_df["id"].duplicated().any():
        duplicate_ids = final_df.loc[final_df["id"].duplicated(False), "id"].tolist()
        raise RuntimeError(
            "Generated IDs are not unique. Duplicate generated IDs: "
            + ", ".join(map(str, duplicate_ids))
        )

    return final_df[OUTPUT_COLUMNS]

def add_annotation_dropdowns(xlsx_path: Path) -> None:
    """
    Add Excel dropdown lists to the four annotation-label columns.

    The dropdowns are applied to every data row in the generated workbook.
    Existing blank cells remain blank until the annotator selects a label.
    """
    workbook = load_workbook(xlsx_path)
    worksheet = workbook.active

    header_to_column = {
        cell.value: cell.column_letter
        for cell in worksheet[1]
        if cell.value is not None
    }

    dropdown_values = {
        "outcome_type": ["positive", "negative", "neutral"],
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

    last_row = worksheet.max_row

    for header, values in dropdown_values.items():
        if header not in header_to_column:
            raise ValueError(
                f"Cannot add dropdown: column {header!r} was not found in {xlsx_path}."
            )

        column_letter = header_to_column[header]

        # Excel accepts a comma-separated inline list for these short labels.
        formula = '"' + ",".join(values) + '"'

        validation = DataValidation(
            type="list",
            formula1=formula,
            allow_blank=True,
        )
        validation.error = (
            f"Select one of the permitted values for {header}."
        )
        validation.errorTitle = "Invalid annotation label"
        validation.showErrorMessage = True

        worksheet.add_data_validation(validation)
        validation.add(f"{column_letter}2:{column_letter}{last_row}")

    workbook.save(xlsx_path)

# -----------------------------------------------------------------------------
# REPORTING
# -----------------------------------------------------------------------------

def issues_to_dataframe(issues: Iterable[ValidationIssue]) -> pd.DataFrame:
    rows = [asdict(issue) for issue in issues]
    columns = ["source_row", "severity", "code", "column", "value", "message"]
    return pd.DataFrame(rows, columns=columns)


def print_issue_section(
    issues_df: pd.DataFrame,
    severity: str,
) -> None:
    subset = issues_df[issues_df["severity"] == severity]

    print(f"\n{severity.upper()}S: {len(subset)}")
    print("-" * 80)

    if subset.empty:
        print("None")
        return

    for _, issue in subset.iterrows():
        print(
            f"Row {issue['source_row']} | {issue['code']} | "
            f"{issue['column']}={issue['value']!r}"
        )
        print(f"  {issue['message']}")


def print_duplicate_summary(duplicate_summary: dict) -> None:
    print("\nDUPLICATE CHECK")
    print("-" * 80)

    repeated = duplicate_summary.get("repeated_post_ids", {})
    exact_groups = duplicate_summary.get("exact_duplicate_groups", [])

    if repeated:
        print("Repeated post_id values:")
        for post_id, count in repeated.items():
            print(f"  {post_id}: {count} rows")
    else:
        print("No repeated post_id values found among non-pilot rows.")

    if exact_groups:
        print("\nExact duplicate expectation groups:")
        for group in exact_groups:
            print(
                f"  post_id={group['post_id']} | rows={group['source_rows']} | "
                f"actions={group['actions']}"
            )
            print(f"    expectation_text={group['expectation_text']!r}")
    else:
        print("\nNo exact duplicate expectation groups found among kept candidates.")


def build_summary(
    input_df: pd.DataFrame,
    final_df: pd.DataFrame,
    issues_df: pd.DataFrame,
    duplicate_summary: dict,
) -> dict:
    non_pilot_count = int((input_df["is_pilot"] == "no").sum())
    pilot_count = int((input_df["is_pilot"] == "yes").sum())

    return {
        "input_rows": int(len(input_df)),
        "pilot_rows_removed": pilot_count,
        "non_pilot_rows": non_pilot_count,
        "rows_marked_remove": int((input_df["action"] == "remove").sum()),
        "rows_marked_duplicate_remove": int(
            (input_df["action"] == "duplicate_remove").sum()
        ),
        "final_expectation_rows": int(len(final_df)),
        "unique_posts_in_final_dataset": int(final_df["post_id"].nunique()),
        "posts_with_multiple_expectations": int(
            (final_df["post_id"].value_counts() > 1).sum()
        ),
        "validation_issue_counts": {
            severity: int((issues_df["severity"] == severity).sum())
            for severity in ["error", "warning", "info"]
        },
        "repeated_post_ids": duplicate_summary.get("repeated_post_ids", {}),
        "exact_duplicate_group_count": len(
            duplicate_summary.get("exact_duplicate_groups", [])
        ),
    }


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    input_path = args.input
    output_dir = args.output_dir

    print("=" * 80)
    print("BUILD REAL-WORLD ANNOTATION DATASET")
    print("=" * 80)
    print(f"Input:       {input_path.resolve()}")
    print(f"Output dir:  {output_dir.resolve()}")
    print(f"Strict mode: {args.strict}")

    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    print("\nLoading workbook...")
    raw_df = pd.read_excel(input_path, dtype=object)
    require_columns(raw_df)

    print(f"Loaded {len(raw_df)} rows.")

    df = normalize_dataframe(raw_df)

    print("\nRunning validation checks...")
    issues, duplicate_summary = validate_dataframe(df)
    issues_df = issues_to_dataframe(issues)

    print_issue_section(issues_df, "error")
    print_issue_section(issues_df, "warning")
    print_duplicate_summary(duplicate_summary)

    blocking_error_count = int((issues_df["severity"] == "error").sum())

    issues_path = output_dir / DEFAULT_ISSUES_CSV
    issues_df.to_csv(issues_path, index=False, encoding="utf-8-sig")
    print(f"\nValidation issues saved to: {issues_path}")

    if args.strict and blocking_error_count > 0:
        print(
            f"\nStopped: {blocking_error_count} blocking validation error(s) found."
        )
        print("Fix the reported rows and run the script again.")
        sys.exit(1)

    print("\nBuilding final dataset...")
    final_df = build_final_dataset(df)

    
    output_csv = output_dir / DEFAULT_OUTPUT_CSV
    output_xlsx_1 = output_dir / DEFAULT_OUTPUT_XLSX_ANNOTATOR1
    output_xlsx_2 = output_dir / DEFAULT_OUTPUT_XLSX_ANNOTATOR2

    final_df.to_excel(output_xlsx_1, index=False)
    final_df.to_excel(output_xlsx_2, index=False)
    final_df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    # Add annotation-label dropdowns to both independent copies.
    add_annotation_dropdowns(output_xlsx_1)
    add_annotation_dropdowns(output_xlsx_2)

    final_df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    summary = build_summary(
        input_df=df,
        final_df=final_df,
        issues_df=issues_df,
        duplicate_summary=duplicate_summary,
    )

    summary_path = output_dir / DEFAULT_SUMMARY_JSON
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print("\nOUTPUT SUMMARY")
    print("-" * 80)
    for key, value in summary.items():
        if key not in {"repeated_post_ids", "validation_issue_counts"}:
            print(f"{key}: {value}")

    print("\nValidation issue counts:")
    for severity, count in summary["validation_issue_counts"].items():
        print(f"  {severity}: {count}")

    print("\nFiles written:")
    print(f"  Annotator 1: {output_xlsx_1}")
    print(f"  Annotator 2: {output_xlsx_2}")
    print(f"  CSV:        {output_csv}")
    print(f"  Issues:     {issues_path}")
    print(f"  Summary:    {summary_path}")

    if blocking_error_count > 0:
        print(
            "\nWARNING: The final files were created, but blocking validation "
            "errors were found. Review the issues report before annotation."
        )
        print(
            "For a fail-fast reproducible run, rerun with --strict after "
            "correcting the curated workbook."
        )
    else:
        print("\nCompleted with no blocking validation errors.")


if __name__ == "__main__":
    main()
