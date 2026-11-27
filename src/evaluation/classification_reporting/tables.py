"""
tables.py

Builds classification reporting tables from saved evaluation outputs.

This module uses the validated inputs loaded by:

    src.evaluation.classification_reporting.io

It creates two categories of tables:

1. Raw tables
   Complete machine-readable tables containing the available metrics.

2. Thesis tables
   Cleaned, ordered, rounded tables intended for inspection and possible
   inclusion in the thesis.

This module creates CSV files only.

LaTeX versions of the thesis tables will be generated separately by
latex.py, using the same DataFrames produced here.

Output structure
----------------

results/
└── classification/ 
    └── tables/
        ├── raw/
        │   ├── overall_metrics_all_datasets.csv
        │   ├── synthetic_overall_metrics.csv
        │   ├── synthetic_per_class_metrics.csv
        │   ├── generalisation_summary.csv
        │   ├── generalisation_per_class_metrics.csv
        │   └── dataset_distribution.csv
        │
        └── thesis/
            ├── dataset_distribution.csv
            ├── synthetic_results.csv
            ├── real_world_results.csv
            ├── generalisation_results.csv
            └── per_class_results_appendix.csv
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.classification.config import (
    LABELS,
    REAL_DATA_PATH,
    RESULTS_DIR,
    SYNTHETIC_GOLD_PATH,
    TASKS,
)

from src.evaluation.classification_reporting.io import (
    MODEL_DISPLAY_NAMES,
    MODEL_TYPES,
    load_generalisation_report,
    load_reporting_inputs,
    read_csv,
    require_columns,
)


# -----------------------------------------------------------------------------
# OUTPUT DIRECTORIES
# -----------------------------------------------------------------------------

TABLES_ROOT = (
    RESULTS_DIR
    / "classification" 
    / "tables"
)

RAW_TABLES_DIR = TABLES_ROOT / "raw"
THESIS_TABLES_DIR = TABLES_ROOT / "thesis"


# -----------------------------------------------------------------------------
# DISPLAY NAMES AND ORDERING
# -----------------------------------------------------------------------------

TASK_DISPLAY_NAMES = {
    "outcome_type": "Outcome type",
    "certainty": "Certainty",
    "temporal": "Temporal",
    "source": "Source",
}


DATASET_DISPLAY_NAMES = {
    "synthetic": "Synthetic gold",
    "real": "Real-world",
}


METRIC_DISPLAY_NAMES = {
    "macro_f1": "Macro F1",
    "weighted_f1": "Weighted F1",
    "accuracy": "Accuracy",
}


# The number of decimal places used in thesis-facing CSV files.
THESIS_DECIMAL_PLACES = 3


# -----------------------------------------------------------------------------
# GENERAL HELPERS
# -----------------------------------------------------------------------------

def create_output_directories(
    verbose: bool = True,
) -> None:
    """
    Create the raw and thesis table directories.
    """

    RAW_TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    THESIS_TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if verbose:
        print("\nTable output directories ready:")
        print(f"  Raw tables:    {RAW_TABLES_DIR}")
        print(f"  Thesis tables: {THESIS_TABLES_DIR}")


def task_display_name(task: str) -> str:
    """
    Return a human-readable classification-task name.

    Unknown task names are converted from snake_case as a fallback.
    """

    return TASK_DISPLAY_NAMES.get(
        task,
        task.replace("_", " ").capitalize(),
    )


def class_display_name(label: str) -> str:
    """
    Convert a class label into a readable display name.

    The original class value is retained in raw tables. This function is
    used only for thesis-facing display columns.
    """

    return str(label).replace(
        "_",
        " ",
    ).strip().capitalize()


def round_metric_columns(
    dataframe: pd.DataFrame,
    decimal_places: int = THESIS_DECIMAL_PLACES,
) -> pd.DataFrame:
    """
    Round floating-point metric columns for thesis-facing tables.

    Integer columns such as support and count are not changed.
    """

    dataframe = dataframe.copy()

    float_columns = dataframe.select_dtypes(
        include=["float", "float64", "float32"],
    ).columns

    dataframe[float_columns] = dataframe[
        float_columns
    ].round(decimal_places)

    return dataframe


def save_csv(
    dataframe: pd.DataFrame,
    output_path: Path,
    description: str,
    verbose: bool = True,
) -> None:
    """
    Save a DataFrame as a UTF-8 CSV file.

    UTF-8 with a byte-order mark is used because it works reliably in
    Excel while remaining readable by pandas and standard text editors.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    if verbose:
        print(
            f"  Saved {description}: "
            f"{output_path.name} "
            f"({len(dataframe)} rows)"
        )


def validate_task_values(
    dataframe: pd.DataFrame,
    source_description: str,
) -> None:
    """
    Check that a table contains only configured classification tasks.
    """

    if "task" not in dataframe.columns:
        raise ValueError(
            f"{source_description} does not contain a 'task' column."
        )

    observed_tasks = set(
        dataframe["task"].dropna().astype(str)
    )

    configured_tasks = set(TASKS)

    unexpected_tasks = (
        observed_tasks
        - configured_tasks
    )

    if unexpected_tasks:
        unexpected_text = ", ".join(
            sorted(unexpected_tasks)
        )

        raise ValueError(
            f"{source_description} contains unexpected tasks: "
            f"{unexpected_text}."
        )


# -----------------------------------------------------------------------------
# OVERALL METRICS
# -----------------------------------------------------------------------------

def build_synthetic_overall_metrics(
    synthetic_metrics: dict[
        str,
        dict[str, dict[str, float]],
    ],
) -> pd.DataFrame:
    """
    Flatten synthetic overall metrics for all models and tasks.

    Output columns
    --------------
    - model_type
    - model
    - dataset
    - task
    - macro_f1
    - weighted_f1
    - accuracy
    """

    print("\nBuilding synthetic overall-metrics table...")

    rows = []

    for model_type in MODEL_TYPES:
        if model_type not in synthetic_metrics:
            raise ValueError(
                f"Synthetic metrics are missing model: "
                f"{model_type!r}."
            )

        model_metrics = synthetic_metrics[
            model_type
        ]

        for task in TASKS:
            if task not in model_metrics:
                raise ValueError(
                    f"Synthetic metrics for {model_type!r} "
                    f"are missing task {task!r}."
                )

            task_metrics = model_metrics[task]

            rows.append(
                {
                    "model_type": model_type,
                    "model":
                        MODEL_DISPLAY_NAMES[model_type],
                    "dataset": "synthetic",
                    "task": task,
                    "macro_f1":
                        task_metrics["macro_f1"],
                    "weighted_f1":
                        task_metrics["weighted_f1"],
                    "accuracy":
                        task_metrics["accuracy"],
                }
            )

    dataframe = pd.DataFrame(rows)

    print(
        f"  Created {len(dataframe)} synthetic "
        "task-level metric rows."
    )

    return dataframe


def build_real_world_overall_metrics() -> pd.DataFrame:
    """
    Extract real-world overall metrics from generalisation JSON reports.

    The generalisation summary CSV contains only macro F1. The JSON
    report also contains weighted F1 and accuracy, so it is used here to
    create a complete real-world overall-metrics table.

    Output columns
    --------------
    - model_type
    - model
    - dataset
    - task
    - macro_f1
    - weighted_f1
    - accuracy
    """

    print("\nBuilding real-world overall-metrics table...")

    rows = []

    for model_type in MODEL_TYPES:
        report = load_generalisation_report(
            model_type=model_type,
            verbose=False,
        )

        real_results = report["real"]

        for task in TASKS:
            if task not in real_results:
                raise ValueError(
                    f"The real-world results for {model_type!r} "
                    f"are missing task {task!r}."
                )

            task_metrics = real_results[task]

            required_metrics = {
                "macro_f1",
                "weighted_f1",
                "accuracy",
            }

            missing_metrics = (
                required_metrics
                - set(task_metrics)
            )

            if missing_metrics:
                missing_text = ", ".join(
                    sorted(missing_metrics)
                )

                raise ValueError(
                    f"The real-world results for model "
                    f"{model_type!r}, task {task!r}, are "
                    f"missing: {missing_text}."
                )

            rows.append(
                {
                    "model_type": model_type,
                    "model":
                        MODEL_DISPLAY_NAMES[model_type],
                    "dataset": "real",
                    "task": task,
                    "macro_f1":
                        task_metrics["macro_f1"],
                    "weighted_f1":
                        task_metrics["weighted_f1"],
                    "accuracy":
                        task_metrics["accuracy"],
                }
            )

    dataframe = pd.DataFrame(rows)

    print(
        f"  Created {len(dataframe)} real-world "
        "task-level metric rows."
    )

    return dataframe


def build_overall_metrics_all_datasets(
    synthetic_overall: pd.DataFrame,
    real_overall: pd.DataFrame,
) -> pd.DataFrame:
    """
    Combine overall synthetic and real-world metrics.

    This is the most complete task-level summary table and is useful for
    later analysis, plotting, or creating alternative thesis tables.
    """

    print(
        "\nCombining synthetic and real-world "
        "overall metrics..."
    )

    combined = pd.concat(
        [
            synthetic_overall,
            real_overall,
        ],
        ignore_index=True,
    )

    dataset_order = pd.CategoricalDtype(
        categories=[
            "synthetic",
            "real",
        ],
        ordered=True,
    )

    model_order = pd.CategoricalDtype(
        categories=list(MODEL_TYPES),
        ordered=True,
    )

    task_order = pd.CategoricalDtype(
        categories=list(TASKS),
        ordered=True,
    )

    combined["dataset"] = combined[
        "dataset"
    ].astype(dataset_order)

    combined["model_type"] = combined[
        "model_type"
    ].astype(model_order)

    combined["task"] = combined[
        "task"
    ].astype(task_order)

    combined = combined.sort_values(
        [
            "dataset",
            "model_type",
            "task",
        ]
    ).reset_index(drop=True)

    # Convert category columns back to ordinary strings before saving.
    combined["dataset"] = combined[
        "dataset"
    ].astype(str)

    combined["model_type"] = combined[
        "model_type"
    ].astype(str)

    combined["task"] = combined[
        "task"
    ].astype(str)

    print(
        f"  Combined table contains "
        f"{len(combined)} rows."
    )

    return combined


# -----------------------------------------------------------------------------
# GENERALISATION SUMMARY
# -----------------------------------------------------------------------------

def build_generalisation_summary(
    generalisation_dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create a validated generalisation-summary table.

    In addition to retaining the saved delta_f1 value, this function
    calculates two explicitly named change measures:

    real_minus_synthetic
        Real-world macro F1 minus synthetic macro F1.

        Negative values mean that performance was lower on real data.

    performance_drop
        Synthetic macro F1 minus real-world macro F1.

        Positive values mean that performance dropped on real data.

    Explicit names avoid ambiguity about the direction of delta F1.
    """

    print("\nBuilding generalisation-summary table...")

    required_columns = {
        "model_type",
        "model",
        "task",
        "synthetic_macro_f1",
        "real_macro_f1",
        "delta_f1",
    }

    missing_columns = (
        required_columns
        - set(generalisation_dataframe.columns)
    )

    if missing_columns:
        missing_text = ", ".join(
            sorted(missing_columns)
        )

        raise ValueError(
            "The combined generalisation table is missing "
            f"columns: {missing_text}."
        )

    validate_task_values(
        generalisation_dataframe,
        "Combined generalisation table",
    )

    summary = generalisation_dataframe[
        [
            "model_type",
            "model",
            "task",
            "synthetic_macro_f1",
            "real_macro_f1",
            "delta_f1",
        ]
    ].copy()

    summary["real_minus_synthetic"] = (
        summary["real_macro_f1"]
        - summary["synthetic_macro_f1"]
    )

    summary["performance_drop"] = (
        summary["synthetic_macro_f1"]
        - summary["real_macro_f1"]
    )

    model_order = {
        model_type: index
        for index, model_type in enumerate(
            MODEL_TYPES
        )
    }

    task_order = {
        task: index
        for index, task in enumerate(
            TASKS
        )
    }

    summary["_model_order"] = summary[
        "model_type"
    ].map(model_order)

    summary["_task_order"] = summary[
        "task"
    ].map(task_order)

    summary = summary.sort_values(
        [
            "_model_order",
            "_task_order",
        ]
    ).drop(
        columns=[
            "_model_order",
            "_task_order",
        ]
    ).reset_index(drop=True)

    print(
        f"  Created {len(summary)} "
        "generalisation-summary rows."
    )

    return summary


# -----------------------------------------------------------------------------
# PER-CLASS METRICS
# -----------------------------------------------------------------------------

def build_synthetic_per_class_raw(
    synthetic_per_class: pd.DataFrame,
) -> pd.DataFrame:
    """
    Prepare the complete synthetic per-class metrics table.
    """

    print("\nPreparing synthetic per-class metrics...")

    required_columns = {
        "model_type",
        "model",
        "task",
        "class",
        "precision",
        "recall",
        "f1",
        "support",
    }

    missing_columns = (
        required_columns
        - set(synthetic_per_class.columns)
    )

    if missing_columns:
        missing_text = ", ".join(
            sorted(missing_columns)
        )

        raise ValueError(
            "Synthetic per-class metrics are missing "
            f"columns: {missing_text}."
        )

    dataframe = synthetic_per_class[
        [
            "model_type",
            "model",
            "task",
            "class",
            "precision",
            "recall",
            "f1",
            "support",
        ]
    ].copy()

    dataframe.insert(
        2,
        "dataset",
        "synthetic",
    )

    print(
        f"  Prepared {len(dataframe)} "
        "synthetic per-class rows."
    )

    return dataframe


def build_generalisation_per_class_raw(
    generalisation_per_class: pd.DataFrame,
) -> pd.DataFrame:
    """
    Prepare the complete synthetic-and-real per-class metrics table.
    """

    print(
        "\nPreparing generalisation per-class metrics..."
    )

    required_columns = {
        "model_type",
        "model",
        "split",
        "task",
        "class",
        "precision",
        "recall",
        "f1",
        "support",
    }

    missing_columns = (
        required_columns
        - set(generalisation_per_class.columns)
    )

    if missing_columns:
        missing_text = ", ".join(
            sorted(missing_columns)
        )

        raise ValueError(
            "Generalisation per-class metrics are missing "
            f"columns: {missing_text}."
        )

    dataframe = generalisation_per_class[
        [
            "model_type",
            "model",
            "split",
            "task",
            "class",
            "precision",
            "recall",
            "f1",
            "support",
        ]
    ].copy()

    dataframe = dataframe.rename(
        columns={
            "split": "dataset",
        }
    )

    valid_datasets = {
        "synthetic",
        "real",
    }

    observed_datasets = set(
        dataframe["dataset"]
        .dropna()
        .astype(str)
    )

    unexpected_datasets = (
        observed_datasets
        - valid_datasets
    )

    if unexpected_datasets:
        unexpected_text = ", ".join(
            sorted(unexpected_datasets)
        )

        raise ValueError(
            "Generalisation per-class metrics contain "
            f"unexpected datasets: {unexpected_text}."
        )

    print(
        f"  Prepared {len(dataframe)} combined "
        "per-class rows."
    )

    return dataframe


# -----------------------------------------------------------------------------
# DATASET DISTRIBUTION
# -----------------------------------------------------------------------------

def load_labeled_dataset(
    path: Path,
    dataset_name: str,
) -> pd.DataFrame:
    """
    Load and validate a labeled dataset for distribution reporting.

    Only the task-label columns are needed. input_text is not required
    for distribution tables.
    """

    print(
        f"  Loading {dataset_name} dataset: {path}"
    )

    dataframe = read_csv(
        path,
        description=(
            f"{dataset_name} labeled dataset"
        ),
    )

    require_columns(
        dataframe=dataframe,
        required_columns=set(TASKS),
        source_path=path,
    )

    print(
        f"    Loaded {len(dataframe)} rows."
    )

    return dataframe


def build_dataset_distribution() -> pd.DataFrame:
    """
    Build label counts and percentages for synthetic and real datasets.

    One row is produced for every configured label, including labels
    with a count of zero.

    Output columns
    --------------
    - dataset
    - task
    - class
    - count
    - percentage
    - task_total
    """

    print("\nBuilding dataset-distribution table...")

    datasets = {
        "synthetic": load_labeled_dataset(
            SYNTHETIC_GOLD_PATH,
            "synthetic gold",
        ),
        "real": load_labeled_dataset(
            REAL_DATA_PATH,
            "real-world",
        ),
    }

    rows = []

    for dataset_name, dataframe in datasets.items():
        print(
            f"\n  Counting labels for "
            f"{DATASET_DISPLAY_NAMES[dataset_name]}..."
        )

        for task in TASKS:
            expected_labels = list(
                LABELS[task]
            )

            task_series = dataframe[
                task
            ].dropna()

            observed_labels = set(
                task_series.astype(str)
            )

            unexpected_labels = (
                observed_labels
                - set(expected_labels)
            )

            if unexpected_labels:
                unexpected_text = ", ".join(
                    sorted(unexpected_labels)
                )

                raise ValueError(
                    f"Dataset {dataset_name!r}, task "
                    f"{task!r}, contains labels that are "
                    f"not configured in LABELS: "
                    f"{unexpected_text}."
                )

            counts = task_series.value_counts()

            task_total = int(
                task_series.shape[0]
            )

            for label in expected_labels:
                count = int(
                    counts.get(label, 0)
                )

                percentage = (
                    count / task_total * 100
                    if task_total > 0
                    else 0.0
                )

                rows.append(
                    {
                        "dataset": dataset_name,
                        "task": task,
                        "class": label,
                        "count": count,
                        "percentage": percentage,
                        "task_total": task_total,
                    }
                )

            print(
                f"    {task}: "
                f"{task_total} labeled instances"
            )

    distribution = pd.DataFrame(rows)

    print(
        f"\n  Created {len(distribution)} "
        "dataset-distribution rows."
    )

    return distribution


# -----------------------------------------------------------------------------
# THESIS-FACING TABLES
# -----------------------------------------------------------------------------

def build_thesis_dataset_distribution(
    distribution: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create a readable dataset-distribution table.
    """

    thesis_table = distribution.copy()

    thesis_table["Dataset"] = thesis_table[
        "dataset"
    ].map(DATASET_DISPLAY_NAMES)

    thesis_table["Task"] = thesis_table[
        "task"
    ].map(task_display_name)

    thesis_table["Class"] = thesis_table[
        "class"
    ].map(class_display_name)

    thesis_table = thesis_table.rename(
        columns={
            "count": "Count",
            "percentage": "Percentage",
            "task_total": "Task total",
        }
    )

    thesis_table = thesis_table[
        [
            "Dataset",
            "Task",
            "Class",
            "Count",
            "Percentage",
            "Task total",
        ]
    ]

    return round_metric_columns(
        thesis_table,
    )


def build_thesis_synthetic_results(
    synthetic_overall: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create the primary synthetic gold-standard results table.
    """

    thesis_table = synthetic_overall.copy()

    thesis_table["Task"] = thesis_table[
        "task"
    ].map(task_display_name)

    thesis_table = thesis_table.rename(
        columns={
            "model": "Model",
            "macro_f1": "Macro F1",
            "weighted_f1": "Weighted F1",
            "accuracy": "Accuracy",
        }
    )

    thesis_table = thesis_table[
        [
            "Model",
            "Task",
            "Macro F1",
            "Weighted F1",
            "Accuracy",
        ]
    ]

    return round_metric_columns(
        thesis_table,
    )


def build_thesis_real_world_results(
    real_overall: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create the primary real-world results table.
    """

    thesis_table = real_overall.copy()

    thesis_table["Task"] = thesis_table[
        "task"
    ].map(task_display_name)

    thesis_table = thesis_table.rename(
        columns={
            "model": "Model",
            "macro_f1": "Macro F1",
            "weighted_f1": "Weighted F1",
            "accuracy": "Accuracy",
        }
    )

    thesis_table = thesis_table[
        [
            "Model",
            "Task",
            "Macro F1",
            "Weighted F1",
            "Accuracy",
        ]
    ]

    return round_metric_columns(
        thesis_table,
    )


def build_thesis_generalisation_results(
    generalisation_summary: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create the central synthetic-versus-real generalisation table.

    The performance-drop column is explicitly defined as:

        synthetic macro F1 minus real-world macro F1

    Positive values therefore indicate worse performance on real data.
    """

    thesis_table = generalisation_summary.copy()

    thesis_table["Task"] = thesis_table[
        "task"
    ].map(task_display_name)

    thesis_table = thesis_table.rename(
        columns={
            "model": "Model",
            "synthetic_macro_f1":
                "Synthetic Macro F1",
            "real_macro_f1":
                "Real-world Macro F1",
            "performance_drop":
                "Performance Drop",
        }
    )

    thesis_table = thesis_table[
        [
            "Model",
            "Task",
            "Synthetic Macro F1",
            "Real-world Macro F1",
            "Performance Drop",
        ]
    ]

    return round_metric_columns(
        thesis_table,
    )


def build_thesis_per_class_appendix(
    generalisation_per_class: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create a complete per-class appendix table.

    This can become quite large, so it is generally better suited to an
    appendix than the main results chapter.
    """

    thesis_table = generalisation_per_class.copy()

    thesis_table["Dataset"] = thesis_table[
        "dataset"
    ].map(DATASET_DISPLAY_NAMES)

    thesis_table["Task"] = thesis_table[
        "task"
    ].map(task_display_name)

    thesis_table["Class"] = thesis_table[
        "class"
    ].map(class_display_name)

    thesis_table = thesis_table.rename(
        columns={
            "model": "Model",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "support": "Support",
        }
    )

    thesis_table = thesis_table[
        [
            "Model",
            "Dataset",
            "Task",
            "Class",
            "Precision",
            "Recall",
            "F1",
            "Support",
        ]
    ]

    return round_metric_columns(
        thesis_table,
    )


# -----------------------------------------------------------------------------
# BUILD ALL TABLES
# -----------------------------------------------------------------------------

def build_all_tables(
    reporting_inputs: dict[str, Any],
    verbose: bool = True,
) -> dict[str, dict[str, pd.DataFrame]]:
    """
    Build every raw and thesis-facing classification table.

    Parameters
    ----------
    reporting_inputs:
        Dictionary returned by io.load_reporting_inputs().

    verbose:
        Print table-building progress.

    Returns
    -------
    dict
        Nested dictionary with two sections:

        {
            "raw": {
                "table_name": DataFrame,
                ...
            },
            "thesis": {
                "table_name": DataFrame,
                ...
            }
        }
    """

    if verbose:
        print("\n" + "=" * 60)
        print("BUILDING CLASSIFICATION TABLES")
        print("=" * 60)

    required_input_keys = {
        "synthetic_metrics",
        "synthetic_per_class",
        "generalisation",
        "generalisation_per_class",
    }

    missing_input_keys = (
        required_input_keys
        - set(reporting_inputs)
    )

    if missing_input_keys:
        missing_text = ", ".join(
            sorted(missing_input_keys)
        )

        raise ValueError(
            "Reporting inputs are missing required "
            f"sections: {missing_text}."
        )

    synthetic_overall = (
        build_synthetic_overall_metrics(
            reporting_inputs[
                "synthetic_metrics"
            ]
        )
    )

    real_overall = (
        build_real_world_overall_metrics()
    )

    overall_all_datasets = (
        build_overall_metrics_all_datasets(
            synthetic_overall=synthetic_overall,
            real_overall=real_overall,
        )
    )

    synthetic_per_class = (
        build_synthetic_per_class_raw(
            reporting_inputs[
                "synthetic_per_class"
            ]
        )
    )

    generalisation_summary = (
        build_generalisation_summary(
            reporting_inputs[
                "generalisation"
            ]
        )
    )

    generalisation_per_class = (
        build_generalisation_per_class_raw(
            reporting_inputs[
                "generalisation_per_class"
            ]
        )
    )

    dataset_distribution = (
        build_dataset_distribution()
    )

    raw_tables = {
        "overall_metrics_all_datasets":
            overall_all_datasets,

        "synthetic_overall_metrics":
            synthetic_overall,

        "synthetic_per_class_metrics":
            synthetic_per_class,

        "generalisation_summary":
            generalisation_summary,

        "generalisation_per_class_metrics":
            generalisation_per_class,

        "dataset_distribution":
            dataset_distribution,
    }

    thesis_tables = {
        "dataset_distribution":
            build_thesis_dataset_distribution(
                dataset_distribution
            ),

        "synthetic_results":
            build_thesis_synthetic_results(
                synthetic_overall
            ),

        "real_world_results":
            build_thesis_real_world_results(
                real_overall
            ),

        "generalisation_results":
            build_thesis_generalisation_results(
                generalisation_summary
            ),

        "per_class_results_appendix":
            build_thesis_per_class_appendix(
                generalisation_per_class
            ),
    }

    if verbose:
        print("\nTable construction complete.")
        print(
            f"  Raw tables: "
            f"{len(raw_tables)}"
        )
        print(
            f"  Thesis tables: "
            f"{len(thesis_tables)}"
        )

    return {
        "raw": raw_tables,
        "thesis": thesis_tables,
    }


# -----------------------------------------------------------------------------
# SAVE ALL TABLES
# -----------------------------------------------------------------------------

def save_all_tables(
    tables: dict[str, dict[str, pd.DataFrame]],
    verbose: bool = True,
) -> None:
    """
    Save all raw and thesis-facing tables as CSV files.
    """

    if verbose:
        print("\n" + "=" * 60)
        print("SAVING CLASSIFICATION TABLES")
        print("=" * 60)

    create_output_directories(
        verbose=verbose,
    )

    if "raw" not in tables:
        raise ValueError(
            "The table dictionary does not contain "
            "a 'raw' section."
        )

    if "thesis" not in tables:
        raise ValueError(
            "The table dictionary does not contain "
            "a 'thesis' section."
        )

    print("\nSaving raw tables...")

    for table_name, dataframe in tables[
        "raw"
    ].items():
        save_csv(
            dataframe=dataframe,
            output_path=(
                RAW_TABLES_DIR
                / f"{table_name}.csv"
            ),
            description=f"raw table '{table_name}'",
            verbose=verbose,
        )

    print("\nSaving thesis-facing tables...")

    for table_name, dataframe in tables[
        "thesis"
    ].items():
        save_csv(
            dataframe=dataframe,
            output_path=(
                THESIS_TABLES_DIR
                / f"{table_name}.csv"
            ),
            description=(
                f"thesis table '{table_name}'"
            ),
            verbose=verbose,
        )

    if verbose:
        print("\nAll CSV tables saved successfully.")


# -----------------------------------------------------------------------------
# MAIN PUBLIC FUNCTION
# -----------------------------------------------------------------------------

def generate_tables(
    reporting_inputs: dict[str, Any] | None = None,
    verbose: bool = True,
) -> dict[str, dict[str, pd.DataFrame]]:
    """
    Build and save all classification CSV tables.

    This is the function that generate_reporting_outputs.py will call.

    Parameters
    ----------
    reporting_inputs:
        Previously loaded inputs from io.load_reporting_inputs().

        When None, this function loads the required inputs itself.
        Confusion matrices are skipped because table generation does not
        need them.

    verbose:
        Print progress information.

    Returns
    -------
    dict
        All raw and thesis DataFrames.
    """

    if verbose:
        print("\nStarting classification table generation...")

    if reporting_inputs is None:
        if verbose:
            print(
                "No reporting inputs were provided. "
                "Loading table inputs now..."
            )

        reporting_inputs = load_reporting_inputs(
            include_confusion_matrices=False,
            verbose=verbose,
        )

    tables = build_all_tables(
        reporting_inputs=reporting_inputs,
        verbose=verbose,
    )

    save_all_tables(
        tables=tables,
        verbose=verbose,
    )

    if verbose:
        print("\n" + "=" * 60)
        print("CLASSIFICATION TABLE GENERATION COMPLETE")
        print("=" * 60)
        print(f"Raw CSV tables:    {RAW_TABLES_DIR}")
        print(f"Thesis CSV tables: {THESIS_TABLES_DIR}")

    return tables


# -----------------------------------------------------------------------------
# STANDALONE EXECUTION
# -----------------------------------------------------------------------------

def main() -> None:
    """
    Run table generation as a standalone development check.

    Eventually, the complete reporting pipeline will call
    generate_tables() automatically. This standalone entry point is
    useful for verifying the table stage before figures and LaTeX are
    added.
    """

    print(
        "\nRunning standalone classification "
        "table generation...\n"
    )

    tables = generate_tables(
        reporting_inputs=None,
        verbose=True,
    )

    print("\nGenerated raw tables:")

    for table_name, dataframe in tables[
        "raw"
    ].items():
        print(
            f"  - {table_name}: "
            f"{len(dataframe)} rows, "
            f"{len(dataframe.columns)} columns"
        )

    print("\nGenerated thesis tables:")

    for table_name, dataframe in tables[
        "thesis"
    ].items():
        print(
            f"  - {table_name}: "
            f"{len(dataframe)} rows, "
            f"{len(dataframe.columns)} columns"
        )

    print(
        "\nStandalone table generation "
        "completed successfully."
    )


if __name__ == "__main__":
    main()