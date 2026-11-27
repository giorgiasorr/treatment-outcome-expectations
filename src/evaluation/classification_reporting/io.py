"""
io.py

Input/output utilities for classification reporting.

This module loads and validates the raw outputs produced by:

1. evaluate_synthetic.py
2. evaluate_generalization.py

It does not:
- train models;
- generate predictions;
- calculate new evaluation metrics;
- create thesis tables;
- create figures;
- create LaTeX files.

Instead, it provides one consistent interface that the reporting modules
can use to access saved evaluation results.

Expected evaluation-output structure
------------------------------------

results/
└── evaluation/
    ├── logreg/
    │   ├── synthetic/
    │   │   ├── metrics.json
    │   │   ├── per_class_metrics.csv
    │   │   └── confusion_matrices/
    │   │       ├── outcome_type.csv
    │   │       ├── certainty.csv
    │   │       ├── temporal.csv
    │   │       └── source.csv
    │   │
    │   └── generalisation/
    │       ├── generalisation_table.csv
    │       ├── per_class_synthetic.csv
    │       ├── per_class_real.csv
    │       ├── generalisation_report.json
    │       └── confusion_matrices/
    │           ├── synthetic/
    │           └── real/
    │
    └── roberta/
        ├── synthetic/
        └── generalisation/

Notes
-----
The directory name "generalisation" is intentionally retained because
that is the spelling currently used by evaluate_generalization.py.

This can be renamed later, but the evaluation and reporting scripts must
use the same directory name.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.classification.config import (
    LABELS,
    RESULTS_DIR,
    TASKS,
)


# -----------------------------------------------------------------------------
# REPORTING CONSTANTS
# -----------------------------------------------------------------------------

# Internal model identifiers used in directory names.
MODEL_TYPES = (
    "logreg",
    "roberta",
)


# Human-readable names used in tables and figures.
MODEL_DISPLAY_NAMES = {
    "logreg": "Logistic Regression",
    "roberta": "RoBERTa",
}


# Names currently used by the evaluation scripts.
SYNTHETIC_DIRECTORY_NAME = "synthetic"
GENERALISATION_DIRECTORY_NAME = "generalisation"


# -----------------------------------------------------------------------------
# PATH HELPERS
# -----------------------------------------------------------------------------

def evaluation_root() -> Path:
    """
    Return the root directory containing classification evaluation outputs.

    Returns
    -------
    pathlib.Path
        Path to results/evaluation.
    """

    return RESULTS_DIR / "evaluation"


def model_evaluation_dir(model_type: str) -> Path:
    """
    Return the evaluation directory for one model.

    Parameters
    ----------
    model_type:
        Internal model identifier. Must be either "logreg" or "roberta".

    Returns
    -------
    pathlib.Path
        Path to the model's evaluation directory.

    Example
    -------
    results/evaluation/logreg
    """

    validate_model_type(model_type)

    return evaluation_root() / model_type


def synthetic_result_dir(model_type: str) -> Path:
    """
    Return the synthetic-evaluation directory for one model.

    Example
    -------
    results/evaluation/roberta/synthetic
    """

    return (
        model_evaluation_dir(model_type)
        / SYNTHETIC_DIRECTORY_NAME
    )


def generalisation_result_dir(model_type: str) -> Path:
    """
    Return the generalisation-evaluation directory for one model.

    Example
    -------
    results/evaluation/roberta/generalisation
    """

    return (
        model_evaluation_dir(model_type)
        / GENERALISATION_DIRECTORY_NAME
    )


# -----------------------------------------------------------------------------
# GENERAL VALIDATION HELPERS
# -----------------------------------------------------------------------------

def validate_model_type(model_type: str) -> None:
    """
    Validate a model identifier.

    Parameters
    ----------
    model_type:
        Model identifier to validate.

    Raises
    ------
    ValueError
        If the model type is unsupported.
    """

    if model_type not in MODEL_TYPES:
        valid_values = ", ".join(MODEL_TYPES)

        raise ValueError(
            f"Unsupported model_type: {model_type!r}. "
            f"Expected one of: {valid_values}."
        )


def require_file(path: Path, description: str | None = None) -> None:
    """
    Check that a required file exists.

    Parameters
    ----------
    path:
        File that must exist.

    description:
        Optional human-readable description of the file.

    Raises
    ------
    FileNotFoundError
        If the required file does not exist.
    """

    if path.is_file():
        return

    file_description = (
        description
        if description is not None
        else "evaluation output"
    )

    raise FileNotFoundError(
        "\nRequired file not found.\n"
        f"Description: {file_description}\n"
        f"Expected path: {path}\n\n"
        "Run the corresponding evaluation script before generating "
        "the reporting outputs."
    )


def require_directory(
    path: Path,
    description: str | None = None,
) -> None:
    """
    Check that a required directory exists.

    Parameters
    ----------
    path:
        Directory that must exist.

    description:
        Optional human-readable description.

    Raises
    ------
    FileNotFoundError
        If the directory does not exist.
    """

    if path.is_dir():
        return

    directory_description = (
        description
        if description is not None
        else "evaluation directory"
    )

    raise FileNotFoundError(
        "\nRequired directory not found.\n"
        f"Description: {directory_description}\n"
        f"Expected path: {path}\n\n"
        "Run the corresponding evaluation script before generating "
        "the reporting outputs."
    )


def require_columns(
    dataframe: pd.DataFrame,
    required_columns: set[str],
    source_path: Path,
) -> None:
    """
    Check that a DataFrame contains all expected columns.

    Parameters
    ----------
    dataframe:
        DataFrame to validate.

    required_columns:
        Column names that must be present.

    source_path:
        File from which the DataFrame was loaded.

    Raises
    ------
    ValueError
        If one or more required columns are missing.
    """

    missing_columns = (
        required_columns
        - set(dataframe.columns)
    )

    if not missing_columns:
        return

    missing_text = ", ".join(
        sorted(missing_columns)
    )

    available_text = ", ".join(
        str(column)
        for column in dataframe.columns
    )

    raise ValueError(
        "\nA reporting input file has an unexpected schema.\n"
        f"File: {source_path}\n"
        f"Missing columns: {missing_text}\n"
        f"Available columns: {available_text}"
    )


# -----------------------------------------------------------------------------
# BASIC FILE READERS
# -----------------------------------------------------------------------------

def read_json(
    path: Path,
    description: str | None = None,
) -> dict[str, Any]:
    """
    Read a JSON file after checking that it exists.

    UTF-8 is used explicitly so that labels and text containing
    apostrophes or other non-ASCII characters are read correctly.
    """

    require_file(
        path,
        description=description,
    )

    try:
        with open(
            path,
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in file: {path}"
        ) from error

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected a JSON object in {path}, "
            f"but found {type(data).__name__}."
        )

    return data


def read_csv(
    path: Path,
    description: str | None = None,
) -> pd.DataFrame:
    """
    Read a CSV file after checking that it exists.

    The utf-8-sig encoding is compatible with ordinary UTF-8 files and
    files that contain a UTF-8 byte-order mark. It also helps avoid
    display issues when CSV files have been opened and saved in Excel.
    """

    require_file(
        path,
        description=description,
    )

    try:
        dataframe = pd.read_csv(
            path,
            encoding="utf-8-sig",
        )

    except pd.errors.EmptyDataError as error:
        raise ValueError(
            f"The CSV file is empty: {path}"
        ) from error

    except UnicodeDecodeError as error:
        raise ValueError(
            f"Could not decode CSV file as UTF-8: {path}"
        ) from error

    return dataframe


# -----------------------------------------------------------------------------
# SYNTHETIC METRICS
# -----------------------------------------------------------------------------

def load_synthetic_metrics(
    model_type: str,
    verbose: bool = True,
) -> dict[str, dict[str, float]]:
    """
    Load overall synthetic evaluation metrics for one model.

    Expected file
    -------------
    results/evaluation/<model_type>/synthetic/metrics.json

    Expected JSON structure
    -----------------------
    {
        "outcome_type": {
            "macro_f1": ...,
            "weighted_f1": ...,
            "accuracy": ...
        },
        ...
    }

    Parameters
    ----------
    model_type:
        "logreg" or "roberta".

    verbose:
        Print progress information when True.

    Returns
    -------
    dict
        Metrics grouped by classification task.
    """

    validate_model_type(model_type)

    path = (
        synthetic_result_dir(model_type)
        / "metrics.json"
    )

    if verbose:
        print(
            f"  Loading synthetic metrics for "
            f"{MODEL_DISPLAY_NAMES[model_type]}..."
        )

    metrics = read_json(
        path,
        description=(
            f"{model_type} synthetic metrics"
        ),
    )

    required_metric_names = {
        "macro_f1",
        "weighted_f1",
        "accuracy",
    }

    for task in TASKS:
        if task not in metrics:
            raise ValueError(
                f"Task {task!r} is missing from {path}."
            )

        task_metrics = metrics[task]

        if not isinstance(task_metrics, dict):
            raise ValueError(
                f"Metrics for task {task!r} in {path} "
                "must be stored as a JSON object."
            )

        missing_metrics = (
            required_metric_names
            - set(task_metrics)
        )

        if missing_metrics:
            missing_text = ", ".join(
                sorted(missing_metrics)
            )

            raise ValueError(
                f"Task {task!r} in {path} is missing "
                f"the following metrics: {missing_text}."
            )

    if verbose:
        print(
            f"    Loaded metrics for {len(TASKS)} tasks."
        )

    return metrics


def load_synthetic_per_class(
    model_type: str,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load synthetic per-class metrics for one model.

    Expected file
    -------------
    results/evaluation/<model_type>/synthetic/
    per_class_metrics.csv

    The file is expected to contain at least:
    - task
    - class
    - precision
    - recall
    - f1
    - support

    Returns
    -------
    pandas.DataFrame
        Per-class metrics with model-identification columns added.
    """

    validate_model_type(model_type)

    path = (
        synthetic_result_dir(model_type)
        / "per_class_metrics.csv"
    )

    if verbose:
        print(
            f"  Loading synthetic per-class metrics for "
            f"{MODEL_DISPLAY_NAMES[model_type]}..."
        )

    dataframe = read_csv(
        path,
        description=(
            f"{model_type} synthetic per-class metrics"
        ),
    )

    required_columns = {
        "task",
        "class",
        "precision",
        "recall",
        "f1",
        "support",
    }

    require_columns(
        dataframe,
        required_columns,
        path,
    )

    dataframe = dataframe.copy()

    dataframe.insert(
        0,
        "model",
        MODEL_DISPLAY_NAMES[model_type],
    )

    dataframe.insert(
        0,
        "model_type",
        model_type,
    )

    if verbose:
        print(
            f"    Loaded {len(dataframe)} per-class rows."
        )

    return dataframe


# -----------------------------------------------------------------------------
# GENERALISATION RESULTS
# -----------------------------------------------------------------------------

def load_generalisation_table(
    model_type: str,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load the synthetic-versus-real summary table for one model.

    Expected file
    -------------
    results/evaluation/<model_type>/generalisation/
    generalisation_table.csv

    Expected columns
    ----------------
    - task
    - synthetic_macro_f1
    - real_macro_f1
    - delta_f1

    Returns
    -------
    pandas.DataFrame
        Generalisation summary with model columns added.
    """

    validate_model_type(model_type)

    path = (
        generalisation_result_dir(model_type)
        / "generalisation_table.csv"
    )

    if verbose:
        print(
            f"  Loading generalisation summary for "
            f"{MODEL_DISPLAY_NAMES[model_type]}..."
        )

    dataframe = read_csv(
        path,
        description=(
            f"{model_type} generalisation table"
        ),
    )

    required_columns = {
        "task",
        "synthetic_macro_f1",
        "real_macro_f1",
        "delta_f1",
    }

    require_columns(
        dataframe,
        required_columns,
        path,
    )

    dataframe = dataframe.copy()

    dataframe.insert(
        0,
        "model",
        MODEL_DISPLAY_NAMES[model_type],
    )

    dataframe.insert(
        0,
        "model_type",
        model_type,
    )

    if verbose:
        print(
            f"    Loaded {len(dataframe)} task-level rows."
        )

    return dataframe


def load_generalisation_per_class(
    model_type: str,
    split_name: str,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load per-class generalisation metrics for one split.

    Parameters
    ----------
    model_type:
        "logreg" or "roberta".

    split_name:
        Either "synthetic" or "real".

    verbose:
        Print progress information when True.

    Expected files
    --------------
    per_class_synthetic.csv
    per_class_real.csv

    Returns
    -------
    pandas.DataFrame
        Per-class metrics with model and split columns.
    """

    validate_model_type(model_type)

    valid_splits = {
        "synthetic",
        "real",
    }

    if split_name not in valid_splits:
        raise ValueError(
            f"Unsupported split_name: {split_name!r}. "
            "Expected 'synthetic' or 'real'."
        )

    filename = f"per_class_{split_name}.csv"

    path = (
        generalisation_result_dir(model_type)
        / filename
    )

    if verbose:
        print(
            f"  Loading {split_name} per-class metrics for "
            f"{MODEL_DISPLAY_NAMES[model_type]}..."
        )

    dataframe = read_csv(
        path,
        description=(
            f"{model_type} {split_name} "
            "generalisation per-class metrics"
        ),
    )

    required_columns = {
        "task",
        "split",
        "class",
        "precision",
        "recall",
        "f1",
        "support",
    }

    require_columns(
        dataframe,
        required_columns,
        path,
    )

    dataframe = dataframe.copy()

    # Enforce one clear value even if the file contains an inconsistent
    # or incorrectly capitalized split name.
    dataframe["split"] = split_name

    dataframe.insert(
        0,
        "model",
        MODEL_DISPLAY_NAMES[model_type],
    )

    dataframe.insert(
        0,
        "model_type",
        model_type,
    )

    if verbose:
        print(
            f"    Loaded {len(dataframe)} per-class rows."
        )

    return dataframe


def load_generalisation_report(
    model_type: str,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Load the complete JSON generalisation report for one model.

    Expected file
    -------------
    results/evaluation/<model_type>/generalisation/
    generalisation_report.json

    This report contains:
    - synthetic overall metrics;
    - real-world overall metrics;
    - generalisation-summary records.
    """

    validate_model_type(model_type)

    path = (
        generalisation_result_dir(model_type)
        / "generalisation_report.json"
    )

    if verbose:
        print(
            f"  Loading generalisation JSON report for "
            f"{MODEL_DISPLAY_NAMES[model_type]}..."
        )

    report = read_json(
        path,
        description=(
            f"{model_type} generalisation JSON report"
        ),
    )

    required_sections = {
        "synthetic",
        "real",
        "generalisation",
    }

    missing_sections = (
        required_sections
        - set(report)
    )

    if missing_sections:
        missing_text = ", ".join(
            sorted(missing_sections)
        )

        raise ValueError(
            f"The report {path} is missing the following "
            f"sections: {missing_text}."
        )

    if verbose:
        print("    Generalisation JSON report loaded.")

    return report


# -----------------------------------------------------------------------------
# CONFUSION MATRICES
# -----------------------------------------------------------------------------

def _validate_confusion_matrix(
    matrix: np.ndarray,
    task: str,
    source_path: Path,
) -> None:
    """
    Validate the dimensions of a confusion matrix.

    Each task should have one row and one column for each label.
    """

    expected_size = len(LABELS[task])

    expected_shape = (
        expected_size,
        expected_size,
    )

    if matrix.shape != expected_shape:
        raise ValueError(
            "\nUnexpected confusion-matrix dimensions.\n"
            f"Task: {task}\n"
            f"File: {source_path}\n"
            f"Expected shape: {expected_shape}\n"
            f"Actual shape: {matrix.shape}"
        )


def load_synthetic_confusion_matrix(
    model_type: str,
    task: str,
    verbose: bool = True,
) -> np.ndarray:
    """
    Load one confusion matrix from the synthetic evaluation.

    Parameters
    ----------
    model_type:
        "logreg" or "roberta".

    task:
        One of the tasks defined in config.TASKS.

    Returns
    -------
    numpy.ndarray
        Square confusion matrix.
    """

    validate_model_type(model_type)

    if task not in TASKS:
        raise ValueError(
            f"Unknown task: {task!r}. "
            f"Expected one of: {', '.join(TASKS)}."
        )

    path = (
        synthetic_result_dir(model_type)
        / "confusion_matrices"
        / f"{task}.csv"
    )

    if verbose:
        print(
            f"  Loading synthetic confusion matrix: "
            f"{MODEL_DISPLAY_NAMES[model_type]} / {task}"
        )

    dataframe = read_csv(
        path,
        description=(
            f"{model_type} synthetic confusion matrix "
            f"for {task}"
        ),
    )

    matrix = dataframe.to_numpy()

    _validate_confusion_matrix(
        matrix,
        task,
        path,
    )

    return matrix


def load_generalisation_confusion_matrix(
    model_type: str,
    split_name: str,
    task: str,
    verbose: bool = True,
) -> np.ndarray:
    """
    Load one confusion matrix from the generalisation evaluation.

    Parameters
    ----------
    model_type:
        "logreg" or "roberta".

    split_name:
        "synthetic" or "real".

    task:
        Classification task name.

    Returns
    -------
    numpy.ndarray
        Square confusion matrix.
    """

    validate_model_type(model_type)

    valid_splits = {
        "synthetic",
        "real",
    }

    if split_name not in valid_splits:
        raise ValueError(
            f"Unsupported split_name: {split_name!r}. "
            "Expected 'synthetic' or 'real'."
        )

    if task not in TASKS:
        raise ValueError(
            f"Unknown task: {task!r}. "
            f"Expected one of: {', '.join(TASKS)}."
        )

    path = (
        generalisation_result_dir(model_type)
        / "confusion_matrices"
        / split_name
        / f"{task}.csv"
    )

    if verbose:
        print(
            f"  Loading {split_name} confusion matrix: "
            f"{MODEL_DISPLAY_NAMES[model_type]} / {task}"
        )

    dataframe = read_csv(
        path,
        description=(
            f"{model_type} {split_name} confusion matrix "
            f"for {task}"
        ),
    )

    matrix = dataframe.to_numpy()

    _validate_confusion_matrix(
        matrix,
        task,
        path,
    )

    return matrix


def load_all_confusion_matrices(
    verbose: bool = True,
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """
    Load every confusion matrix required by the reporting pipeline.

    Returns
    -------
    dict
        Nested dictionary with this structure:

        {
            "logreg": {
                "synthetic": {
                    "outcome_type": np.ndarray,
                    ...
                },
                "real": {
                    "outcome_type": np.ndarray,
                    ...
                }
            },
            "roberta": {
                ...
            }
        }

    Notes
    -----
    The synthetic matrices are loaded from evaluate_synthetic.py.

    The real matrices are loaded from evaluate_generalization.py.

    We do not load the duplicate synthetic matrices from the
    generalisation directory because they represent the same dataset.
    """

    if verbose:
        print("\nLoading all confusion matrices...")

    all_matrices: dict[
        str,
        dict[str, dict[str, np.ndarray]],
    ] = {}

    for model_type in MODEL_TYPES:
        if verbose:
            print(
                f"\nModel: "
                f"{MODEL_DISPLAY_NAMES[model_type]}"
            )

        all_matrices[model_type] = {
            "synthetic": {},
            "real": {},
        }

        for task in TASKS:
            all_matrices[model_type]["synthetic"][task] = (
                load_synthetic_confusion_matrix(
                    model_type=model_type,
                    task=task,
                    verbose=verbose,
                )
            )

            all_matrices[model_type]["real"][task] = (
                load_generalisation_confusion_matrix(
                    model_type=model_type,
                    split_name="real",
                    task=task,
                    verbose=verbose,
                )
            )

    if verbose:
        number_of_matrices = (
            len(MODEL_TYPES)
            * 2
            * len(TASKS)
        )

        print(
            f"\nLoaded {number_of_matrices} "
            "confusion matrices."
        )

    return all_matrices


# -----------------------------------------------------------------------------
# COMBINED LOADERS
# -----------------------------------------------------------------------------

def load_all_synthetic_metrics(
    verbose: bool = True,
) -> dict[str, dict[str, dict[str, float]]]:
    """
    Load synthetic overall metrics for every supported model.

    Returns
    -------
    dict
        Metrics indexed by model type and then task.
    """

    if verbose:
        print("\nLoading synthetic overall metrics...")

    results = {}

    for model_type in MODEL_TYPES:
        results[model_type] = load_synthetic_metrics(
            model_type=model_type,
            verbose=verbose,
        )

    if verbose:
        print(
            "\nSynthetic overall metrics loaded "
            "successfully."
        )

    return results


def load_all_synthetic_per_class(
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load and combine synthetic per-class metrics for all models.
    """

    if verbose:
        print("\nLoading synthetic per-class metrics...")

    dataframes = []

    for model_type in MODEL_TYPES:
        dataframe = load_synthetic_per_class(
            model_type=model_type,
            verbose=verbose,
        )

        dataframes.append(dataframe)

    combined = pd.concat(
        dataframes,
        ignore_index=True,
    )

    if verbose:
        print(
            f"\nCombined synthetic per-class table: "
            f"{len(combined)} rows."
        )

    return combined


def load_all_generalisation_tables(
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load and combine generalisation summaries for all models.
    """

    if verbose:
        print("\nLoading generalisation summaries...")

    dataframes = []

    for model_type in MODEL_TYPES:
        dataframe = load_generalisation_table(
            model_type=model_type,
            verbose=verbose,
        )

        dataframes.append(dataframe)

    combined = pd.concat(
        dataframes,
        ignore_index=True,
    )

    if verbose:
        print(
            f"\nCombined generalisation table: "
            f"{len(combined)} rows."
        )

    return combined


def load_all_generalisation_per_class(
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load and combine synthetic and real per-class results for all models.

    Returns
    -------
    pandas.DataFrame
        Combined table containing:
        - both models;
        - both datasets;
        - all classification tasks;
        - all classes;
        - precision;
        - recall;
        - F1;
        - support.
    """

    if verbose:
        print(
            "\nLoading all generalisation "
            "per-class metrics..."
        )

    dataframes = []

    for model_type in MODEL_TYPES:
        for split_name in (
            "synthetic",
            "real",
        ):
            dataframe = load_generalisation_per_class(
                model_type=model_type,
                split_name=split_name,
                verbose=verbose,
            )

            dataframes.append(dataframe)

    combined = pd.concat(
        dataframes,
        ignore_index=True,
    )

    if verbose:
        print(
            f"\nCombined generalisation per-class table: "
            f"{len(combined)} rows."
        )

    return combined


def load_reporting_inputs(
    include_confusion_matrices: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Load all evaluation outputs required by the reporting pipeline.

    This is the main function that generate_reporting_outputs.py will
    eventually call.

    Parameters
    ----------
    include_confusion_matrices:
        Whether to load confusion matrices. Setting this to False can
        make table-only testing faster.

    verbose:
        Print progress information when True.

    Returns
    -------
    dict
        Dictionary containing all loaded reporting inputs.
    """

    if verbose:
        print("=" * 60)
        print("LOADING CLASSIFICATION REPORTING INPUTS")
        print("=" * 60)
        print(f"Evaluation root: {evaluation_root()}")
        print(
            "Models: "
            + ", ".join(
                MODEL_DISPLAY_NAMES[model]
                for model in MODEL_TYPES
            )
        )
        print(
            "Tasks: "
            + ", ".join(TASKS)
        )

    require_directory(
        evaluation_root(),
        description="classification evaluation root",
    )

    reporting_inputs: dict[str, Any] = {
        "synthetic_metrics":
            load_all_synthetic_metrics(
                verbose=verbose,
            ),

        "synthetic_per_class":
            load_all_synthetic_per_class(
                verbose=verbose,
            ),

        "generalisation":
            load_all_generalisation_tables(
                verbose=verbose,
            ),

        "generalisation_per_class":
            load_all_generalisation_per_class(
                verbose=verbose,
            ),
    }

    if include_confusion_matrices:
        reporting_inputs["confusion_matrices"] = (
            load_all_confusion_matrices(
                verbose=verbose,
            )
        )

    if verbose:
        print("\n" + "=" * 60)
        print("ALL REPORTING INPUTS LOADED SUCCESSFULLY")
        print("=" * 60)

        print(
            "Synthetic per-class rows: "
            f"{len(reporting_inputs['synthetic_per_class'])}"
        )

        print(
            "Generalisation summary rows: "
            f"{len(reporting_inputs['generalisation'])}"
        )

        print(
            "Generalisation per-class rows: "
            f"{len(reporting_inputs['generalisation_per_class'])}"
        )

        if include_confusion_matrices:
            print(
                "Confusion matrices: loaded"
            )
        else:
            print(
                "Confusion matrices: skipped"
            )

    return reporting_inputs


# -----------------------------------------------------------------------------
# STANDALONE CHECK
# -----------------------------------------------------------------------------

def main() -> None:
    """
    Run a standalone input-validation check.

    Normally, io.py will be imported by the main reporting script.
    However, running this module directly is useful while developing
    the reporting pipeline because it confirms that all expected
    evaluation outputs exist and have the expected structure.
    """

    print(
        "\nRunning classification-reporting "
        "input validation...\n"
    )

    reporting_inputs = load_reporting_inputs(
        include_confusion_matrices=True,
        verbose=True,
    )

    print("\nLoaded input keys:")

    for key in reporting_inputs:
        print(f"  - {key}")

    print(
        "\nInput validation completed successfully."
    )


if __name__ == "__main__":
    main()