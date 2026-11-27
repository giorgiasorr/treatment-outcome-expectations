"""
figures.py

Generate thesis-facing and exploratory classification figures.

This module creates figures from the evaluation outputs loaded by io.py
and the reporting DataFrames created by tables.py.

It does not:
- train models;
- generate predictions;
- recalculate evaluation metrics;
- generate CSV or LaTeX tables.

Each figure is saved in both:

- PNG format for convenient viewing;
- PDF format for high-quality inclusion in LaTeX.

Output structure
----------------

results/
└── classification/ 
    └── figures/
        ├── thesis/
        │   ├── synthetic_vs_real_macro_f1.png
        │   ├── synthetic_vs_real_macro_f1.pdf
        │   ├── generalisation_drop.png
        │   ├── generalisation_drop.pdf
        │   └── confusion_matrices/
        │       └── selected confusion matrices
        │
        └── exploratory/
            ├── per_class_f1/
            │   └── one figure per task
            │
            └── confusion_matrices/
                ├── synthetic/
                │   └── all model/task matrices
                └── real/
                    └── all model/task matrices

Notes
-----
The thesis directory contains a small set of figures that are likely to
be useful in the Results chapter.

The exploratory directory contains more detailed figures that can help
with interpretation and can later be moved into the thesis or appendix.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.classification.config import (
    LABELS,
    RESULTS_DIR,
    TASKS,
)

from src.evaluation.classification_reporting.io import (
    MODEL_DISPLAY_NAMES,
    MODEL_TYPES,
    load_reporting_inputs,
)

from src.evaluation.classification_reporting.tables import (
    DATASET_DISPLAY_NAMES,
    TASK_DISPLAY_NAMES,
    build_all_tables,
    class_display_name,
    task_display_name,
)


# -----------------------------------------------------------------------------
# OUTPUT DIRECTORIES
# -----------------------------------------------------------------------------

FIGURES_ROOT = (
    RESULTS_DIR
    / "classification" 
    / "figures"
)

THESIS_FIGURES_DIR = (
    FIGURES_ROOT
    / "thesis"
)

EXPLORATORY_FIGURES_DIR = (
    FIGURES_ROOT
    / "exploratory"
)

THESIS_CONFUSION_DIR = (
    THESIS_FIGURES_DIR
    / "confusion_matrices"
)

EXPLORATORY_PER_CLASS_DIR = (
    EXPLORATORY_FIGURES_DIR
    / "per_class_f1"
)

EXPLORATORY_CONFUSION_DIR = (
    EXPLORATORY_FIGURES_DIR
    / "confusion_matrices"
)


# -----------------------------------------------------------------------------
# FIGURE SETTINGS
# -----------------------------------------------------------------------------

# Resolution used for PNG files.
PNG_DPI = 300


# Default figure dimensions in inches.
STANDARD_FIGURE_SIZE = (
    11,
    6,
)

LARGE_FIGURE_SIZE = (
    13,
    7,
)

CONFUSION_FIGURE_SIZE = (
    8,
    7,
)


# Text size settings.
TITLE_FONT_SIZE = 14
AXIS_LABEL_FONT_SIZE = 12
TICK_FONT_SIZE = 10
ANNOTATION_FONT_SIZE = 9
LEGEND_FONT_SIZE = 10


# The number of decimal places displayed in annotations.
ANNOTATION_DECIMAL_PLACES = 3


# -----------------------------------------------------------------------------
# DISPLAY SETTINGS
# -----------------------------------------------------------------------------

DATASET_ORDER = (
    "synthetic",
    "real",
)


# These matrices are copied into the thesis-facing directory.
#
# The full set of matrices is still generated under exploratory/.
#
# This selection can be changed later without changing the evaluation
# pipeline. One useful default is to show the real-world matrices for
# both models, because these are directly relevant to generalisation.
THESIS_CONFUSION_DATASETS = (
    "real",
)


THESIS_CONFUSION_MODELS = MODEL_TYPES
THESIS_CONFUSION_TASKS = TASKS


# -----------------------------------------------------------------------------
# GENERAL HELPERS
# -----------------------------------------------------------------------------

def create_figure_directories(
    verbose: bool = True,
) -> None:
    """
    Create all output directories required for figure generation.
    """

    directories = [
        THESIS_FIGURES_DIR,
        THESIS_CONFUSION_DIR,
        EXPLORATORY_PER_CLASS_DIR,
        EXPLORATORY_CONFUSION_DIR / "synthetic",
        EXPLORATORY_CONFUSION_DIR / "real",
    ]

    for directory in directories:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    if verbose:
        print("\nFigure output directories ready:")
        print(
            f"  Thesis figures: "
            f"{THESIS_FIGURES_DIR}"
        )
        print(
            f"  Exploratory figures: "
            f"{EXPLORATORY_FIGURES_DIR}"
        )


def save_figure(
    figure: plt.Figure,
    output_directory: Path,
    filename: str,
    description: str,
    verbose: bool = True,
) -> None:
    """
    Save one Matplotlib figure as both PNG and PDF.

    Parameters
    ----------
    figure:
        Matplotlib figure to save.

    output_directory:
        Destination directory.

    filename:
        Filename without an extension.

    description:
        Human-readable description for progress output.

    verbose:
        Print saved paths when True.
    """

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    png_path = (
        output_directory
        / f"{filename}.png"
    )

    pdf_path = (
        output_directory
        / f"{filename}.pdf"
    )

    figure.savefig(
        png_path,
        dpi=PNG_DPI,
        bbox_inches="tight",
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    if verbose:
        print(f"  Saved {description}:")
        print(f"    PNG: {png_path}")
        print(f"    PDF: {pdf_path}")


def validate_required_columns(
    dataframe: pd.DataFrame,
    required_columns: set[str],
    description: str,
) -> None:
    """
    Validate that a DataFrame contains the columns required by a figure.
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

    raise ValueError(
        f"{description} is missing required columns: "
        f"{missing_text}."
    )


def display_dataset_name(
    dataset: str,
) -> str:
    """
    Return a readable dataset name.
    """

    return DATASET_DISPLAY_NAMES.get(
        dataset,
        dataset.replace("_", " ").capitalize(),
    )


def add_bar_annotations(
    axis: plt.Axes,
    bars,
    decimal_places: int = ANNOTATION_DECIMAL_PLACES,
) -> None:
    """
    Add numeric labels above or below bars.

    Positive values are placed above their bars. Negative values are
    placed below their bars.
    """

    for bar in bars:
        height = bar.get_height()

        if pd.isna(height):
            continue

        if height >= 0:
            vertical_alignment = "bottom"
            offset = 3
        else:
            vertical_alignment = "top"
            offset = -3

        axis.annotate(
            f"{height:.{decimal_places}f}",
            xy=(
                bar.get_x()
                + bar.get_width() / 2,
                height,
            ),
            xytext=(
                0,
                offset,
            ),
            textcoords="offset points",
            ha="center",
            va=vertical_alignment,
            fontsize=ANNOTATION_FONT_SIZE,
        )


def calculate_group_positions(
    number_of_groups: int,
    number_of_series: int,
    total_group_width: float = 0.8,
) -> tuple[np.ndarray, float]:
    """
    Calculate bar positions for a grouped bar chart.

    Returns
    -------
    tuple
        - x positions for group centres;
        - width of each individual bar.
    """

    if number_of_groups <= 0:
        raise ValueError(
            "number_of_groups must be greater than zero."
        )

    if number_of_series <= 0:
        raise ValueError(
            "number_of_series must be greater than zero."
        )

    x_positions = np.arange(
        number_of_groups
    )

    bar_width = (
        total_group_width
        / number_of_series
    )

    return (
        x_positions,
        bar_width,
    )


def grouped_bar_offset(
    series_index: int,
    number_of_series: int,
    bar_width: float,
) -> float:
    """
    Calculate the horizontal offset for one grouped-bar series.
    """

    centre = (
        number_of_series - 1
    ) / 2

    return (
        series_index - centre
    ) * bar_width


# -----------------------------------------------------------------------------
# THESIS FIGURE 1:
# SYNTHETIC VERSUS REAL MACRO F1
# -----------------------------------------------------------------------------

def create_synthetic_vs_real_macro_f1_figure(
    overall_metrics: pd.DataFrame,
    verbose: bool = True,
) -> plt.Figure:
    """
    Create a grouped bar chart comparing synthetic and real macro F1.

    Each task is represented on the horizontal axis. Separate bars show
    model and dataset combinations.

    This figure answers:

        How does each model perform on synthetic versus real data?

    Parameters
    ----------
    overall_metrics:
        Raw table named overall_metrics_all_datasets.

    Returns
    -------
    matplotlib.figure.Figure
        Completed figure.
    """

    if verbose:
        print(
            "\nCreating synthetic-versus-real "
            "macro-F1 figure..."
        )

    required_columns = {
        "model_type",
        "model",
        "dataset",
        "task",
        "macro_f1",
    }

    validate_required_columns(
        dataframe=overall_metrics,
        required_columns=required_columns,
        description="Overall metrics table",
    )

    plot_data = overall_metrics[
        [
            "model_type",
            "model",
            "dataset",
            "task",
            "macro_f1",
        ]
    ].copy()

    series = []

    for model_type in MODEL_TYPES:
        for dataset in DATASET_ORDER:
            series.append(
                (
                    model_type,
                    dataset,
                )
            )

    x_positions, bar_width = (
        calculate_group_positions(
            number_of_groups=len(TASKS),
            number_of_series=len(series),
        )
    )

    figure, axis = plt.subplots(
        figsize=LARGE_FIGURE_SIZE,
    )

    for series_index, (
        model_type,
        dataset,
    ) in enumerate(series):
        values = []

        for task in TASKS:
            matching_rows = plot_data[
                (
                    plot_data["model_type"]
                    == model_type
                )
                & (
                    plot_data["dataset"]
                    == dataset
                )
                & (
                    plot_data["task"]
                    == task
                )
            ]

            if len(matching_rows) != 1:
                raise ValueError(
                    "Expected exactly one macro-F1 value for "
                    f"model={model_type!r}, "
                    f"dataset={dataset!r}, "
                    f"task={task!r}; "
                    f"found {len(matching_rows)}."
                )

            values.append(
                float(
                    matching_rows[
                        "macro_f1"
                    ].iloc[0]
                )
            )

        offset = grouped_bar_offset(
            series_index=series_index,
            number_of_series=len(series),
            bar_width=bar_width,
        )

        label = (
            f"{MODEL_DISPLAY_NAMES[model_type]} — "
            f"{display_dataset_name(dataset)}"
        )

        bars = axis.bar(
            x_positions + offset,
            values,
            width=bar_width,
            label=label,
        )

        add_bar_annotations(
            axis,
            bars,
        )

    axis.set_title(
        "Macro F1 on Synthetic and Real-World Data",
        fontsize=TITLE_FONT_SIZE,
    )

    axis.set_xlabel(
        "Classification task",
        fontsize=AXIS_LABEL_FONT_SIZE,
    )

    axis.set_ylabel(
        "Macro F1",
        fontsize=AXIS_LABEL_FONT_SIZE,
    )

    axis.set_xticks(
        x_positions,
    )

    axis.set_xticklabels(
        [
            task_display_name(task)
            for task in TASKS
        ],
        fontsize=TICK_FONT_SIZE,
    )

    axis.tick_params(
        axis="y",
        labelsize=TICK_FONT_SIZE,
    )

    axis.set_ylim(
        0,
        1.12,
    )

    axis.legend(
        fontsize=LEGEND_FONT_SIZE,
        loc="upper center",
        bbox_to_anchor=(
            0.5,
            -0.13,
        ),
        ncol=2,
    )

    axis.grid(
        axis="y",
        alpha=0.25,
    )

    figure.tight_layout()

    if verbose:
        print("  Figure created.")

    return figure


# -----------------------------------------------------------------------------
# THESIS FIGURE 2:
# GENERALISATION DROP
# -----------------------------------------------------------------------------

def create_generalisation_drop_figure(
    generalisation_summary: pd.DataFrame,
    verbose: bool = True,
) -> plt.Figure:
    """
    Create a grouped bar chart showing performance drop by task.

    Performance drop is defined as:

        synthetic macro F1 - real-world macro F1

    Positive values indicate lower performance on real-world data.
    Negative values indicate higher performance on real-world data.
    """

    if verbose:
        print(
            "\nCreating generalisation-drop figure..."
        )

    required_columns = {
        "model_type",
        "model",
        "task",
        "performance_drop",
    }

    validate_required_columns(
        dataframe=generalisation_summary,
        required_columns=required_columns,
        description="Generalisation summary table",
    )

    x_positions, bar_width = (
        calculate_group_positions(
            number_of_groups=len(TASKS),
            number_of_series=len(MODEL_TYPES),
        )
    )

    figure, axis = plt.subplots(
        figsize=STANDARD_FIGURE_SIZE,
    )

    all_values: list[float] = []

    for model_index, model_type in enumerate(
        MODEL_TYPES
    ):
        values = []

        for task in TASKS:
            matching_rows = generalisation_summary[
                (
                    generalisation_summary[
                        "model_type"
                    ]
                    == model_type
                )
                & (
                    generalisation_summary[
                        "task"
                    ]
                    == task
                )
            ]

            if len(matching_rows) != 1:
                raise ValueError(
                    "Expected exactly one performance-drop "
                    f"value for model={model_type!r}, "
                    f"task={task!r}; "
                    f"found {len(matching_rows)}."
                )

            value = float(
                matching_rows[
                    "performance_drop"
                ].iloc[0]
            )

            values.append(value)
            all_values.append(value)

        offset = grouped_bar_offset(
            series_index=model_index,
            number_of_series=len(MODEL_TYPES),
            bar_width=bar_width,
        )

        bars = axis.bar(
            x_positions + offset,
            values,
            width=bar_width,
            label=MODEL_DISPLAY_NAMES[
                model_type
            ],
        )

        add_bar_annotations(
            axis,
            bars,
        )

    axis.axhline(
        y=0,
        linewidth=1,
    )

    axis.set_title(
        "Performance Change from Synthetic to Real-World Data",
        fontsize=TITLE_FONT_SIZE,
    )

    axis.set_xlabel(
        "Classification task",
        fontsize=AXIS_LABEL_FONT_SIZE,
    )

    axis.set_ylabel(
        "Performance drop in Macro F1",
        fontsize=AXIS_LABEL_FONT_SIZE,
    )

    axis.set_xticks(
        x_positions,
    )

    axis.set_xticklabels(
        [
            task_display_name(task)
            for task in TASKS
        ],
        fontsize=TICK_FONT_SIZE,
    )

    axis.tick_params(
        axis="y",
        labelsize=TICK_FONT_SIZE,
    )

    axis.legend(
        fontsize=LEGEND_FONT_SIZE,
    )

    axis.grid(
        axis="y",
        alpha=0.25,
    )

    if all_values:
        maximum_absolute_value = max(
            abs(value)
            for value in all_values
        )

        margin = max(
            maximum_absolute_value * 0.25,
            0.03,
        )

        axis.set_ylim(
            min(
                min(all_values) - margin,
                -0.02,
            ),
            max(
                max(all_values) + margin,
                0.02,
            ),
        )

    figure.tight_layout()

    if verbose:
        print("  Figure created.")

    return figure


# -----------------------------------------------------------------------------
# EXPLORATORY FIGURES:
# PER-CLASS F1
# -----------------------------------------------------------------------------

def create_per_class_f1_figure(
    per_class_metrics: pd.DataFrame,
    task: str,
    verbose: bool = True,
) -> plt.Figure:
    """
    Create a grouped per-class F1 chart for one task.

    The figure compares:
    - Logistic Regression on synthetic data;
    - Logistic Regression on real data;
    - RoBERTa on synthetic data;
    - RoBERTa on real data.

    Parameters
    ----------
    per_class_metrics:
        Raw generalisation_per_class_metrics table.

    task:
        Classification task to plot.

    Returns
    -------
    matplotlib.figure.Figure
        Completed figure.
    """

    if verbose:
        print(
            f"\nCreating per-class F1 figure for "
            f"{task_display_name(task)}..."
        )

    if task not in TASKS:
        raise ValueError(
            f"Unknown task: {task!r}."
        )

    required_columns = {
        "model_type",
        "dataset",
        "task",
        "class",
        "f1",
    }

    validate_required_columns(
        dataframe=per_class_metrics,
        required_columns=required_columns,
        description="Per-class metrics table",
    )

    task_data = per_class_metrics[
        per_class_metrics["task"] == task
    ].copy()

    class_order = list(
        LABELS[task]
    )

    series = []

    for model_type in MODEL_TYPES:
        for dataset in DATASET_ORDER:
            series.append(
                (
                    model_type,
                    dataset,
                )
            )

    x_positions, bar_width = (
        calculate_group_positions(
            number_of_groups=len(class_order),
            number_of_series=len(series),
        )
    )

    figure_width = max(
        11,
        len(class_order) * 2.0,
    )

    figure, axis = plt.subplots(
        figsize=(
            figure_width,
            6,
        ),
    )

    for series_index, (
        model_type,
        dataset,
    ) in enumerate(series):
        values = []

        for class_label in class_order:
            matching_rows = task_data[
                (
                    task_data["model_type"]
                    == model_type
                )
                & (
                    task_data["dataset"]
                    == dataset
                )
                & (
                    task_data["class"]
                    == class_label
                )
            ]

            if matching_rows.empty:
                values.append(
                    np.nan
                )
                continue

            if len(matching_rows) > 1:
                raise ValueError(
                    "Found multiple per-class F1 values for "
                    f"model={model_type!r}, "
                    f"dataset={dataset!r}, "
                    f"task={task!r}, "
                    f"class={class_label!r}."
                )

            values.append(
                float(
                    matching_rows[
                        "f1"
                    ].iloc[0]
                )
            )

        offset = grouped_bar_offset(
            series_index=series_index,
            number_of_series=len(series),
            bar_width=bar_width,
        )

        label = (
            f"{MODEL_DISPLAY_NAMES[model_type]} — "
            f"{display_dataset_name(dataset)}"
        )

        bars = axis.bar(
            x_positions + offset,
            values,
            width=bar_width,
            label=label,
        )

        add_bar_annotations(
            axis,
            bars,
        )

    axis.set_title(
        (
            f"Per-Class F1 for "
            f"{task_display_name(task)}"
        ),
        fontsize=TITLE_FONT_SIZE,
    )

    axis.set_xlabel(
        "Class",
        fontsize=AXIS_LABEL_FONT_SIZE,
    )

    axis.set_ylabel(
        "F1",
        fontsize=AXIS_LABEL_FONT_SIZE,
    )

    axis.set_xticks(
        x_positions,
    )

    axis.set_xticklabels(
        [
            class_display_name(label)
            for label in class_order
        ],
        rotation=25,
        ha="right",
        fontsize=TICK_FONT_SIZE,
    )

    axis.tick_params(
        axis="y",
        labelsize=TICK_FONT_SIZE,
    )

    axis.set_ylim(
        0,
        1.12,
    )

    axis.legend(
        fontsize=LEGEND_FONT_SIZE,
        loc="upper center",
        bbox_to_anchor=(
            0.5,
            -0.20,
        ),
        ncol=2,
    )

    axis.grid(
        axis="y",
        alpha=0.25,
    )

    figure.tight_layout()

    if verbose:
        print("  Figure created.")

    return figure


# -----------------------------------------------------------------------------
# CONFUSION-MATRIX FIGURES
# -----------------------------------------------------------------------------

def validate_confusion_matrix(
    matrix: np.ndarray,
    task: str,
) -> None:
    """
    Validate a confusion matrix before plotting.
    """

    if task not in TASKS:
        raise ValueError(
            f"Unknown task: {task!r}."
        )

    expected_size = len(
        LABELS[task]
    )

    expected_shape = (
        expected_size,
        expected_size,
    )

    if matrix.shape != expected_shape:
        raise ValueError(
            f"Unexpected confusion-matrix shape for "
            f"task {task!r}. "
            f"Expected {expected_shape}, "
            f"received {matrix.shape}."
        )


def create_confusion_matrix_figure(
    matrix: np.ndarray,
    model_type: str,
    dataset: str,
    task: str,
    normalize: bool = False,
    verbose: bool = True,
) -> plt.Figure:
    """
    Create one labeled confusion-matrix figure.

    Parameters
    ----------
    matrix:
        Raw confusion matrix.

    model_type:
        "logreg" or "roberta".

    dataset:
        "synthetic" or "real".

    task:
        Classification task name.

    normalize:
        When True, each row is converted to proportions.

        Raw counts are used by default because they preserve support
        information and are easier to verify against saved matrices.

    Returns
    -------
    matplotlib.figure.Figure
        Completed confusion-matrix figure.
    """

    if verbose:
        normalization_text = (
            "normalized"
            if normalize
            else "count"
        )

        print(
            f"\nCreating {normalization_text} confusion matrix: "
            f"{MODEL_DISPLAY_NAMES[model_type]} / "
            f"{display_dataset_name(dataset)} / "
            f"{task_display_name(task)}..."
        )

    validate_confusion_matrix(
        matrix=matrix,
        task=task,
    )

    display_matrix = matrix.astype(
        float
    )

    if normalize:
        row_totals = display_matrix.sum(
            axis=1,
            keepdims=True,
        )

        display_matrix = np.divide(
            display_matrix,
            row_totals,
            out=np.zeros_like(
                display_matrix,
                dtype=float,
            ),
            where=row_totals != 0,
        )

    class_labels = [
        class_display_name(label)
        for label in LABELS[task]
    ]

    figure, axis = plt.subplots(
        figsize=CONFUSION_FIGURE_SIZE,
    )

    image = axis.imshow(
        display_matrix,
        interpolation="nearest",
        aspect="auto",
    )

    colorbar = figure.colorbar(
        image,
        ax=axis,
    )

    colorbar_label = (
        "Proportion"
        if normalize
        else "Count"
    )

    colorbar.set_label(
        colorbar_label,
        fontsize=AXIS_LABEL_FONT_SIZE,
    )

    axis.set_title(
        (
            f"{MODEL_DISPLAY_NAMES[model_type]} — "
            f"{display_dataset_name(dataset)}\n"
            f"{task_display_name(task)}"
        ),
        fontsize=TITLE_FONT_SIZE,
    )

    axis.set_xlabel(
        "Predicted class",
        fontsize=AXIS_LABEL_FONT_SIZE,
    )

    axis.set_ylabel(
        "True class",
        fontsize=AXIS_LABEL_FONT_SIZE,
    )

    axis.set_xticks(
        np.arange(
            len(class_labels)
        )
    )

    axis.set_yticks(
        np.arange(
            len(class_labels)
        )
    )

    axis.set_xticklabels(
        class_labels,
        rotation=35,
        ha="right",
        fontsize=TICK_FONT_SIZE,
    )

    axis.set_yticklabels(
        class_labels,
        fontsize=TICK_FONT_SIZE,
    )

    # Select the annotation text color according to the cell's
    # relationship with the middle of the displayed range.
    #
    # The two neutral text colors improve readability over both dark and
    # light cells without assigning semantic colors to model outcomes.
    maximum_value = (
        float(np.nanmax(display_matrix))
        if display_matrix.size > 0
        else 0.0
    )

    threshold = maximum_value / 2

    for row_index in range(
        display_matrix.shape[0]
    ):
        for column_index in range(
            display_matrix.shape[1]
        ):
            value = display_matrix[
                row_index,
                column_index,
            ]

            if normalize:
                annotation = (
                    f"{value:.2f}"
                )
            else:
                annotation = (
                    str(int(round(value)))
                )

            text_color = (
                "white"
                if value > threshold
                else "black"
            )

            axis.text(
                column_index,
                row_index,
                annotation,
                ha="center",
                va="center",
                color=text_color,
                fontsize=ANNOTATION_FONT_SIZE,
            )

    figure.tight_layout()

    if verbose:
        print("  Figure created.")

    return figure


# -----------------------------------------------------------------------------
# GENERATE THESIS FIGURES
# -----------------------------------------------------------------------------

def generate_thesis_figures(
    tables: dict[str, dict[str, pd.DataFrame]],
    confusion_matrices: dict[
        str,
        dict[str, dict[str, np.ndarray]],
    ],
    verbose: bool = True,
) -> list[Path]:
    """
    Generate and save the principal thesis-facing figures.

    Returns
    -------
    list[pathlib.Path]
        Base paths of generated figures without file extensions.
    """

    if verbose:
        print("\n" + "=" * 60)
        print("GENERATING THESIS FIGURES")
        print("=" * 60)

    if "raw" not in tables:
        raise ValueError(
            "The tables dictionary does not contain "
            "a 'raw' section."
        )

    raw_tables = tables[
        "raw"
    ]

    required_tables = {
        "overall_metrics_all_datasets",
        "generalisation_summary",
    }

    missing_tables = (
        required_tables
        - set(raw_tables)
    )

    if missing_tables:
        missing_text = ", ".join(
            sorted(missing_tables)
        )

        raise ValueError(
            "Cannot generate thesis figures because "
            f"these raw tables are missing: {missing_text}."
        )

    generated_paths: list[Path] = []

    # -----------------------------------------------------------------------------
    # Synthetic versus real macro F1
    # -----------------------------------------------------------------------------

    figure = (
        create_synthetic_vs_real_macro_f1_figure(
            overall_metrics=raw_tables[
                "overall_metrics_all_datasets"
            ],
            verbose=verbose,
        )
    )

    save_figure(
        figure=figure,
        output_directory=THESIS_FIGURES_DIR,
        filename="synthetic_vs_real_macro_f1",
        description=(
            "synthetic-versus-real macro-F1 figure"
        ),
        verbose=verbose,
    )

    plt.close(
        figure
    )

    generated_paths.append(
        THESIS_FIGURES_DIR
        / "synthetic_vs_real_macro_f1"
    )

    # -----------------------------------------------------------------------------
    # Generalisation drop
    # -----------------------------------------------------------------------------

    figure = create_generalisation_drop_figure(
        generalisation_summary=raw_tables[
            "generalisation_summary"
        ],
        verbose=verbose,
    )

    save_figure(
        figure=figure,
        output_directory=THESIS_FIGURES_DIR,
        filename="generalisation_drop",
        description="generalisation-drop figure",
        verbose=verbose,
    )

    plt.close(
        figure
    )

    generated_paths.append(
        THESIS_FIGURES_DIR
        / "generalisation_drop"
    )

    # -----------------------------------------------------------------------------
    # Selected thesis confusion matrices
    # -----------------------------------------------------------------------------

    print(
        "\nGenerating selected thesis "
        "confusion matrices..."
    )

    for model_type in THESIS_CONFUSION_MODELS:
        for dataset in THESIS_CONFUSION_DATASETS:
            for task in THESIS_CONFUSION_TASKS:
                matrix = confusion_matrices[
                    model_type
                ][dataset][task]

                figure = (
                    create_confusion_matrix_figure(
                        matrix=matrix,
                        model_type=model_type,
                        dataset=dataset,
                        task=task,
                        normalize=False,
                        verbose=verbose,
                    )
                )

                filename = (
                    f"{model_type}_"
                    f"{dataset}_"
                    f"{task}"
                )

                save_figure(
                    figure=figure,
                    output_directory=(
                        THESIS_CONFUSION_DIR
                    ),
                    filename=filename,
                    description=(
                        "thesis confusion matrix"
                    ),
                    verbose=verbose,
                )

                plt.close(
                    figure
                )

                generated_paths.append(
                    THESIS_CONFUSION_DIR
                    / filename
                )

    if verbose:
        print(
            f"\nGenerated {len(generated_paths)} "
            "thesis-facing figure sets."
        )

    return generated_paths


# -----------------------------------------------------------------------------
# GENERATE EXPLORATORY FIGURES
# -----------------------------------------------------------------------------

def generate_exploratory_figures(
    tables: dict[str, dict[str, pd.DataFrame]],
    confusion_matrices: dict[
        str,
        dict[str, dict[str, np.ndarray]],
    ],
    verbose: bool = True,
) -> list[Path]:
    """
    Generate and save detailed exploratory figures.

    This includes:
    - one per-class F1 figure per task;
    - all synthetic confusion matrices;
    - all real-world confusion matrices.

    Returns
    -------
    list[pathlib.Path]
        Base paths without extensions.
    """

    if verbose:
        print("\n" + "=" * 60)
        print("GENERATING EXPLORATORY FIGURES")
        print("=" * 60)

    if "raw" not in tables:
        raise ValueError(
            "The tables dictionary does not contain "
            "a 'raw' section."
        )

    raw_tables = tables[
        "raw"
    ]

    if (
        "generalisation_per_class_metrics"
        not in raw_tables
    ):
        raise ValueError(
            "The raw tables do not contain "
            "'generalisation_per_class_metrics'."
        )

    generated_paths: list[Path] = []

    # -----------------------------------------------------------------------------
    # Per-class F1 figures
    # -----------------------------------------------------------------------------

    per_class_metrics = raw_tables[
        "generalisation_per_class_metrics"
    ]

    print("\nGenerating per-class F1 figures...")

    for task in TASKS:
        figure = create_per_class_f1_figure(
            per_class_metrics=per_class_metrics,
            task=task,
            verbose=verbose,
        )

        filename = (
            f"per_class_f1_{task}"
        )

        save_figure(
            figure=figure,
            output_directory=(
                EXPLORATORY_PER_CLASS_DIR
            ),
            filename=filename,
            description=(
                f"per-class F1 figure for {task}"
            ),
            verbose=verbose,
        )

        plt.close(
            figure
        )

        generated_paths.append(
            EXPLORATORY_PER_CLASS_DIR
            / filename
        )

    # -----------------------------------------------------------------------------
    # All confusion matrices
    # -----------------------------------------------------------------------------

    print(
        "\nGenerating all exploratory "
        "confusion matrices..."
    )

    for model_type in MODEL_TYPES:
        for dataset in DATASET_ORDER:
            output_directory = (
                EXPLORATORY_CONFUSION_DIR
                / dataset
            )

            for task in TASKS:
                matrix = confusion_matrices[
                    model_type
                ][dataset][task]

                figure = (
                    create_confusion_matrix_figure(
                        matrix=matrix,
                        model_type=model_type,
                        dataset=dataset,
                        task=task,
                        normalize=False,
                        verbose=verbose,
                    )
                )

                filename = (
                    f"{model_type}_"
                    f"{dataset}_"
                    f"{task}"
                )

                save_figure(
                    figure=figure,
                    output_directory=output_directory,
                    filename=filename,
                    description=(
                        "exploratory confusion matrix"
                    ),
                    verbose=verbose,
                )

                plt.close(
                    figure
                )

                generated_paths.append(
                    output_directory
                    / filename
                )

    if verbose:
        print(
            f"\nGenerated {len(generated_paths)} "
            "exploratory figure sets."
        )

    return generated_paths


# -----------------------------------------------------------------------------
# BUILD AND SAVE ALL FIGURES
# -----------------------------------------------------------------------------

def generate_figures(
    reporting_inputs: dict[str, Any] | None = None,
    tables: dict[
        str,
        dict[str, pd.DataFrame],
    ] | None = None,
    verbose: bool = True,
) -> dict[str, list[Path]]:
    """
    Generate all thesis and exploratory classification figures.

    This is the function that generate_reporting_outputs.py will call.

    Parameters
    ----------
    reporting_inputs:
        Dictionary returned by io.load_reporting_inputs().

        It must include confusion matrices.

        When None, all reporting inputs are loaded automatically.

    tables:
        Dictionary returned by tables.generate_tables() or
        tables.build_all_tables().

        When None, tables are built in memory from reporting_inputs.
        They are not saved by this function.

    verbose:
        Print progress information.

    Returns
    -------
    dict
        Paths grouped into thesis and exploratory sections:

        {
            "thesis": [...],
            "exploratory": [...]
        }
    """

    if verbose:
        print("\n" + "=" * 60)
        print("STARTING CLASSIFICATION FIGURE GENERATION")
        print("=" * 60)

    create_figure_directories(
        verbose=verbose,
    )

    # Load evaluation outputs when they were not supplied by the
    # orchestrating script.
    if reporting_inputs is None:
        if verbose:
            print(
                "\nNo reporting inputs were provided."
            )
            print(
                "Loading metrics and confusion matrices..."
            )

        reporting_inputs = load_reporting_inputs(
            include_confusion_matrices=True,
            verbose=verbose,
        )

    if (
        "confusion_matrices"
        not in reporting_inputs
    ):
        raise ValueError(
            "Figure generation requires confusion matrices, "
            "but reporting_inputs does not contain the "
            "'confusion_matrices' section."
        )

    # Build table DataFrames when they were not supplied.
    #
    # build_all_tables() is used instead of generate_tables() here
    # because figures.py should not need to save CSV files during a
    # standalone figure-only test.
    if tables is None:
        if verbose:
            print(
                "\nNo reporting tables were provided."
            )
            print(
                "Building the required DataFrames in memory..."
            )

        tables = build_all_tables(
            reporting_inputs=reporting_inputs,
            verbose=verbose,
        )

    confusion_matrices = reporting_inputs[
        "confusion_matrices"
    ]

    thesis_paths = generate_thesis_figures(
        tables=tables,
        confusion_matrices=confusion_matrices,
        verbose=verbose,
    )

    exploratory_paths = (
        generate_exploratory_figures(
            tables=tables,
            confusion_matrices=confusion_matrices,
            verbose=verbose,
        )
    )

    if verbose:
        print("\n" + "=" * 60)
        print("CLASSIFICATION FIGURE GENERATION COMPLETE")
        print("=" * 60)
        print(
            f"Thesis figure sets: "
            f"{len(thesis_paths)}"
        )
        print(
            f"Exploratory figure sets: "
            f"{len(exploratory_paths)}"
        )
        print(
            f"Thesis figures saved to: "
            f"{THESIS_FIGURES_DIR}"
        )
        print(
            f"Exploratory figures saved to: "
            f"{EXPLORATORY_FIGURES_DIR}"
        )

    return {
        "thesis": thesis_paths,
        "exploratory": exploratory_paths,
    }


# -----------------------------------------------------------------------------
# STANDALONE EXECUTION
# -----------------------------------------------------------------------------

def main() -> None:
    """
    Run figure generation as a standalone development check.

    In the final workflow, generate_reporting_outputs.py will load the
    evaluation outputs and build the tables once, then pass both to this
    module.

    Running figures.py directly is useful for checking the plotting
    stage before creating the final orchestrating script.
    """

    print(
        "\nRunning standalone classification "
        "figure generation...\n"
    )

    generated_figures = generate_figures(
        reporting_inputs=None,
        tables=None,
        verbose=True,
    )

    print("\nGenerated thesis figure sets:")

    for path in generated_figures[
        "thesis"
    ]:
        print(f"  - {path.name}")

    print("\nGenerated exploratory figure sets:")

    for path in generated_figures[
        "exploratory"
    ]:
        print(f"  - {path.name}")

    print(
        "\nEach figure set contains one PNG file "
        "and one PDF file."
    )

    print(
        "\nStandalone figure generation "
        "completed successfully."
    )


if __name__ == "__main__":
    main()