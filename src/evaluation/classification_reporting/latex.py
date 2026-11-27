"""
latex.py

Generate LaTeX versions of the thesis-facing classification tables.

This module takes the thesis DataFrames created by tables.py and writes
one .tex file for each table.

The generated files can be:

1. Included directly in a LaTeX document with \\input{...}; or
2. Opened and manually edited before inclusion; or
3. Ignored entirely if CSV tables are preferred.

The LaTeX stage does not recalculate metrics. It uses exactly the same
DataFrames as the thesis-facing CSV files, ensuring that the CSV and
LaTeX versions contain the same values.

Expected output structure
-------------------------

results/
└── classification/ 
    └── tables/
        └── thesis/
            ├── dataset_distribution.csv
            ├── dataset_distribution.tex
            ├── synthetic_results.csv
            ├── synthetic_results.tex
            ├── real_world_results.csv
            ├── real_world_results.tex
            ├── generalisation_results.csv
            ├── generalisation_results.tex
            ├── per_class_results_appendix.csv
            └── per_class_results_appendix.tex

Required LaTeX packages
-----------------------

The generated tables use booktabs-style horizontal rules:

    \\usepackage{booktabs}

Long tables use:

    \\usepackage{longtable}

The normal tables use:

    \\usepackage{adjustbox}

The adjustbox package allows wide tables to shrink automatically when
they would otherwise exceed the page width.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluation.classification_reporting.tables import (
    THESIS_TABLES_DIR,
    generate_tables,
)


# -----------------------------------------------------------------------------
# LATEX SETTINGS
# -----------------------------------------------------------------------------

# Number of decimal places displayed in generated LaTeX tables.
LATEX_DECIMAL_PLACES = 3


@dataclass(frozen=True)
class LatexTableConfig:
    """
    Configuration for one generated LaTeX table.

    Attributes
    ----------
    filename:
        Output filename without the .tex extension.

    caption:
        Default caption placed above the table.

    label:
        LaTeX reference label. This can later be referenced using
        \\ref{...} in the thesis.

    longtable:
        Whether to use the longtable environment.

        Longtable is appropriate for tables that may span several pages,
        such as dataset distributions or complete per-class metrics.

    resize_to_text_width:
        Whether to wrap a normal tabular table in an adjustbox
        environment so that it cannot exceed the available text width.

        This option is not used with longtable because longtable and
        adjustbox are not designed to be combined directly.

    column_format:
        Optional explicit LaTeX column alignment string.

        When None, pandas chooses a default alignment.
    """

    filename: str
    caption: str
    label: str
    longtable: bool = False
    resize_to_text_width: bool = True
    column_format: str | None = None


# Configuration for every thesis-facing table.
#
# Captions and labels can be edited later without changing how the
# underlying metrics are constructed.
LATEX_TABLE_CONFIGS = {
    "dataset_distribution": LatexTableConfig(
        filename="dataset_distribution",
        caption=(
            "Class distribution in the synthetic gold and "
            "real-world evaluation datasets."
        ),
        label="tab:classification-dataset-distribution",
        longtable=True,
        resize_to_text_width=False,
        column_format="lllrrr",
    ),

    "synthetic_results": LatexTableConfig(
        filename="synthetic_results",
        caption=(
            "Classification performance on the synthetic "
            "gold-standard test set."
        ),
        label="tab:classification-synthetic-results",
        longtable=False,
        resize_to_text_width=True,
        column_format="llrrr",
    ),

    "real_world_results": LatexTableConfig(
        filename="real_world_results",
        caption=(
            "Classification performance on the real-world "
            "evaluation dataset."
        ),
        label="tab:classification-real-world-results",
        longtable=False,
        resize_to_text_width=True,
        column_format="llrrr",
    ),

    "generalisation_results": LatexTableConfig(
        filename="generalisation_results",
        caption=(
            "Comparison of synthetic and real-world macro F1. "
            "Performance drop is calculated as synthetic macro F1 "
            "minus real-world macro F1."
        ),
        label="tab:classification-generalisation-results",
        longtable=False,
        resize_to_text_width=True,
        column_format="llrrr",
    ),

    "per_class_results_appendix": LatexTableConfig(
        filename="per_class_results_appendix",
        caption=(
            "Complete per-class classification results for the "
            "synthetic gold and real-world evaluation datasets."
        ),
        label="tab:classification-per-class-results",
        longtable=True,
        resize_to_text_width=False,
        column_format="llllrrrr",
    ),
}


# -----------------------------------------------------------------------------
# VALIDATION HELPERS
# -----------------------------------------------------------------------------

def validate_thesis_tables(
    thesis_tables: dict[str, pd.DataFrame],
) -> None:
    """
    Validate that all expected thesis tables are available.

    Parameters
    ----------
    thesis_tables:
        Dictionary produced by tables.build_all_tables() or
        tables.generate_tables().

    Raises
    ------
    ValueError
        If an expected table is missing or is not a DataFrame.
    """

    expected_tables = set(
        LATEX_TABLE_CONFIGS
    )

    available_tables = set(
        thesis_tables
    )

    missing_tables = (
        expected_tables
        - available_tables
    )

    if missing_tables:
        missing_text = ", ".join(
            sorted(missing_tables)
        )

        raise ValueError(
            "Cannot generate all LaTeX tables because the "
            "following thesis tables are missing: "
            f"{missing_text}."
        )

    for table_name in expected_tables:
        dataframe = thesis_tables[table_name]

        if not isinstance(
            dataframe,
            pd.DataFrame,
        ):
            raise TypeError(
                f"Expected thesis table {table_name!r} to be "
                "a pandas DataFrame, but received "
                f"{type(dataframe).__name__}."
            )

        if dataframe.empty:
            raise ValueError(
                f"Thesis table {table_name!r} is empty."
            )


def validate_full_table_dictionary(
    tables: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    """
    Extract and validate the thesis section of a table dictionary.

    Parameters
    ----------
    tables:
        Nested dictionary returned by tables.generate_tables().

    Returns
    -------
    dict[str, pandas.DataFrame]
        Validated thesis-facing tables.
    """

    if "thesis" not in tables:
        raise ValueError(
            "The provided table dictionary does not contain "
            "a 'thesis' section."
        )

    thesis_tables = tables["thesis"]

    if not isinstance(
        thesis_tables,
        dict,
    ):
        raise TypeError(
            "The 'thesis' section must be a dictionary of "
            "pandas DataFrames."
        )

    validate_thesis_tables(
        thesis_tables
    )

    return thesis_tables


# -----------------------------------------------------------------------------
# DATA PREPARATION
# -----------------------------------------------------------------------------

def prepare_dataframe_for_latex(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Prepare a DataFrame for reliable LaTeX export.

    Processing includes:

    - copying the DataFrame so the original is not changed;
    - converting missing values to an em dash;
    - converting integer-like support and count columns to integers;
    - rounding floating-point values.

    Parameters
    ----------
    dataframe:
        Thesis-facing DataFrame.

    Returns
    -------
    pandas.DataFrame
        Copy prepared for LaTeX output.
    """

    prepared = dataframe.copy()

    # These columns should appear as whole numbers when present.
    integer_columns = {
        "Count",
        "Task total",
        "Support",
    }

    for column in integer_columns:
        if column not in prepared.columns:
            continue

        numeric_values = pd.to_numeric(
            prepared[column],
            errors="coerce",
        )

        # Pandas' nullable integer dtype keeps missing values valid.
        prepared[column] = numeric_values.astype(
            "Int64"
        )

    # Round all floating-point columns consistently.
    float_columns = prepared.select_dtypes(
        include=[
            "float",
            "float32",
            "float64",
        ],
    ).columns

    prepared[float_columns] = prepared[
        float_columns
    ].round(LATEX_DECIMAL_PLACES)

    return prepared


# -----------------------------------------------------------------------------
# LATEX GENERATION
# -----------------------------------------------------------------------------

def dataframe_to_latex(
    dataframe: pd.DataFrame,
    config: LatexTableConfig,
) -> str:
    """
    Convert one DataFrame into a complete LaTeX table string.

    Normal tables are produced using the table and tabular environments.
    Wide normal tables can be wrapped in adjustbox.

    Multi-page tables use the longtable environment.

    Parameters
    ----------
    dataframe:
        Table to convert.

    config:
        Configuration describing caption, label and table format.

    Returns
    -------
    str
        Complete LaTeX source.
    """

    prepared = prepare_dataframe_for_latex(
        dataframe
    )

    if config.longtable:
        latex_source = prepared.to_latex(
            index=False,
            escape=True,
            na_rep="---",
            float_format=(
                lambda value:
                f"{value:.{LATEX_DECIMAL_PLACES}f}"
            ),
            caption=config.caption,
            label=config.label,
            longtable=True,
            multicolumn=False,
            column_format=config.column_format,
        )

        return add_generated_file_comment(
            latex_source
        )

    # For normal tables, pandas first produces a complete table
    # environment. The tabular content is then optionally wrapped in
    # adjustbox so that wide tables fit inside the page margins.
    latex_source = prepared.to_latex(
        index=False,
        escape=True,
        na_rep="---",
        float_format=(
            lambda value:
            f"{value:.{LATEX_DECIMAL_PLACES}f}"
        ),
        caption=config.caption,
        label=config.label,
        longtable=False,
        multicolumn=False,
        position="htbp",
        column_format=config.column_format,
    )

    if config.resize_to_text_width:
        latex_source = wrap_tabular_in_adjustbox(
            latex_source
        )

    return add_generated_file_comment(
        latex_source
    )


def wrap_tabular_in_adjustbox(
    latex_source: str,
) -> str:
    """
    Wrap the tabular environment in an adjustbox environment.

    The generated structure becomes approximately:

        \\begin{table}
        ...
        \\begin{adjustbox}{max width=\\textwidth}
        \\begin{tabular}{...}
        ...
        \\end{tabular}
        \\end{adjustbox}
        \\end{table}

    This preserves the surrounding table environment, caption and label.
    """

    begin_tabular = "\\begin{tabular}"
    end_tabular = "\\end{tabular}"

    if begin_tabular not in latex_source:
        raise ValueError(
            "Could not find a tabular environment in the "
            "generated LaTeX source."
        )

    if end_tabular not in latex_source:
        raise ValueError(
            "Could not find the end of the tabular environment "
            "in the generated LaTeX source."
        )

    latex_source = latex_source.replace(
        begin_tabular,
        (
            "\\begin{adjustbox}{max width=\\textwidth}\n"
            "\\begin{tabular}"
        ),
        1,
    )

    latex_source = latex_source.replace(
        end_tabular,
        (
            "\\end{tabular}\n"
            "\\end{adjustbox}"
        ),
        1,
    )

    return latex_source


def add_generated_file_comment(
    latex_source: str,
) -> str:
    """
    Add a warning comment to the top of a generated LaTeX file.

    The comment reminds the reader that rerunning the reporting pipeline
    will overwrite manual edits made directly inside the generated file.
    """

    header = (
        "% ---------------------------------------------------------\n"
        "% AUTO-GENERATED CLASSIFICATION TABLE\n"
        "% ---------------------------------------------------------\n"
        "% This file was generated by:\n"
        "% src.evaluation.classification_reporting.latex\n"
        "%\n"
        "% Manual edits may be overwritten when the reporting pipeline\n"
        "% is run again. Copy the file elsewhere before making permanent\n"
        "% manual changes.\n"
        "% ---------------------------------------------------------\n\n"
    )

    return header + latex_source


# -----------------------------------------------------------------------------
# FILE WRITING
# -----------------------------------------------------------------------------

def create_latex_output_directory(
    verbose: bool = True,
) -> None:
    """
    Ensure the thesis table directory exists.
    """

    THESIS_TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if verbose:
        print(
            f"\nLaTeX output directory ready: "
            f"{THESIS_TABLES_DIR}"
        )


def save_latex_table(
    latex_source: str,
    output_path: Path,
    description: str,
    verbose: bool = True,
) -> None:
    """
    Save one LaTeX table using UTF-8 encoding.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        latex_source,
        encoding="utf-8",
    )

    if verbose:
        print(
            f"  Saved {description}: "
            f"{output_path.name}"
        )


# -----------------------------------------------------------------------------
# GENERATE ALL LATEX TABLES
# -----------------------------------------------------------------------------

def build_all_latex_tables(
    thesis_tables: dict[str, pd.DataFrame],
    verbose: bool = True,
) -> dict[str, str]:
    """
    Convert every thesis DataFrame into LaTeX source.

    Parameters
    ----------
    thesis_tables:
        Thesis section returned by tables.generate_tables().

    verbose:
        Print progress information.

    Returns
    -------
    dict[str, str]
        LaTeX source indexed by table name.
    """

    if verbose:
        print("\n" + "=" * 60)
        print("BUILDING LATEX TABLES")
        print("=" * 60)

    validate_thesis_tables(
        thesis_tables
    )

    latex_tables: dict[str, str] = {}

    for table_name, config in (
        LATEX_TABLE_CONFIGS.items()
    ):
        dataframe = thesis_tables[
            table_name
        ]

        if verbose:
            table_type = (
                "longtable"
                if config.longtable
                else "standard table"
            )

            print(
                f"\nBuilding {table_name}.tex..."
            )

            print(
                f"  Rows: {len(dataframe)}"
            )

            print(
                f"  Columns: {len(dataframe.columns)}"
            )

            print(
                f"  Format: {table_type}"
            )

        latex_source = dataframe_to_latex(
            dataframe=dataframe,
            config=config,
        )

        latex_tables[table_name] = (
            latex_source
        )

        if verbose:
            print(
                "  LaTeX source created."
            )

    if verbose:
        print(
            f"\nCreated {len(latex_tables)} "
            "LaTeX tables."
        )

    return latex_tables


def save_all_latex_tables(
    latex_tables: dict[str, str],
    verbose: bool = True,
) -> None:
    """
    Save all generated LaTeX table strings as .tex files.
    """

    if verbose:
        print("\n" + "=" * 60)
        print("SAVING LATEX TABLES")
        print("=" * 60)

    create_latex_output_directory(
        verbose=verbose,
    )

    expected_tables = set(
        LATEX_TABLE_CONFIGS
    )

    available_tables = set(
        latex_tables
    )

    missing_tables = (
        expected_tables
        - available_tables
    )

    if missing_tables:
        missing_text = ", ".join(
            sorted(missing_tables)
        )

        raise ValueError(
            "The generated LaTeX dictionary is missing: "
            f"{missing_text}."
        )

    for table_name, config in (
        LATEX_TABLE_CONFIGS.items()
    ):
        output_path = (
            THESIS_TABLES_DIR
            / f"{config.filename}.tex"
        )

        save_latex_table(
            latex_source=latex_tables[
                table_name
            ],
            output_path=output_path,
            description=(
                f"LaTeX table '{table_name}'"
            ),
            verbose=verbose,
        )

    if verbose:
        print(
            "\nAll LaTeX tables saved successfully."
        )


# -----------------------------------------------------------------------------
# MAIN PUBLIC FUNCTION
# -----------------------------------------------------------------------------

def generate_latex_tables(
    tables: dict[str, Any] | None = None,
    verbose: bool = True,
) -> dict[str, str]:
    """
    Build and save all thesis-facing LaTeX tables.

    This is the function that generate_reporting_outputs.py will call.

    Parameters
    ----------
    tables:
        Nested dictionary returned by tables.generate_tables().

        When supplied by the main reporting script, no tables are rebuilt.

        When None, the table-generation stage is run automatically. This
        makes latex.py convenient to test independently.

    verbose:
        Print progress information.

    Returns
    -------
    dict[str, str]
        Generated LaTeX source indexed by table name.
    """

    if verbose:
        print(
            "\nStarting classification LaTeX "
            "table generation..."
        )

    if tables is None:
        if verbose:
            print(
                "No in-memory tables were provided."
            )

            print(
                "Generating the CSV and DataFrame "
                "tables first..."
            )

        tables = generate_tables(
            reporting_inputs=None,
            verbose=verbose,
        )

    thesis_tables = (
        validate_full_table_dictionary(
            tables
        )
    )

    latex_tables = build_all_latex_tables(
        thesis_tables=thesis_tables,
        verbose=verbose,
    )

    save_all_latex_tables(
        latex_tables=latex_tables,
        verbose=verbose,
    )

    if verbose:
        print("\n" + "=" * 60)
        print("LATEX TABLE GENERATION COMPLETE")
        print("=" * 60)

        print(
            f"LaTeX tables saved to: "
            f"{THESIS_TABLES_DIR}"
        )

    return latex_tables


# -----------------------------------------------------------------------------
# STANDALONE EXECUTION
# -----------------------------------------------------------------------------

def main() -> None:
    """
    Run LaTeX generation as a standalone development check.

    In the final reporting workflow, generate_reporting_outputs.py will
    call generate_latex_tables() automatically after building the tables.
    """

    print(
        "\nRunning standalone classification "
        "LaTeX generation...\n"
    )

    latex_tables = generate_latex_tables(
        tables=None,
        verbose=True,
    )

    print("\nGenerated LaTeX files:")

    for table_name, latex_source in (
        latex_tables.items()
    ):
        config = LATEX_TABLE_CONFIGS[
            table_name
        ]

        line_count = len(
            latex_source.splitlines()
        )

        print(
            f"  - {config.filename}.tex: "
            f"{line_count} lines"
        )

    print(
        "\nStandalone LaTeX generation "
        "completed successfully."
    )


if __name__ == "__main__":
    main()