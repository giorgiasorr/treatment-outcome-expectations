"""
generate_reporting_outputs.py

Run the complete classification reporting pipeline.

This is the main reporting script and the only module that normally
needs to be executed directly.

Pipeline
--------

1. Load and validate saved evaluation outputs.
2. Build and save raw CSV tables.
3. Build and save thesis-facing CSV tables.
4. Generate LaTeX versions of thesis-facing tables.
5. Generate thesis-facing figures.
6. Generate exploratory figures.
7. Print a final summary of all generated outputs.

This script does not:
- train models;
- generate predictions;
- rerun evaluation;
- modify saved model files.

It only transforms existing evaluation outputs into reporting assets.

Expected command
----------------

Run from the project root:

    python -m src.evaluation.classification_reporting.generate_reporting_outputs

Optional command-line flags
---------------------------

    --skip-latex
        Generate CSV tables and figures, but no .tex files.

    --skip-figures
        Generate CSV and LaTeX tables, but no figures.

    --skip-exploratory
        Generate thesis figures but skip exploratory figures.

    --quiet
        Reduce progress output.

    --tables-only
        Generate CSV tables only.

    --figures-only
        Generate figures only. Tables are still built in memory because
        the plotting functions use the reporting DataFrames, but CSV and
        LaTeX files are not written.

Examples
--------

Complete reporting pipeline:

    python -m src.evaluation.classification_reporting.generate_reporting_outputs

CSV and LaTeX tables only:

    python -m src.evaluation.classification_reporting.generate_reporting_outputs \
        --skip-figures

CSV tables only:

    python -m src.evaluation.classification_reporting.generate_reporting_outputs \
        --tables-only

Thesis figures without exploratory figures:

    python -m src.evaluation.classification_reporting.generate_reporting_outputs \
        --skip-exploratory
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluation.classification_reporting.figures import (
    EXPLORATORY_FIGURES_DIR,
    THESIS_FIGURES_DIR,
    generate_exploratory_figures,
    generate_thesis_figures,
)

from src.evaluation.classification_reporting.io import (
    evaluation_root,
    load_reporting_inputs,
)

from src.evaluation.classification_reporting.latex import (
    generate_latex_tables,
)

from src.evaluation.classification_reporting.tables import (
    RAW_TABLES_DIR,
    THESIS_TABLES_DIR,
    build_all_tables,
    save_all_tables,
)


# -----------------------------------------------------------------------------
# PIPELINE CONFIGURATION
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class ReportingOptions:
    """
    Runtime options for the reporting pipeline.

    Attributes
    ----------
    generate_csv:
        Whether to save raw and thesis-facing CSV tables.

    generate_latex:
        Whether to generate thesis-facing .tex tables.

    generate_figures:
        Whether to generate figures.

    generate_exploratory:
        Whether to generate exploratory figures in addition to the
        thesis-facing figures.

    verbose:
        Whether to print detailed progress information.
    """

    generate_csv: bool = True
    generate_latex: bool = True
    generate_figures: bool = True
    generate_exploratory: bool = True
    verbose: bool = True


# -----------------------------------------------------------------------------
# PRINTING HELPERS
# -----------------------------------------------------------------------------

def print_section(
    title: str,
    character: str = "=",
    width: int = 68,
) -> None:
    """
    Print a consistently formatted section heading.
    """

    print("\n" + character * width)
    print(title)
    print(character * width)


def print_subsection(
    title: str,
    character: str = "-",
    width: int = 68,
) -> None:
    """
    Print a consistently formatted subsection heading.
    """

    print("\n" + title)
    print(character * min(len(title), width))


def format_duration(
    seconds: float,
) -> str:
    """
    Convert a duration in seconds into readable text.
    """

    if seconds < 60:
        return f"{seconds:.1f} seconds"

    minutes, remaining_seconds = divmod(
        seconds,
        60,
    )

    if minutes < 60:
        return (
            f"{int(minutes)} minutes "
            f"{remaining_seconds:.1f} seconds"
        )

    hours, remaining_minutes = divmod(
        minutes,
        60,
    )

    return (
        f"{int(hours)} hours "
        f"{int(remaining_minutes)} minutes "
        f"{remaining_seconds:.1f} seconds"
    )


def count_dataframe_rows(
    table_group: dict[str, pd.DataFrame],
) -> int:
    """
    Count all rows across a dictionary of DataFrames.
    """

    return sum(
        len(dataframe)
        for dataframe in table_group.values()
    )


# -----------------------------------------------------------------------------
# COMMAND-LINE ARGUMENTS
# -----------------------------------------------------------------------------

def build_argument_parser() -> argparse.ArgumentParser:
    """
    Create the command-line argument parser.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Generate classification reporting tables, LaTeX files "
            "and figures from saved evaluation outputs."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "\n"
            "  Complete pipeline:\n"
            "    python -m "
            "src.evaluation.classification_reporting."
            "generate_reporting_outputs\n"
            "\n"
            "  Tables only:\n"
            "    python -m "
            "src.evaluation.classification_reporting."
            "generate_reporting_outputs --tables-only\n"
            "\n"
            "  Skip exploratory figures:\n"
            "    python -m "
            "src.evaluation.classification_reporting."
            "generate_reporting_outputs --skip-exploratory\n"
        ),
    )

    parser.add_argument(
        "--skip-latex",
        action="store_true",
        help=(
            "Do not generate LaTeX table files."
        ),
    )

    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help=(
            "Do not generate thesis or exploratory figures."
        ),
    )

    parser.add_argument(
        "--skip-exploratory",
        action="store_true",
        help=(
            "Generate thesis figures but skip exploratory figures."
        ),
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help=(
            "Reduce progress output."
        ),
    )

    parser.add_argument(
        "--tables-only",
        action="store_true",
        help=(
            "Generate CSV tables only. LaTeX and figures are skipped."
        ),
    )

    parser.add_argument(
        "--figures-only",
        action="store_true",
        help=(
            "Generate figures only. Reporting tables are built in "
            "memory but CSV and LaTeX files are not saved."
        ),
    )

    return parser


def options_from_arguments(
    arguments: argparse.Namespace,
) -> ReportingOptions:
    """
    Convert parsed command-line arguments into ReportingOptions.

    Raises
    ------
    ValueError
        If incompatible arguments are combined.
    """

    if (
        arguments.tables_only
        and arguments.figures_only
    ):
        raise ValueError(
            "--tables-only and --figures-only cannot be used together."
        )

    if (
        arguments.figures_only
        and arguments.skip_figures
    ):
        raise ValueError(
            "--figures-only cannot be combined with --skip-figures."
        )

    if arguments.tables_only:
        return ReportingOptions(
            generate_csv=True,
            generate_latex=False,
            generate_figures=False,
            generate_exploratory=False,
            verbose=not arguments.quiet,
        )

    if arguments.figures_only:
        return ReportingOptions(
            generate_csv=False,
            generate_latex=False,
            generate_figures=True,
            generate_exploratory=(
                not arguments.skip_exploratory
            ),
            verbose=not arguments.quiet,
        )

    return ReportingOptions(
        generate_csv=True,
        generate_latex=(
            not arguments.skip_latex
        ),
        generate_figures=(
            not arguments.skip_figures
        ),
        generate_exploratory=(
            not arguments.skip_exploratory
        ),
        verbose=not arguments.quiet,
    )


# -----------------------------------------------------------------------------
# PIPELINE VALIDATION
# -----------------------------------------------------------------------------

def validate_options(
    options: ReportingOptions,
) -> None:
    """
    Validate pipeline options before loading any data.
    """

    if (
        options.generate_latex
        and not options.generate_csv
    ):
        raise ValueError(
            "LaTeX generation requires the reporting tables. "
            "Set generate_csv=True or disable LaTeX generation."
        )

    if (
        options.generate_exploratory
        and not options.generate_figures
    ):
        raise ValueError(
            "Exploratory figures cannot be enabled when figure "
            "generation is disabled."
        )

    if not any(
        [
            options.generate_csv,
            options.generate_latex,
            options.generate_figures,
        ]
    ):
        raise ValueError(
            "No reporting outputs were selected."
        )


def print_pipeline_plan(
    options: ReportingOptions,
) -> None:
    """
    Print the stages that will be executed.
    """

    print_section(
        "CLASSIFICATION REPORTING PIPELINE"
    )

    print("The following stages will run:")
    print("  1. Load and validate evaluation outputs")
    print("  2. Build reporting DataFrames")

    if options.generate_csv:
        print("  3. Save raw and thesis-facing CSV tables")
    else:
        print("  3. Skip CSV output")

    if options.generate_latex:
        print("  4. Generate LaTeX tables")
    else:
        print("  4. Skip LaTeX output")

    if options.generate_figures:
        print("  5. Generate thesis figures")

        if options.generate_exploratory:
            print("  6. Generate exploratory figures")
        else:
            print("  6. Skip exploratory figures")
    else:
        print("  5. Skip all figures")

    print(f"\nEvaluation root: {evaluation_root()}")


# -----------------------------------------------------------------------------
# REPORTING PIPELINE
# -----------------------------------------------------------------------------

def run_reporting_pipeline(
    options: ReportingOptions,
) -> dict[str, Any]:
    """
    Execute the complete reporting pipeline.

    Parameters
    ----------
    options:
        Pipeline configuration.

    Returns
    -------
    dict
        Summary containing generated tables, LaTeX sources, figure paths
        and stage timings.
    """

    validate_options(
        options
    )

    pipeline_start = time.perf_counter()

    stage_timings: dict[str, float] = {}

    if options.verbose:
        print_pipeline_plan(
            options
        )

    # Confusion matrices are only required when figures are requested.
    include_confusion_matrices = (
        options.generate_figures
    )

    # -----------------------------------------------------------------------------
    # Stage 1: Load evaluation outputs
    # -----------------------------------------------------------------------------

    stage_start = time.perf_counter()

    if options.verbose:
        print_section(
            "STAGE 1: LOAD EVALUATION OUTPUTS"
        )

    reporting_inputs = load_reporting_inputs(
        include_confusion_matrices=(
            include_confusion_matrices
        ),
        verbose=options.verbose,
    )

    stage_timings["load_inputs"] = (
        time.perf_counter()
        - stage_start
    )

    # -----------------------------------------------------------------------------
    # Stage 2: Build tables in memory
    # -----------------------------------------------------------------------------

    stage_start = time.perf_counter()

    if options.verbose:
        print_section(
            "STAGE 2: BUILD REPORTING TABLES"
        )

    tables = build_all_tables(
        reporting_inputs=reporting_inputs,
        verbose=options.verbose,
    )

    stage_timings["build_tables"] = (
        time.perf_counter()
        - stage_start
    )

    # -----------------------------------------------------------------------------
    # Stage 3: Save CSV tables
    # -----------------------------------------------------------------------------

    if options.generate_csv:
        stage_start = time.perf_counter()

        if options.verbose:
            print_section(
                "STAGE 3: SAVE CSV TABLES"
            )

        save_all_tables(
            tables=tables,
            verbose=options.verbose,
        )

        stage_timings["save_csv"] = (
            time.perf_counter()
            - stage_start
        )
    else:
        stage_timings["save_csv"] = 0.0

        if options.verbose:
            print_section(
                "STAGE 3: CSV TABLES SKIPPED"
            )

    # -----------------------------------------------------------------------------
    # Stage 4: Generate LaTeX tables
    # -----------------------------------------------------------------------------

    latex_tables: dict[str, str] = {}

    if options.generate_latex:
        stage_start = time.perf_counter()

        if options.verbose:
            print_section(
                "STAGE 4: GENERATE LATEX TABLES"
            )

        # The already-built table dictionary is passed directly to the
        # LaTeX stage. This avoids loading data or rebuilding tables.
        latex_tables = generate_latex_tables(
            tables=tables,
            verbose=options.verbose,
        )

        stage_timings["generate_latex"] = (
            time.perf_counter()
            - stage_start
        )
    else:
        stage_timings["generate_latex"] = 0.0

        if options.verbose:
            print_section(
                "STAGE 4: LATEX TABLES SKIPPED"
            )

    # -----------------------------------------------------------------------------
    # Stage 5: Generate figures
    # -----------------------------------------------------------------------------

    thesis_figure_paths: list[Path] = []
    exploratory_figure_paths: list[Path] = []

    if options.generate_figures:
        if (
            "confusion_matrices"
            not in reporting_inputs
        ):
            raise ValueError(
                "Figure generation was requested, but confusion "
                "matrices were not loaded."
            )

        confusion_matrices = reporting_inputs[
            "confusion_matrices"
        ]

        stage_start = time.perf_counter()

        if options.verbose:
            print_section(
                "STAGE 5: GENERATE THESIS FIGURES"
            )

        thesis_figure_paths = (
            generate_thesis_figures(
                tables=tables,
                confusion_matrices=confusion_matrices,
                verbose=options.verbose,
            )
        )

        stage_timings["generate_thesis_figures"] = (
            time.perf_counter()
            - stage_start
        )

        # -----------------------------------------------------------------------------
        # Stage 6: Generate exploratory figures
        # -----------------------------------------------------------------------------

        if options.generate_exploratory:
            stage_start = time.perf_counter()

            if options.verbose:
                print_section(
                    "STAGE 6: GENERATE EXPLORATORY FIGURES"
                )

            exploratory_figure_paths = (
                generate_exploratory_figures(
                    tables=tables,
                    confusion_matrices=confusion_matrices,
                    verbose=options.verbose,
                )
            )

            stage_timings[
                "generate_exploratory_figures"
            ] = (
                time.perf_counter()
                - stage_start
            )
        else:
            stage_timings[
                "generate_exploratory_figures"
            ] = 0.0

            if options.verbose:
                print_section(
                    "STAGE 6: EXPLORATORY FIGURES SKIPPED"
                )

    else:
        stage_timings["generate_thesis_figures"] = 0.0
        stage_timings[
            "generate_exploratory_figures"
        ] = 0.0

        if options.verbose:
            print_section(
                "STAGE 5: FIGURES SKIPPED"
            )

    total_duration = (
        time.perf_counter()
        - pipeline_start
    )

    stage_timings["total"] = total_duration

    summary = {
        "options": options,
        "reporting_inputs": reporting_inputs,
        "tables": tables,
        "latex_tables": latex_tables,
        "thesis_figure_paths": thesis_figure_paths,
        "exploratory_figure_paths":
            exploratory_figure_paths,
        "stage_timings": stage_timings,
    }

    print_final_summary(
        summary
    )

    return summary


# -----------------------------------------------------------------------------
# FINAL SUMMARY
# -----------------------------------------------------------------------------

def print_final_summary(
    summary: dict[str, Any],
) -> None:
    """
    Print a compact summary after the pipeline finishes.
    """

    options: ReportingOptions = summary[
        "options"
    ]

    tables = summary[
        "tables"
    ]

    latex_tables = summary[
        "latex_tables"
    ]

    thesis_figure_paths = summary[
        "thesis_figure_paths"
    ]

    exploratory_figure_paths = summary[
        "exploratory_figure_paths"
    ]

    stage_timings = summary[
        "stage_timings"
    ]

    print_section(
        "CLASSIFICATION REPORTING COMPLETE"
    )

    print("Generated in-memory tables:")
    print(
        f"  Raw tables: "
        f"{len(tables['raw'])}"
    )
    print(
        f"  Raw-table rows: "
        f"{count_dataframe_rows(tables['raw'])}"
    )
    print(
        f"  Thesis tables: "
        f"{len(tables['thesis'])}"
    )
    print(
        f"  Thesis-table rows: "
        f"{count_dataframe_rows(tables['thesis'])}"
    )

    print("\nSaved outputs:")

    if options.generate_csv:
        print(
            f"  Raw CSV directory: "
            f"{RAW_TABLES_DIR}"
        )
        print(
            f"  Thesis CSV directory: "
            f"{THESIS_TABLES_DIR}"
        )
    else:
        print("  CSV tables: skipped")

    if options.generate_latex:
        print(
            f"  LaTeX tables: "
            f"{len(latex_tables)}"
        )
        print(
            f"  LaTeX directory: "
            f"{THESIS_TABLES_DIR}"
        )
    else:
        print("  LaTeX tables: skipped")

    if options.generate_figures:
        print(
            f"  Thesis figure sets: "
            f"{len(thesis_figure_paths)}"
        )
        print(
            f"  Thesis figures directory: "
            f"{THESIS_FIGURES_DIR}"
        )

        if options.generate_exploratory:
            print(
                f"  Exploratory figure sets: "
                f"{len(exploratory_figure_paths)}"
            )
            print(
                f"  Exploratory figures directory: "
                f"{EXPLORATORY_FIGURES_DIR}"
            )
        else:
            print("  Exploratory figures: skipped")
    else:
        print("  Figures: skipped")

    print("\nStage durations:")

    stage_labels = {
        "load_inputs": "Load evaluation outputs",
        "build_tables": "Build reporting tables",
        "save_csv": "Save CSV tables",
        "generate_latex": "Generate LaTeX tables",
        "generate_thesis_figures":
            "Generate thesis figures",
        "generate_exploratory_figures":
            "Generate exploratory figures",
        "total": "Total pipeline time",
    }

    for stage_name, label in (
        stage_labels.items()
    ):
        seconds = stage_timings.get(
            stage_name,
            0.0,
        )

        print(
            f"  {label}: "
            f"{format_duration(seconds)}"
        )

    print("\nNo models were retrained or re-evaluated.")
    print(
        "All reporting outputs were generated from "
        "the existing evaluation files."
    )


# -----------------------------------------------------------------------------
# ENTRY POINT
# -----------------------------------------------------------------------------

def main() -> None:
    """
    Parse command-line arguments and run the reporting pipeline.
    """

    parser = build_argument_parser()

    arguments = parser.parse_args()

    try:
        options = options_from_arguments(
            arguments
        )

        run_reporting_pipeline(
            options
        )

    except (
        FileNotFoundError,
        ValueError,
        TypeError,
        KeyError,
    ) as error:
        print_section(
            "REPORTING PIPELINE FAILED",
            character="!",
        )

        print(
            f"\n{type(error).__name__}: {error}"
        )

        print(
            "\nCheck that the synthetic and generalisation "
            "evaluation scripts completed successfully and that "
            "their output filenames match the reporting modules."
        )

        sys.exit(1)

    except KeyboardInterrupt:
        print(
            "\n\nReporting generation was interrupted "
            "by the user."
        )

        sys.exit(130)


if __name__ == "__main__":
    main()