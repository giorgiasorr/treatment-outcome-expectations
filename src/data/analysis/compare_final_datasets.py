"""
compare_final_datasets.py

Cross-dataset comparison for the four principal datasets used in the thesis:

1. Synthetic training split
2. Synthetic validation split
3. Synthetic human-validated gold-standard test set
4. Final adjudicated real-world evaluation dataset

The original automatically labelled held-out synthetic partition is deliberately
excluded from the principal comparison.

Default inputs, resolved relative to the repository root:
    data/processed/classification_splits/train.csv
    data/processed/classification_splits/val.csv
    results/synthetic_gold_standard/data/synthetic_gold_standard.csv
    data/processed/final_real_world_test.csv

Default output:
    results/data_comparison/

The real-world file can be analysed before adjudication, but its status is
reported as provisional by default. Rerun with --real-status final after
adjudication.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd


DEFAULT_SYNTHETIC_TRAIN = Path("data/processed/classification_splits/train.csv")
DEFAULT_SYNTHETIC_VALIDATION = Path("data/processed/classification_splits/val.csv")
DEFAULT_SYNTHETIC_GOLD = Path("results/synthetic_gold_standard/data/synthetic_gold_standard.csv")
DEFAULT_REAL_WORLD = Path("data/processed/final_real_world_test.csv")
DEFAULT_OUTPUT_DIR = Path("results/data_comparison")

DATASET_ORDER = [
    "Synthetic training",
    "Synthetic validation",
    "Synthetic gold test",
    "Real-world evaluation",
]

LABEL_COLUMNS = ["outcome_type", "certainty", "temporal", "source"]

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

REQUIRED_COLUMNS = [
    "post_id",
    "post_text",
    "expectation_text",
    *LABEL_COLUMNS,
]


def find_repository_root(start: Path) -> Path:
    start = start.resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "data").exists() and (
            (candidate / "src").exists() or (candidate / "results").exists()
        ):
            return candidate
    return Path.cwd().resolve()


def resolve_path(root: Path, supplied: Path | None, default_relative: Path) -> Path:
    selected = supplied if supplied is not None else default_relative
    return selected.resolve() if selected.is_absolute() else (root / selected).resolve()


def require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")


def read_csv_with_fallback(path: Path) -> tuple[pd.DataFrame, str]:
    errors: list[str] = []
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding), encoding
        except UnicodeDecodeError as error:
            errors.append(f"{encoding}: {error}")
    raise UnicodeError(f"Unable to decode {path}. Attempts: {'; '.join(errors)}")


def canonicalize_identifier(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value).strip()
    if re.fullmatch(r"-?\d+\.0", text):
        return text[:-2]
    return text


def normalize_label(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    text = re.sub(r"[\s\-]+", "_", text.strip().casefold())
    return re.sub(r"_+", "_", text)


def normalize_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    text = text.replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def word_count(value: Any) -> int:
    text = normalize_text(value)
    return len(text.split()) if text else 0


def validate_schema(df: pd.DataFrame, dataset_name: str) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(
            f"{dataset_name} is missing required columns: {missing}. "
            f"Available columns: {sorted(df.columns)}"
        )


def prepare_dataset(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    validate_schema(df, dataset_name)
    prepared = df.copy()
    prepared["dataset"] = dataset_name
    prepared["post_id"] = prepared["post_id"].map(canonicalize_identifier)
    prepared["post_text"] = prepared["post_text"].map(normalize_text)
    prepared["expectation_text"] = prepared["expectation_text"].map(normalize_text)
    for column in LABEL_COLUMNS:
        prepared[column] = prepared[column].map(normalize_label)
    return prepared


def descriptive_statistics(series: pd.Series) -> dict[str, float | int]:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return {
            "count": 0,
            "mean": math.nan,
            "std": math.nan,
            "median": math.nan,
            "q1": math.nan,
            "q3": math.nan,
            "min": math.nan,
            "max": math.nan,
        }
    return {
        "count": int(clean.count()),
        "mean": float(clean.mean()),
        "std": float(clean.std(ddof=1)) if len(clean) > 1 else 0.0,
        "median": float(clean.median()),
        "q1": float(clean.quantile(0.25)),
        "q3": float(clean.quantile(0.75)),
        "min": float(clean.min()),
        "max": float(clean.max()),
    }


def safe_percentage(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator * 100) if denominator else 0.0


def build_dataset_summary(datasets: Mapping[str, pd.DataFrame], real_status: str) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for dataset_name in DATASET_ORDER:
        df = datasets[dataset_name]
        expectations_per_post = df.groupby("post_id", dropna=False).size()
        records.append(
            {
                "dataset": dataset_name,
                "status": real_status if dataset_name == "Real-world evaluation" else "final",
                "posts": int(df["post_id"].nunique()),
                "expectation_instances": int(len(df)),
                "mean_expectations_per_post": float(expectations_per_post.mean()),
                "median_expectations_per_post": float(expectations_per_post.median()),
                "posts_with_one_expectation": int(expectations_per_post.eq(1).sum()),
                "posts_with_multiple_expectations": int(expectations_per_post.gt(1).sum()),
                "percentage_posts_with_multiple_expectations": safe_percentage(
                    int(expectations_per_post.gt(1).sum()),
                    int(len(expectations_per_post)),
                ),
            }
        )
    return pd.DataFrame(records)


def build_text_statistics(datasets: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for dataset_name in DATASET_ORDER:
        df = datasets[dataset_name]
        post_df = df.drop_duplicates(subset=["post_id"], keep="first").copy()
        for text_unit, counts in [
            ("post", post_df["post_text"].map(word_count)),
            ("expectation", df["expectation_text"].map(word_count)),
        ]:
            records.append(
                {
                    "dataset": dataset_name,
                    "text_unit": text_unit,
                    **descriptive_statistics(counts),
                }
            )
    return pd.DataFrame(records)


def build_label_distributions(datasets: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for dataset_name in DATASET_ORDER:
        df = datasets[dataset_name]
        for dimension in LABEL_COLUMNS:
            expected_order = EXPECTED_LABELS[dimension]
            observed = list(dict.fromkeys(df[dimension].dropna().astype(str).tolist()))
            categories = [
                *expected_order,
                *[value for value in observed if value not in expected_order],
            ]
            counts = df[dimension].value_counts(dropna=False)
            total = int(len(df))
            for label in categories:
                count = int(counts.get(label, 0))
                records.append(
                    {
                        "dataset": dataset_name,
                        "dimension": dimension,
                        "label": label,
                        "count": count,
                        "percentage_within_dataset": safe_percentage(count, total),
                    }
                )
    return pd.DataFrame(records)


def build_data_quality_table(
    datasets: Mapping[str, pd.DataFrame],
    encodings: Mapping[str, str],
    real_status: str,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for dataset_name in DATASET_ORDER:
        df = datasets[dataset_name]
        for column in REQUIRED_COLUMNS:
            missing_count = int(df[column].isna().sum())
            blank_count = int(df[column].fillna("").astype(str).str.strip().eq("").sum())
            records.append(
                {
                    "dataset": dataset_name,
                    "check_type": "missing_or_blank",
                    "field": column,
                    "status": "PASS" if missing_count == 0 and blank_count == 0 else "FAIL",
                    "count": missing_count + blank_count,
                    "details": f"missing={missing_count}; blank={blank_count}",
                }
            )
        for dimension, expected in EXPECTED_LABELS.items():
            observed = set(df[dimension].dropna().astype(str))
            unexpected = sorted(observed - set(expected))
            records.append(
                {
                    "dataset": dataset_name,
                    "check_type": "valid_labels",
                    "field": dimension,
                    "status": "PASS" if not unexpected else "FAIL",
                    "count": len(unexpected),
                    "details": "unexpected=none" if not unexpected else "unexpected=" + ", ".join(unexpected),
                }
            )
        duplicate_rows = int(
            df.duplicated(subset=["post_id", "expectation_text", *LABEL_COLUMNS]).sum()
        )
        records.append(
            {
                "dataset": dataset_name,
                "check_type": "duplicate_expectation_rows",
                "field": "post_id+expectation_text+labels",
                "status": "PASS" if duplicate_rows == 0 else "FAIL",
                "count": duplicate_rows,
                "details": f"duplicate rows={duplicate_rows}",
            }
        )
        records.append(
            {
                "dataset": dataset_name,
                "check_type": "file_metadata",
                "field": "csv_encoding",
                "status": "INFO",
                "count": 0,
                "details": encodings[dataset_name],
            }
        )
        if dataset_name == "Real-world evaluation":
            records.append(
                {
                    "dataset": dataset_name,
                    "check_type": "adjudication_status",
                    "field": "real_world_labels",
                    "status": "INFO" if real_status == "provisional" else "PASS",
                    "count": 0,
                    "details": real_status,
                }
            )
    return pd.DataFrame(records)


def latex_escape(value: Any) -> str:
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


def save_latex_table(
    df: pd.DataFrame,
    path: Path,
    caption: str,
    label: str,
    longtable: bool = False,
) -> None:
    latex_df = df.copy()
    for column in latex_df.select_dtypes(include=["object", "string"]).columns:
        latex_df[column] = latex_df[column].map(latex_escape)
    latex_text = latex_df.to_latex(
        index=False,
        escape=False,
        caption=caption,
        label=label,
        na_rep="--",
        float_format=lambda value: f"{value:.3f}",
        longtable=longtable,
        multicolumn=False,
        bold_rows=False,
    )
    header = (
        "% Automatically generated by compare_final_datasets.py\n"
        "% Rerun the script rather than editing this file manually.\n\n"
    )
    path.write_text(header + latex_text, encoding="utf-8")


def save_label_distribution_pdf(
    label_distributions: pd.DataFrame,
    output_path: Path,
) -> None:
    with PdfPages(output_path) as pdf:
        for dimension in LABEL_COLUMNS:
            subset = label_distributions[label_distributions["dimension"].eq(dimension)].copy()
            pivot = subset.pivot(
                index="label",
                columns="dataset",
                values="percentage_within_dataset",
            ).fillna(0)
            pivot = pivot.reindex(EXPECTED_LABELS[dimension], fill_value=0)
            pivot = pivot.reindex(columns=DATASET_ORDER, fill_value=0)
            axis = pivot.plot(kind="bar", figsize=(11, 6))
            axis.set_title(
                f"{dimension.replace('_', ' ').title()} Distribution Across Final Datasets"
            )
            axis.set_xlabel(dimension.replace("_", " ").title())
            axis.set_ylabel("Percentage within dataset")
            axis.tick_params(axis="x", rotation=30)
            axis.legend(title="Dataset", bbox_to_anchor=(1.02, 1), loc="upper left")
            plt.tight_layout()
            pdf.savefig(bbox_inches="tight")
            plt.close()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows to report._"
    display = df.copy().fillna("--")
    headers = [str(column) for column in display.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in display.itertuples(index=False, name=None):
        cleaned = [str(value).replace("|", r"\|").replace("\n", " ") for value in row]
        lines.append("| " + " | ".join(cleaned) + " |")
    return "\n".join(lines)


def create_markdown_report(
    path: Path,
    summary: pd.DataFrame,
    text_statistics: pd.DataFrame,
    label_distributions: pd.DataFrame,
    data_quality: pd.DataFrame,
    real_status: str,
) -> None:
    sections = [
        "# Cross-Dataset Comparison Report",
        "",
        "The principal comparison includes the synthetic training split, synthetic validation split, manually curated synthetic gold-standard test set, and real-world evaluation dataset. The original automatically labelled held-out synthetic partition is not included as a principal comparison dataset.",
        "",
        f"**Real-world label status:** {real_status}",
        "",
        "## Comparative Dataset Summary",
        "",
        markdown_table(summary),
        "",
        "## Comparative Text Statistics",
        "",
        markdown_table(text_statistics),
        "",
        "## Comparative Label Distributions",
        "",
        markdown_table(label_distributions),
        "",
        "## Data-Quality Checks",
        "",
        markdown_table(data_quality),
        "",
        "## Interpretation Guidance",
        "",
        "Use dataset and text summaries in the Data chapter. Use label-distribution differences to contextualize cross-domain classifier performance in Results. Discuss distributional mismatch, minority-label support, and provisional real-world annotations as limitations in Discussion.",
    ]
    path.write_text("\n".join(sections), encoding="utf-8")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare the four principal final datasets used in the thesis."
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--synthetic-train", type=Path, default=None)
    parser.add_argument("--synthetic-validation", type=Path, default=None)
    parser.add_argument("--synthetic-gold", type=Path, default=None)
    parser.add_argument("--real-world", type=Path, default=None)
    parser.add_argument(
        "--real-status",
        choices=["provisional", "final"],
        default="provisional",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    script_location = Path(__file__).resolve().parent
    repository_root = (
        args.repo_root.resolve()
        if args.repo_root is not None
        else find_repository_root(script_location)
    )
    paths = OrderedDict(
        [
            (
                "Synthetic training",
                resolve_path(repository_root, args.synthetic_train, DEFAULT_SYNTHETIC_TRAIN),
            ),
            (
                "Synthetic validation",
                resolve_path(repository_root, args.synthetic_validation, DEFAULT_SYNTHETIC_VALIDATION),
            ),
            (
                "Synthetic gold test",
                resolve_path(repository_root, args.synthetic_gold, DEFAULT_SYNTHETIC_GOLD),
            ),
            (
                "Real-world evaluation",
                resolve_path(repository_root, args.real_world, DEFAULT_REAL_WORLD),
            ),
        ]
    )
    output_dir = resolve_path(repository_root, args.output_dir, DEFAULT_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("CROSS-DATASET COMPARISON")
    print("=" * 78)
    print(f"Repository root: {repository_root}")
    print(f"Output directory: {output_dir}")
    print(f"Real-world status: {args.real_status}")

    for dataset_name, path in paths.items():
        print(f"{dataset_name:24s}: {path}")
        require_file(path, dataset_name)

    print("\n[1/6] Loading and validating datasets...")
    datasets: OrderedDict[str, pd.DataFrame] = OrderedDict()
    encodings: dict[str, str] = {}

    for dataset_name, path in paths.items():
        raw_df, encoding = read_csv_with_fallback(path)
        prepared_df = prepare_dataset(raw_df, dataset_name)
        datasets[dataset_name] = prepared_df
        encodings[dataset_name] = encoding
        print(
            f"      {dataset_name:24s}: {len(prepared_df):4d} expectations, "
            f"{prepared_df['post_id'].nunique():3d} posts, encoding={encoding}"
        )

    print("\n[2/6] Computing comparative dataset statistics...")
    summary = build_dataset_summary(datasets, args.real_status)
    print(summary.to_string(index=False))

    print("\n[3/6] Computing comparative text statistics...")
    text_statistics = build_text_statistics(datasets)

    print("\n[4/6] Computing label distributions and data-quality checks...")
    label_distributions = build_label_distributions(datasets)
    data_quality = build_data_quality_table(datasets, encodings, args.real_status)
    failed_quality_checks = data_quality[data_quality["status"].eq("FAIL")]

    for row in data_quality.itertuples(index=False):
        if row.status in {"FAIL", "INFO"}:
            print(
                f"      [{row.status}] {row.dataset} | {row.check_type} | "
                f"{row.field}: {row.details}"
            )

    print("\n[5/6] Writing CSV, LaTeX, Markdown, and JSON outputs...")
    summary.to_csv(output_dir / "comparative_dataset_summary.csv", index=False, encoding="utf-8-sig")
    label_distributions.to_csv(output_dir / "comparative_label_distributions.csv", index=False, encoding="utf-8-sig")
    text_statistics.to_csv(output_dir / "comparative_text_statistics.csv", index=False, encoding="utf-8-sig")
    data_quality.to_csv(output_dir / "comparative_data_quality.csv", index=False, encoding="utf-8-sig")

    save_latex_table(
        summary,
        output_dir / "comparative_dataset_summary.tex",
        "Comparison of the four principal datasets used for model development and evaluation.",
        "tab:comparative-dataset-summary",
    )
    save_latex_table(
        label_distributions,
        output_dir / "comparative_label_distributions.tex",
        "Label distributions across the four principal datasets.",
        "tab:comparative-label-distributions",
        longtable=True,
    )
    save_latex_table(
        data_quality,
        output_dir / "comparative_data_quality.tex",
        "Cross-dataset data-quality and schema checks.",
        "tab:comparative-data-quality",
        longtable=True,
    )

    payload = {
        "analysis": {
            "script": Path(__file__).name,
            "analysis_time_utc": datetime.now(timezone.utc).isoformat(),
            "repository_root": str(repository_root),
            "output_directory": str(output_dir),
            "real_world_status": args.real_status,
            "principal_datasets": DATASET_ORDER,
            "excluded_principal_dataset": "Original automatically labelled synthetic held-out partition",
        },
        "inputs": {
            dataset_name: {
                "path": str(paths[dataset_name]),
                "encoding": encodings[dataset_name],
            }
            for dataset_name in DATASET_ORDER
        },
        "comparative_dataset_summary": summary.to_dict(orient="records"),
        "comparative_text_statistics": text_statistics.to_dict(orient="records"),
        "comparative_label_distributions": label_distributions.to_dict(orient="records"),
        "data_quality_checks": data_quality.to_dict(orient="records"),
        "all_required_quality_checks_passed": failed_quality_checks.empty,
    }

    (output_dir / "comparative_dataset_statistics.json").write_text(
        json.dumps(json_safe(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    create_markdown_report(
        output_dir / "comparison_report.md",
        summary,
        text_statistics,
        label_distributions,
        data_quality,
        args.real_status,
    )

    print("\n[6/6] Generating comparative label-distribution PDF...")
    save_label_distribution_pdf(
        label_distributions,
        output_dir / "label_distribution_comparison.pdf",
    )

    print("\n" + "=" * 78)
    if failed_quality_checks.empty:
        print("COMPARISON COMPLETED SUCCESSFULLY — ALL REQUIRED QUALITY CHECKS PASSED")
    else:
        print(
            "COMPARISON COMPLETED WITH "
            f"{len(failed_quality_checks)} FAILED QUALITY CHECK(S)"
        )
    if args.real_status == "provisional":
        print(
            "NOTE: Real-world label results are marked provisional. "
            "Rerun after adjudication with --real-status final."
        )
    print("=" * 78)
    print(f"Outputs saved to: {output_dir}")

    return 0 if failed_quality_checks.empty else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print("\nERROR: Cross-dataset comparison failed.", file=sys.stderr)
        print(f"Reason: {error}", file=sys.stderr)
        raise
