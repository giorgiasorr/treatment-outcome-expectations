"""Post-annotation analysis for the real-world expectation dataset.

Outputs agreement metrics, post-clustered bootstrap confidence intervals,
confusion/disagreement tables, dataset statistics, thesis-ready figures and
LaTeX tables, and the final classifier test CSV.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Callable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

# -----------------------------------------------------------------------------
# PATHS
# -----------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[3]

ANNOTATION_DIR = REPO_ROOT / "data" / "annotations" / "curated"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "results" / "real_world_data_annotation"

# Input annotation workbooks
DEFAULT_ANNOTATOR1 = (
    ANNOTATION_DIR / "real_world_annotation_annotator1.xlsx"
)

DEFAULT_ANNOTATOR2 = (
    ANNOTATION_DIR / "real_world_annotation_annotator2.xlsx"
)

# Adjudication files
DEFAULT_ADJUDICATED = (
    ANNOTATION_DIR / "real_world_annotation_adjudicated.xlsx"
)

DEFAULT_DISAGREEMENTS = (
    ANNOTATION_DIR / "annotation_disagreements.xlsx"
)

# Final processed evaluation dataset
DEFAULT_FINAL_OUTPUT = (
    PROCESSED_DIR / "final_real_world_test.csv"
)


TASK_LABELS = {
    "outcome_type": ["positive", "negative", "neutral"],
    "certainty": ["low", "medium", "high"],
    "temporal": ["prospective", "retrospective"],
    "source": ["professional", "personal", "self_efficacy", "social", "media", "not_specified"],
}
REQUIRED_BASE_COLUMNS = ["id", "post_id", "expectation_text"]
SUBREDDIT_CANDIDATES = ["subreddit", "sub_reddit", "community", "forum", "source_subreddit"]
SOURCE_DATASET_CANDIDATES = ["dataset_source", "data_source", "corpus", "source_dataset", "origin"]
FIGURE_DPI = 300

def parse_args():
    p = argparse.ArgumentParser(
        description="Analyse completed real-world annotation files."
    )

    p.add_argument(
        "--annotator1",
        type=Path,
        default=DEFAULT_ANNOTATOR1,
        help="Path to Annotator 1 workbook.",
    )

    p.add_argument(
        "--annotator2",
        type=Path,
        default=DEFAULT_ANNOTATOR2,
        help="Path to Annotator 2 workbook.",
    )

    p.add_argument(
        "--adjudicated",
        type=Path,
        default=None,
        help="Optional path to adjudicated annotation workbook.",
    )

    p.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory for analysis outputs.",
    )

    p.add_argument(
        "--final-output",
        type=Path,
        default=DEFAULT_FINAL_OUTPUT,
        help="Path for final_real_world_test.csv.",
    )

    p.add_argument(
        "--final-label-source",
        choices=["adjudicated", "primary"],
        default=None,
    )

    p.add_argument("--bootstrap-iterations", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--subreddit-column", type=str, default=None)
    p.add_argument("--source-dataset-column", type=str, default=None)
    p.add_argument("--top-subreddits", type=int, default=15)

    return p.parse_args()

def load_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        df = pd.read_excel(path, dtype=str)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path, dtype=str)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    df.columns = [str(c).strip() for c in df.columns]
    for c in df.columns:
        df[c] = df[c].fillna("").astype(str).str.strip().replace({"nan": "", "None": "", "<NA>": ""})
    return df


def ensure_columns(df, required, label):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{label} missing columns: {missing}")


def ensure_unique_ids(df, label):
    if df["id"].eq("").any():
        raise ValueError(f"{label} contains blank IDs")
    dups = df.loc[df["id"].duplicated(keep=False), "id"].unique().tolist()
    if dups:
        raise ValueError(f"{label} contains duplicate IDs: {dups[:20]}")


def validate_labels(df, label, allow_blank):
    issues = []
    for task, allowed in TASK_LABELS.items():
        if task not in df.columns:
            issues.append({"severity": "error", "file": label, "row": "", "task": task,
                           "issue": "missing_column", "value": "", "details": "Required column missing"})
            continue
        invalid = ~df[task].isin(allowed)
        if allow_blank:
            invalid &= df[task].ne("")
        for idx in df.index[invalid]:
            issues.append({"severity": "error", "file": label, "row": int(idx) + 2, "task": task,
                           "issue": "invalid_label", "value": df.at[idx, task],
                           "details": f"Allowed: {', '.join(allowed)}"})
    return issues


def prepare(path, label, allow_blank):
    df = load_table(path)
    ensure_columns(df, REQUIRED_BASE_COLUMNS + list(TASK_LABELS), label)
    ensure_unique_ids(df, label)
    return df, validate_labels(df, label, allow_blank)


def detect_column(df, explicit, candidates):
    if explicit:
        if explicit not in df.columns:
            raise ValueError(f"Column {explicit!r} not found")
        return explicit
    return next((c for c in candidates if c in df.columns), None)


def latex_escape(value):
    repl = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
            "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(repl.get(ch, ch) for ch in str(value))


def write_latex_table(df, path, caption, label, column_format=None, float_format: Callable[[float], str] | None = None):
    table = df.copy()
    headers = [latex_escape(c) for c in table.columns]
    column_format = column_format or ("l" + "r" * (len(headers) - 1))
    def fmt(v):
        if pd.isna(v): return "--"
        if isinstance(v, (float, np.floating)) and float_format: return float_format(float(v))
        return latex_escape(v)
    lines = [r"\begin{table}[htbp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\small", rf"\begin{{tabular}}{{{column_format}}}", r"\toprule",
             " & ".join(headers) + r" \\", r"\midrule"]
    for row in table.itertuples(index=False, name=None):
        lines.append(" & ".join(fmt(v) for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def save_json(obj, path):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def gwet_ac1(a, b, categories):
    a, b = np.asarray(a), np.asarray(b)
    n, q = len(a), len(categories)
    if n == 0: return float("nan")
    observed = float(np.mean(a == b))
    if q <= 1: return 1.0
    pooled = [(np.sum(a == c) + np.sum(b == c)) / (2.0 * n) for c in categories]
    chance = sum(p * (1 - p) for p in pooled) / (q - 1)
    return float("nan") if math.isclose(1 - chance, 0) else (observed - chance) / (1 - chance)


def calculate_metrics(frame, task, labels):
    a, b = frame[f"{task}_ann1"], frame[f"{task}_ann2"]
    if frame.empty:
        return {k: float("nan") for k in ["raw_agreement", "cohen_kappa", "gwet_ac1", "macro_f1", "weighted_f1"]} | {"n_instances": 0, "n_posts": 0}
    return {
        "n_instances": int(len(frame)), "n_posts": int(frame["post_id"].nunique()),
        "raw_agreement": float(accuracy_score(a, b)),
        "cohen_kappa": float(cohen_kappa_score(a, b, labels=list(labels))),
        "gwet_ac1": float(gwet_ac1(a, b, labels)),
        "macro_f1": float(f1_score(a, b, labels=list(labels), average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(a, b, labels=list(labels), average="weighted", zero_division=0)),
    }

def calculate_metrics_from_arrays(
    annotator1_labels,
    annotator2_labels,
    labels,
):
    """
    Calculate agreement metrics directly from NumPy arrays.

    Used internally by the bootstrap to avoid repeatedly constructing
    pandas DataFrames. The statistical definitions are identical to
    calculate_metrics().
    """

    a = np.asarray(annotator1_labels)
    b = np.asarray(annotator2_labels)

    return {
        "raw_agreement": float(
            accuracy_score(a, b)
        ),
        "cohen_kappa": float(
            cohen_kappa_score(
                a,
                b,
                labels=list(labels),
            )
        ),
        "gwet_ac1": float(
            gwet_ac1(
                a,
                b,
                labels,
            )
        ),
        "macro_f1": float(
            f1_score(
                a,
                b,
                labels=list(labels),
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                a,
                b,
                labels=list(labels),
                average="weighted",
                zero_division=0,
            )
        ),
    }

def clustered_bootstrap(
    frame,
    task,
    labels,
    iterations,
    seed,
):
    """
    Estimate 95% confidence intervals using a post-clustered bootstrap.

    Posts, rather than individual expectation instances, are sampled
    with replacement. When a post is selected, all expectation
    instances belonging to that post are retained together.

    This implementation uses NumPy arrays internally instead of
    repeatedly copying and concatenating pandas DataFrames. This makes
    the bootstrap substantially more efficient without changing the
    statistical procedure.
    """

    metric_names = [
        "raw_agreement",
        "cohen_kappa",
        "gwet_ac1",
        "macro_f1",
        "weighted_f1",
    ]

    # A meaningful clustered bootstrap requires at least two posts.
    if frame.empty or frame["post_id"].nunique() < 2:
        return {
            metric: (
                float("nan"),
                float("nan"),
            )
            for metric in metric_names
        }

    ann1_column = f"{task}_ann1"
    ann2_column = f"{task}_ann2"

    # -----------------------------------------------------------------------------
    # PRECOMPUTE POST-LEVEL CLUSTERS ONCE
    # -----------------------------------------------------------------------------
    #
    # Each element contains all expectation labels belonging to one
    # source post. These arrays are reused throughout the bootstrap,
    # avoiding thousands of DataFrame copies.

    post_clusters = []

    for _, group in frame.groupby(
        "post_id",
        sort=False,
    ):
        post_clusters.append(
            (
                group[ann1_column].to_numpy(),
                group[ann2_column].to_numpy(),
            )
        )

    n_posts = len(post_clusters)

    rng = np.random.default_rng(seed)

    bootstrap_values = {
        metric: []
        for metric in metric_names
    }

    # -----------------------------------------------------------------------------
    # BOOTSTRAP
    # -----------------------------------------------------------------------------

    for iteration in range(iterations):

        # Print progress on the first iteration and every 500
        # iterations thereafter.
        if (
            iteration == 0
            or (iteration + 1) % 500 == 0
            or iteration + 1 == iterations
        ):
            print(
                f"      Bootstrap progress: "
                f"{iteration + 1:,}/{iterations:,}",
                flush=True,
            )

        # Sample POST indices with replacement.
        sampled_indices = rng.choice(
            np.arange(n_posts),
            size=n_posts,
            replace=True,
        )

        # Collect all expectation labels belonging to the selected
        # posts. If a post is sampled more than once, its complete
        # cluster is included more than once, as required by the
        # clustered bootstrap.
        sampled_ann1 = np.concatenate(
            [
                post_clusters[index][0]
                for index in sampled_indices
            ]
        )

        sampled_ann2 = np.concatenate(
            [
                post_clusters[index][1]
                for index in sampled_indices
            ]
        )

        metrics = calculate_metrics_from_arrays(
            sampled_ann1,
            sampled_ann2,
            labels,
        )

        for metric in metric_names:
            value = metrics[metric]

            if np.isfinite(value):
                bootstrap_values[metric].append(
                    value
                )

    # -----------------------------------------------------------------------------
    # PERCENTILE 95% CONFIDENCE INTERVALS
    # -----------------------------------------------------------------------------

    confidence_intervals = {}

    for metric in metric_names:
        values = bootstrap_values[metric]

        if values:
            low, high = np.percentile(
                values,
                [2.5, 97.5],
            )

            confidence_intervals[metric] = (
                float(low),
                float(high),
            )

        else:
            confidence_intervals[metric] = (
                float("nan"),
                float("nan"),
            )

    return confidence_intervals


def merge_annotators(a1, a2):
    base = [c for c in a1.columns if c not in TASK_LABELS and c != "annotator_notes"]
    left = a1[base + list(TASK_LABELS)].rename(columns={t: f"{t}_ann1" for t in TASK_LABELS})
    right = a2[["id"] + list(TASK_LABELS)].rename(columns={t: f"{t}_ann2" for t in TASK_LABELS})
    merged = left.merge(right, on="id", how="left", validate="one_to_one", indicator=True)
    merged["included_in_annotator2_file"] = merged["_merge"].eq("both")
    return merged.drop(columns="_merge")


def overlap(merged, task):
    return merged[merged[f"{task}_ann1"].isin(TASK_LABELS[task]) & merged[f"{task}_ann2"].isin(TASK_LABELS[task])].copy()


def agreement_summary(
    merged,
    iterations,
    seed,
):
    rows = []
    detail = {}

    for i, (task, labels) in enumerate(
        TASK_LABELS.items()
    ):
        sub = overlap(
            merged,
            task,
        )

        print(
            f"\n  [{i + 1}/{len(TASK_LABELS)}] "
            f"Processing {task}",
            flush=True,
        )

        print(
            f"      Double-annotated instances: "
            f"{len(sub):,}"
        )

        print(
            f"      Unique posts: "
            f"{sub['post_id'].nunique():,}"
        )

        point = calculate_metrics(
            sub,
            task,
            labels,
        )

        print(
            f"      Raw agreement: "
            f"{point['raw_agreement']:.3f}"
        )

        print(
            f"      Cohen's kappa: "
            f"{point['cohen_kappa']:.3f}"
        )

        print(
            f"      Running {iterations:,} "
            f"post-clustered bootstrap iterations..."
        )

        cis = clustered_bootstrap(
            sub,
            task,
            labels,
            iterations,
            seed + i,
        )

        print(
            f"      Agreement 95% CI: "
            f"[{cis['raw_agreement'][0]:.3f}, "
            f"{cis['raw_agreement'][1]:.3f}]"
        )

        print(
            f"      Kappa 95% CI: "
            f"[{cis['cohen_kappa'][0]:.3f}, "
            f"{cis['cohen_kappa'][1]:.3f}]"
        )


        print(
            f"      Finished {task}.",
            flush=True,
        )

        row = {
            "task": task,
            "n_instances": point["n_instances"],
            "n_posts": point["n_posts"],
        }

        for metric in [
            "raw_agreement",
            "cohen_kappa",
            "gwet_ac1",
            "macro_f1",
            "weighted_f1",
        ]:
            row[metric] = point[metric]

            (
                row[f"{metric}_ci_low"],
                row[f"{metric}_ci_high"],
            ) = cis[metric]

        rows.append(row)

        detail[task] = {
            "labels": labels,
            "point_estimates": point,
            "bootstrap_95_ci": {
                metric: {
                    "low": low,
                    "high": high,
                }
                for metric, (
                    low,
                    high,
                ) in cis.items()
            },
        }

    return pd.DataFrame(rows), detail


def confusion_outputs(merged, csv_dir, fig_dir, tex_dir):
    for task, labels in TASK_LABELS.items():
        sub = overlap(merged, task)
        matrix = confusion_matrix(sub[f"{task}_ann1"], sub[f"{task}_ann2"], labels=labels)
        mdf = pd.DataFrame(matrix, index=[f"Ann1: {x}" for x in labels], columns=[f"Ann2: {x}" for x in labels])
        mdf.to_csv(csv_dir / f"confusion_matrix_{task}.csv", encoding="utf-8-sig")
        write_latex_table(mdf.reset_index().rename(columns={"index": "Label"}), tex_dir / f"confusion_matrix_{task}.tex",
                          f"Confusion matrix for {task.replace('_', ' ')}.", f"tab:agreement_confusion_{task}", "l" + "r" * len(labels))
        fig, ax = plt.subplots(figsize=(max(6, 1.15 * len(labels)), max(5, .95 * len(labels))))
        image = ax.imshow(matrix, aspect="auto")
        ax.set_xticks(range(len(labels)), labels=labels, rotation=35, ha="right")
        ax.set_yticks(range(len(labels)), labels=labels)
        ax.set_xlabel("Annotator 2"); ax.set_ylabel("Annotator 1")
        ax.set_title(f"Inter-annotator confusion matrix: {task.replace('_', ' ')}")
        threshold = matrix.max() / 2 if matrix.size and matrix.max() else 0
        for r in range(matrix.shape[0]):
            for c in range(matrix.shape[1]):
                kwargs = {"color": "white"} if threshold and matrix[r, c] > threshold else {}
                ax.text(c, r, str(matrix[r, c]), ha="center", va="center", **kwargs)
        fig.colorbar(image, ax=ax, label="Number of instances")
        fig.tight_layout(); fig.savefig(fig_dir / f"confusion_matrix_{task}.png", dpi=FIGURE_DPI, bbox_inches="tight"); plt.close(fig)

def disagreement_outputs(
    merged,
    csv_dir,
):
    """
    Create the adjudication workbook.

    Each row represents one disagreement on one annotation dimension.

    The workbook is intentionally long-form because the same expectation
    may have disagreements on multiple dimensions.

    If an adjudication workbook already exists, previously entered
    final_label and adjudication_notes values are preserved when the
    disagreement list is regenerated.
    """

    frames = []

    context = [
        column
        for column in [
            "id",
            "post_id",
            "post_text",
            "title",
            "expectation_text",
            "subreddit",
            "dataset_source",
        ]
        if column in merged.columns
    ]

    for task in TASK_LABELS:

        sub = overlap(
            merged,
            task,
        )

        disagreement_rows = sub[
            sub[f"{task}_ann1"]
            != sub[f"{task}_ann2"]
        ].copy()

        if disagreement_rows.empty:
            continue

        result = disagreement_rows[
            context
            + [
                f"{task}_ann1",
                f"{task}_ann2",
            ]
        ].copy()

        # Rename "task" to the more intuitive adjudication term
        # "dimension".
        result.insert(
            len(context),
            "dimension",
            task,
        )

        result = result.rename(
            columns={
                f"{task}_ann1": "annotator1_label",
                f"{task}_ann2": "annotator2_label",
            }
        )

        frames.append(result)

        # Keep the machine-readable disagreement-pair summaries
        # in the results directory.
        pairs = (
            result.groupby(
                [
                    "annotator1_label",
                    "annotator2_label",
                ]
            )
            .size()
            .reset_index(name="count")
            .sort_values(
                "count",
                ascending=False,
            )
        )

        pairs.to_csv(
            csv_dir
            / f"disagreement_pairs_{task}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    if frames:
        disagreements = pd.concat(
            frames,
            ignore_index=True,
        )

    else:
        disagreements = pd.DataFrame(
            columns=(
                context
                + [
                    "dimension",
                    "annotator1_label",
                    "annotator2_label",
                ]
            )
        )

    # -----------------------------------------------------------------------------
    # PRESERVE PREVIOUS ADJUDICATION WORK
    # -----------------------------------------------------------------------------
    #
    # This is important because rerunning the analysis after filling
    # final_label must not erase the decisions already entered.

    if DEFAULT_DISAGREEMENTS.exists():

        existing = pd.read_excel(
            DEFAULT_DISAGREEMENTS,
            dtype=str,
            engine="openpyxl",
        )

        existing.columns = [
            str(column).strip()
            for column in existing.columns
        ]

        for column in existing.columns:
            existing[column] = (
                existing[column]
                .fillna("")
                .astype(str)
                .str.strip()
            )

        required_existing_columns = {
            "id",
            "dimension",
            "final_label",
            "adjudication_notes",
        }

        if required_existing_columns.issubset(
            existing.columns
        ):

            previous_decisions = existing[
                [
                    "id",
                    "dimension",
                    "final_label",
                    "adjudication_notes",
                ]
            ].copy()

            # A single expectation may disagree on multiple dimensions,
            # but each id + dimension pair must be unique.
            duplicate_keys = (
                previous_decisions[
                    ["id", "dimension"]
                ]
                .duplicated(
                    keep=False
                )
            )

            if duplicate_keys.any():
                duplicates = (
                    previous_decisions.loc[
                        duplicate_keys,
                        [
                            "id",
                            "dimension",
                        ],
                    ]
                    .drop_duplicates()
                    .to_dict(
                        orient="records"
                    )
                )

                raise ValueError(
                    "Existing annotation_disagreements.xlsx "
                    "contains duplicate id/dimension pairs: "
                    f"{duplicates[:20]}"
                )

            disagreements = disagreements.merge(
                previous_decisions,
                on=[
                    "id",
                    "dimension",
                ],
                how="left",
                validate="one_to_one",
            )

        else:
            disagreements[
                "final_label"
            ] = ""

            disagreements[
                "adjudication_notes"
            ] = ""

    else:
        disagreements[
            "final_label"
        ] = ""

        disagreements[
            "adjudication_notes"
        ] = ""

    # Ensure blank cells remain blank rather than NaN.
    disagreements[
        "final_label"
    ] = (
        disagreements[
            "final_label"
        ]
        .fillna("")
    )

    disagreements[
        "adjudication_notes"
    ] = (
        disagreements[
            "adjudication_notes"
        ]
        .fillna("")
    )

    # -----------------------------------------------------------------------------
    # WRITE ADJUDICATION WORKBOOK
    # -----------------------------------------------------------------------------

    disagreements.to_excel(
        DEFAULT_DISAGREEMENTS,
        index=False,
        engine="openpyxl",
    )

    print(
        f"Disagreement/adjudication workbook written to: "
        f"{DEFAULT_DISAGREEMENTS}"
    )

    print(
        f"  Disagreement records: "
        f"{len(disagreements):,}"
    )

    if not disagreements.empty:
        unresolved = int(
            disagreements[
                "final_label"
            ]
            .astype(str)
            .str.strip()
            .eq("")
            .sum()
        )

        print(
            f"  Final labels still to adjudicate: "
            f"{unresolved:,}"
        )

    return disagreements

def validate_adjudication_decisions(
    disagreements,
):
    """
    Validate the completed adjudication decisions.

    Every disagreement must have exactly one final label and that label
    must belong to the allowed inventory for its annotation dimension.
    """

    required_columns = [
        "id",
        "dimension",
        "annotator1_label",
        "annotator2_label",
        "final_label",
    ]

    ensure_columns(
        disagreements,
        required_columns,
        "annotation disagreements",
    )

    duplicate_mask = disagreements[
        [
            "id",
            "dimension",
        ]
    ].duplicated(
        keep=False
    )

    if duplicate_mask.any():

        duplicate_rows = (
            disagreements.loc[
                duplicate_mask,
                [
                    "id",
                    "dimension",
                ],
            ]
            .drop_duplicates()
            .to_dict(
                orient="records"
            )
        )

        raise ValueError(
            "Adjudication workbook contains duplicate "
            "id/dimension pairs: "
            f"{duplicate_rows[:20]}"
        )

    missing_final = disagreements[
        "final_label"
    ].astype(str).str.strip().eq("")

    if missing_final.any():

        unresolved = disagreements.loc[
            missing_final,
            [
                "id",
                "dimension",
                "annotator1_label",
                "annotator2_label",
            ],
        ]

        raise ValueError(
            "Adjudication is incomplete. "
            f"{len(unresolved)} disagreement(s) still have "
            "no final_label. Complete "
            "annotation_disagreements.xlsx before running "
            "with --final-label-source adjudicated."
        )

    invalid_records = []

    for row in disagreements.itertuples(
        index=False
    ):

        dimension = str(
            row.dimension
        ).strip()

        final_label = str(
            row.final_label
        ).strip()

        if dimension not in TASK_LABELS:

            invalid_records.append(
                {
                    "id": row.id,
                    "dimension": dimension,
                    "final_label": final_label,
                    "reason": "unknown dimension",
                }
            )

            continue

        if final_label not in TASK_LABELS[
            dimension
        ]:

            invalid_records.append(
                {
                    "id": row.id,
                    "dimension": dimension,
                    "final_label": final_label,
                    "reason": (
                        "label not valid for "
                        f"{dimension}"
                    ),
                }
            )

    if invalid_records:

        raise ValueError(
            "Invalid adjudication decisions found: "
            f"{invalid_records[:20]}"
        )

def build_adjudicated_dataset(
    annotator1,
    disagreements,
):
    """
    Construct the complete adjudicated annotation dataset.

    Annotator 1 provides the full annotation structure.

    For dimensions on which the annotators agreed, the existing label
    remains unchanged.

    For disagreement cases, the label is replaced by the adjudicated
    final_label recorded in annotation_disagreements.xlsx.
    """

    validate_adjudication_decisions(
        disagreements
    )

    adjudicated = annotator1.copy()

    # Ensure stable ID lookup.
    adjudicated = adjudicated.set_index(
        "id",
        drop=False,
    )

    annotator1_ids = set(
        adjudicated["id"]
    )

    unknown_ids = sorted(
        set(
            disagreements["id"]
        )
        - annotator1_ids
    )

    if unknown_ids:
        raise ValueError(
            "Adjudication workbook contains IDs "
            "that are not present in Annotator 1: "
            f"{unknown_ids[:20]}"
        )

    # Apply one adjudicated decision at a time.
    for row in disagreements.itertuples(
        index=False
    ):

        annotation_id = str(
            row.id
        ).strip()

        dimension = str(
            row.dimension
        ).strip()

        final_label = str(
            row.final_label
        ).strip()

        adjudicated.at[
            annotation_id,
            dimension,
        ] = final_label

    adjudicated = adjudicated.reset_index(
        drop=True
    )

    # Validate the complete final label set.
    for task, allowed in TASK_LABELS.items():

        invalid = ~adjudicated[
            task
        ].isin(
            allowed
        )

        if invalid.any():

            problem_ids = (
                adjudicated.loc[
                    invalid,
                    "id",
                ]
                .tolist()
            )

            raise ValueError(
                f"Final adjudicated dataset contains "
                f"missing/invalid {task} labels: "
                f"{problem_ids[:20]}"
            )

    adjudicated[
        "final_label_source"
    ] = "adjudicated"

    return adjudicated

def build_final(
    a1,
    disagreements,
    source,
):
    """
    Build the dataset used for downstream classifier evaluation.

    Before adjudication, Annotator 1 can deliberately be used as the
    provisional label source.

    After adjudication, the completed disagreement workbook is used to
    construct the final gold-standard annotation dataset.
    """

    if source == "adjudicated":

        final = build_adjudicated_dataset(
            a1,
            disagreements,
        )

    else:

        final = a1.copy()

        final[
            "final_label_source"
        ] = "annotator1_unadjudicated"

    for task, allowed in TASK_LABELS.items():

        bad = ~final[
            task
        ].isin(
            allowed
        )

        if bad.any():

            raise ValueError(
                f"Final dataset has missing/invalid "
                f"{task}: "
                f"{final.loc[bad, 'id'].tolist()[:20]}"
            )

    return final.drop(
        columns=[
            "annotator_notes",
        ],
        errors="ignore",
    )

def infer_source(post_id):
    m = re.match(r"^(.*)_\d+$", str(post_id)); return m.group(1) if m else "unknown"


def add_source_columns(df, subreddit_col, source_col):
    out = df.copy()
    if subreddit_col:
        out["subreddit"] = out[subreddit_col].replace("", "unknown")
    if source_col:
        out["dataset_source"] = out[source_col].replace("", "unknown")
    elif "dataset_source" not in out.columns:
        out["dataset_source"] = out["post_id"].map(infer_source)
    return out


def dataset_stats(df):
    per_post = df.groupby("post_id").size()
    stats = {
        "expectation_instances": int(len(df)), "unique_posts": int(df["post_id"].nunique()),
        "posts_with_one_expectation": int((per_post == 1).sum()),
        "posts_with_multiple_expectations": int((per_post > 1).sum()),
        "maximum_expectations_in_one_post": int(per_post.max()),
        "mean_expectations_per_post": float(per_post.mean()), "median_expectations_per_post": float(per_post.median()),
        "mean_expectation_word_count": float(df["expectation_text"].str.split().str.len().mean()),
        "median_expectation_word_count": float(df["expectation_text"].str.split().str.len().median()),
        "min_expectation_word_count": int(df["expectation_text"].str.split().str.len().min()),
        "max_expectation_word_count": int(df["expectation_text"].str.split().str.len().max()),
    }
    if "subreddit" in df: stats["unique_subreddits"] = int(df["subreddit"].nunique())
    if "dataset_source" in df: stats["unique_source_datasets"] = int(df["dataset_source"].nunique())
    if "post_text" in df:
        lengths = df[["post_id", "post_text"]].drop_duplicates("post_id")["post_text"].str.split().str.len()
        stats |= {"mean_post_word_count": float(lengths.mean()), "median_post_word_count": float(lengths.median()),
                  "min_post_word_count": int(lengths.min()), "max_post_word_count": int(lengths.max())}
    return stats


def summary_table(stats):
    names = {
        "expectation_instances": "Expectation instances", "unique_posts": "Unique posts",
        "posts_with_one_expectation": "Posts with one expectation", "posts_with_multiple_expectations": "Posts with multiple expectations",
        "maximum_expectations_in_one_post": "Maximum expectations in one post", "mean_expectations_per_post": "Mean expectations per post",
        "median_expectations_per_post": "Median expectations per post", "unique_subreddits": "Unique subreddits/communities",
        "unique_source_datasets": "Unique source datasets", "mean_post_word_count": "Mean post length (words)",
        "median_post_word_count": "Median post length (words)", "min_post_word_count": "Minimum post length (words)",
        "max_post_word_count": "Maximum post length (words)", "mean_expectation_word_count": "Mean expectation length (words)",
        "median_expectation_word_count": "Median expectation length (words)", "min_expectation_word_count": "Minimum expectation length (words)",
        "max_expectation_word_count": "Maximum expectation length (words)",
    }
    return pd.DataFrame([{"Statistic": names[k], "Value": round(v, 2) if isinstance(v, float) else v} for k, v in stats.items() if k in names])


def label_distribution_outputs(df, csv_dir, fig_dir, tex_dir):
    combined = []
    for task, labels in TASK_LABELS.items():
        counts = df[task].value_counts().reindex(labels, fill_value=0); pct = counts / len(df) * 100
        dist = pd.DataFrame({"task": task, "label": labels, "count": counts.values, "percentage": pct.values}); combined.append(dist)
        dist.to_csv(csv_dir / f"label_distribution_{task}.csv", index=False, encoding="utf-8-sig")
        tex = dist[["label", "count", "percentage"]].copy(); tex.columns = ["Label", "n", "Percentage"]
        write_latex_table(tex, tex_dir / f"label_distribution_{task}.tex", f"Distribution of {task.replace('_', ' ')} labels.",
                          f"tab:real_world_{task}_distribution", "lrr", lambda x: f"{x:.1f}")
        fig, ax = plt.subplots(figsize=(7.5, 4.8)); bars = ax.bar(labels, counts.values)
        ax.set_ylabel("Number of expectation instances"); ax.set_xlabel(task.replace("_", " ").title())
        ax.set_title(f"Real-world label distribution: {task.replace('_', ' ')}"); ax.tick_params(axis="x", rotation=30)
        for bar, n, p in zip(bars, counts.values, pct.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{n}\n({p:.1f}%)", ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, max(counts.max() * 1.18, 1)); fig.tight_layout()
        fig.savefig(fig_dir / f"label_distribution_{task}.png", dpi=FIGURE_DPI, bbox_inches="tight"); plt.close(fig)
    pd.concat(combined, ignore_index=True).to_csv(csv_dir / "label_distributions_all_tasks.csv", index=False, encoding="utf-8-sig")


def category_distribution(df, column, readable, stem, csv_dir, fig_dir, tex_dir, top_n=None):
    counts = df[column].replace("", "unknown").value_counts()
    if top_n and len(counts) > top_n:
        counts = pd.concat([counts.iloc[:top_n], pd.Series({"Other": counts.iloc[top_n:].sum()})])
    dist = counts.rename_axis("category").reset_index(name="count"); dist["percentage"] = dist["count"] / len(df) * 100
    dist.to_csv(csv_dir / f"{stem}_distribution.csv", index=False, encoding="utf-8-sig")
    tex = dist.copy(); tex.columns = [readable, "n", "Percentage"]
    write_latex_table(tex, tex_dir / f"{stem}_distribution.tex", f"Distribution of real-world expectation instances by {readable.lower()}.",
                      f"tab:real_world_{stem}_distribution", "lrr", lambda x: f"{x:.1f}")
    fig, ax = plt.subplots(figsize=(8.5, max(4.8, .38 * len(dist) + 1.8))); bars = ax.barh(dist["category"], dist["count"]); ax.invert_yaxis()
    ax.set_xlabel("Number of expectation instances"); ax.set_ylabel(readable); ax.set_title(f"Real-world data by {readable.lower()}")
    for bar, n, p in zip(bars, dist["count"], dist["percentage"]): ax.text(bar.get_width(), bar.get_y()+bar.get_height()/2, f" {n} ({p:.1f}%)", va="center", fontsize=9)
    ax.set_xlim(0, max(dist["count"].max() * 1.25, 1)); fig.tight_layout(); fig.savefig(fig_dir / f"{stem}_distribution.png", dpi=FIGURE_DPI, bbox_inches="tight"); plt.close(fig)


def expectations_per_post_outputs(df, csv_dir, fig_dir, tex_dir):
    per = df.groupby("post_id").size().rename("expectation_count").reset_index(); per.to_csv(csv_dir / "expectations_per_post.csv", index=False, encoding="utf-8-sig")
    freq = per["expectation_count"].value_counts().sort_index().rename_axis("expectations_per_post").reset_index(name="posts")
    freq["percentage_of_posts"] = freq["posts"] / len(per) * 100; freq.to_csv(csv_dir / "expectations_per_post_distribution.csv", index=False, encoding="utf-8-sig")
    tex = freq.copy(); tex.columns = ["Expectations per post", "Posts", "Percentage of posts"]
    write_latex_table(tex, tex_dir / "expectations_per_post_distribution.tex", "Distribution of the number of expectation instances per post.",
                      "tab:expectations_per_post", "rrr", lambda x: f"{x:.1f}")
    fig, ax = plt.subplots(figsize=(7.2, 4.6)); bars = ax.bar(freq["expectations_per_post"].astype(str), freq["posts"])
    ax.set_xlabel("Expectation instances per post"); ax.set_ylabel("Number of posts"); ax.set_title("Expectation instances per real-world post")
    for bar, n in zip(bars, freq["posts"]): ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(), str(n), ha="center", va="bottom")
    ax.set_ylim(0, max(freq["posts"].max()*1.15, 1)); fig.tight_layout(); fig.savefig(fig_dir / "expectations_per_post_distribution.png", dpi=FIGURE_DPI, bbox_inches="tight"); plt.close(fig)


def agreement_latex(summary):
    out = pd.DataFrame(); out["Task"] = summary["task"].str.replace("_", " ").str.title(); out["n"] = summary["n_instances"]; out["Posts"] = summary["n_posts"]
    for metric, name in [("raw_agreement", "Agreement"), ("cohen_kappa", "Kappa"), ("gwet_ac1", "AC1")]:
        out[name] = summary.apply(lambda r: f"{r[metric]:.3f} [{r[f'{metric}_ci_low']:.3f}, {r[f'{metric}_ci_high']:.3f}]", axis=1)
    return out


def create_readme(out, source, iterations, seed):
    text = f"""# Real-world annotation analysis outputs

- `data/processed/final_real_world_test.csv`: final classifier test dataset
- `csv/`: machine-readable summaries, distributions, confusion matrices
- `figures/`: 300-dpi PNG figures
- `latex/`: booktabs-compatible LaTeX tables
- `json/`: complete summaries

Final label source: `{source}`

Agreement is calculated separately for each task only where both annotators supplied valid labels. Confidence intervals use {iterations} bootstrap samples clustered by `post_id` with random seed {seed}.

Include `\\usepackage{{booktabs}}` in the LaTeX preamble.
"""
    (out / "README.md").write_text(text, encoding="utf-8")


def main():
    args = parse_args()

    out = args.output_dir
    csv_dir, fig_dir, tex_dir, json_dir = out/"csv", out/"figures", out/"latex", out/"json"
    for d in [out, csv_dir, fig_dir, tex_dir, json_dir]: d.mkdir(parents=True, exist_ok=True)
    print("="*80 + "\nREAL-WORLD ANNOTATION ANALYSIS\n" + "="*80)
    print("\nInput files:")
    print(f"  Annotator 1: {args.annotator1}")
    print(f"  Annotator 2: {args.annotator2}")

    print(
        f"  Adjudication workbook: "
        f"{DEFAULT_DISAGREEMENTS}"
    )

    print(
        f"  Generated adjudicated dataset: "
        f"{DEFAULT_ADJUDICATED}"
    )

    print(f"\nResults directory: {out}")
    print(f"Final dataset path: {args.final_output}")
    print(f"Bootstrap iterations: {args.bootstrap_iterations:,}")
    print(f"Random seed: {args.seed}")

    print("\nLoading annotation workbooks...")
    a1, i1 = prepare(
        args.annotator1,
        "annotator1",
        False,
    )

    print(
        f"  Annotator 1: {len(a1):,} rows, "
        f"{a1['post_id'].nunique():,} unique posts"
    )

    a2, i2 = prepare(
        args.annotator2,
        "annotator2",
        True,
    )

    print(
        f"  Annotator 2: {len(a2):,} rows, "
        f"{a2['post_id'].nunique():,} unique posts"
    )

    issues = (
        pd.DataFrame(
            i1 + i2
        )
        if i1 + i2
        else pd.DataFrame(
            columns=[
                "severity",
                "file",
                "row",
                "task",
                "issue",
                "value",
                "details",
            ]
        )
    )

    
    issues.to_csv(out/"validation_issues.csv", index=False, encoding="utf-8-sig")
    if not issues[issues["severity"].eq("error")].empty: raise ValueError("Validation errors found; see validation_issues.csv")
    unknown = sorted(set(a2["id"]) - set(a1["id"]));
    if unknown: raise ValueError(f"Annotator 2 has unknown IDs: {unknown[:20]}")
    print("\nValidation completed successfully.")
    print("Merging annotator files...")
    merged = merge_annotators(a1, a2); merged.to_csv(csv_dir/"merged_annotator_labels.csv", index=False, encoding="utf-8-sig")
    print(f"  Merged Annotator 1 rows: {len(merged):,}")
    print(
        f"  Rows represented in Annotator 2: "
        f"{int(merged['included_in_annotator2_file'].sum()):,}"
    )

    print("\nCalculating inter-annotator agreement...")
    summary, detail = agreement_summary(merged, args.bootstrap_iterations, args.seed)
    summary.to_csv(csv_dir/"agreement_summary.csv", index=False, encoding="utf-8-sig"); save_json(detail, json_dir/"agreement_metrics.json")
    write_latex_table(agreement_latex(summary), tex_dir/"agreement_summary.tex",
                      r"Inter-annotator agreement with post-clustered bootstrap 95\% confidence intervals.",
                      "tab:inter_annotator_agreement", "lrrlll")
    confusion_outputs(merged, csv_dir, fig_dir, tex_dir); disagreements = disagreement_outputs(merged, csv_dir)

    source = args.final_label_source

    if source is None:

        raise ValueError(
            "No final label source specified. "
            "Use --final-label-source primary for a "
            "pre-adjudication run, or "
            "--final-label-source adjudicated after all "
            "final_label cells in "
            "annotation_disagreements.xlsx have been completed."
        )


    if source == "adjudicated":

        print(
            "\nConstructing final adjudicated dataset "
            "from annotation_disagreements.xlsx..."
        )


    final = build_final(
        a1,
        disagreements,
        source,
    )

    if source == "adjudicated":

        final.to_excel(
            DEFAULT_ADJUDICATED,
            index=False,
            engine="openpyxl",
        )

        print(
            f"Complete adjudicated annotation workbook "
            f"written to: {DEFAULT_ADJUDICATED}"
        )
  
    subreddit_col = detect_column(final, args.subreddit_column, SUBREDDIT_CANDIDATES)
    source_col = detect_column(final, args.source_dataset_column, SOURCE_DATASET_CANDIDATES)
    final = add_source_columns(
        final,
        subreddit_col,
        source_col,
    )

    args.final_output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    final.to_csv(
        args.final_output,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"Final classifier dataset written to: "
        f"{args.final_output}"
    )

    stats = dataset_stats(final)
    stats |= {"annotator2_rows_in_file": int(len(a2)), "annotator2_unique_posts_in_file": int(a2["post_id"].nunique()),
              "total_disagreement_records_across_tasks": int(len(disagreements)), "final_label_source": source,
              "bootstrap_iterations": int(args.bootstrap_iterations), "bootstrap_seed": int(args.seed)}
    save_json(stats, json_dir/"dataset_summary.json")
    s_table = summary_table(stats); s_table.to_csv(csv_dir/"dataset_summary.csv", index=False, encoding="utf-8-sig")
    write_latex_table(s_table, tex_dir/"dataset_summary.tex", "Summary statistics for the final real-world test dataset.", "tab:real_world_dataset_summary", "lr")
    label_distribution_outputs(final, csv_dir, fig_dir, tex_dir); expectations_per_post_outputs(final, csv_dir, fig_dir, tex_dir)
    if "subreddit" in final: category_distribution(final, "subreddit", "Subreddit/community", "subreddit", csv_dir, fig_dir, tex_dir, args.top_subreddits)
    if "dataset_source" in final: category_distribution(final, "dataset_source", "Source dataset", "dataset_source", csv_dir, fig_dir, tex_dir)
    create_readme(out, source, args.bootstrap_iterations, args.seed)
    print("Agreement sample sizes:")
    for row in summary.itertuples(index=False): print(f"  {row.task}: {row.n_instances} instances from {row.n_posts} posts")
    print(f"Final dataset: {stats['expectation_instances']} expectations, {stats['unique_posts']} posts")
    print(f"Outputs written to: {out.resolve()}")
    return 0


if __name__ == "__main__":
    try: raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr); raise
