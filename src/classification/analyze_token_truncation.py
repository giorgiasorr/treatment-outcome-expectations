"""
analyze_token_truncation.py

Diagnostic analysis of RoBERTa input lengths and truncation.

Purpose
-------
The classification input has the form:

    POST:
    {post_text}

    EXPECTATION:
    {expectation_text}

RoBERTa is trained/evaluated with:

    tokenizer(..., truncation=True, max_length=256)

Because the expectation span is appended after the complete post, long
inputs may cause some or all of the appended expectation to be removed
by right-side truncation.

Importantly, expectation_text is also an exact span originating from
post_text. Therefore, even when the separately appended EXPECTATION
segment is truncated, the original occurrence of the expectation inside
the POST segment may still remain visible to the model.

This script quantifies both issues using the same tokenizer and
MAX_LENGTH configured for the classification experiments.

Datasets analysed
-----------------
1. Synthetic training split
2. Synthetic validation split
3. Synthetic human-validated gold test set
4. Final adjudicated real-world evaluation dataset

Outputs
-------
results/classification/token_truncation/

    token_truncation_summary.csv
    token_truncation_summary.json
    token_length_statistics.csv
    affected_instances.csv
    overlength_inputs.csv
    all_instance_token_diagnostics.csv
    terminal_output.txt

The script DOES NOT modify source data, model checkpoints, or
evaluation outputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from src.classification.config import (
    PROJECT_ROOT,
    SPLIT_DIR,
    SYNTHETIC_GOLD_PATH,
    REAL_DATA_PATH,
    ROBERTA_MODEL_NAME,
    MAX_LENGTH,
)

from src.classification.dataset import (
    build_input_text,
)


# -----------------------------------------------------------------------------
# PATHS
# -----------------------------------------------------------------------------

TRAIN_PATH = SPLIT_DIR / "train.csv"
VAL_PATH = SPLIT_DIR / "val.csv"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "classification"
    / "token_truncation"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# -----------------------------------------------------------------------------
# DATASET DEFINITIONS
# -----------------------------------------------------------------------------

DATASETS = {
    "synthetic_train": TRAIN_PATH,
    "synthetic_validation": VAL_PATH,
    "synthetic_gold_test": SYNTHETIC_GOLD_PATH,
    "real_world_final": REAL_DATA_PATH,
}


# -----------------------------------------------------------------------------
# LOGGING
# -----------------------------------------------------------------------------

class Tee:
    """
    Print simultaneously to the terminal and a text file.
    """

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


# -----------------------------------------------------------------------------
# DATA LOADING
# -----------------------------------------------------------------------------

def require_file(
    path: Path,
    description: str,
) -> None:
    """
    Raise a clear error when an expected input file is missing.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Missing {description}: {path}"
        )


def load_dataset(
    name: str,
    path: Path,
) -> pd.DataFrame:
    """
    Load one classification dataset and construct the exact model input.

    Train/validation splits normally already contain input_text.
    Gold and real-world files are reconstructed using the same
    build_input_text() function used by the classification pipeline.
    """

    require_file(
        path,
        name,
    )

    df = pd.read_csv(path)

    required = {
        "post_text",
        "expectation_text",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} is missing required columns: "
            f"{sorted(missing)}"
        )

    df = df.copy()

    # Always reconstruct the classifier input using the actual
    # source-of-truth function from dataset.py.
    df["input_text_diagnostic"] = df.apply(
        build_input_text,
        axis=1,
    )

    # If input_text already exists, verify that it matches.
    if "input_text" in df.columns:

        saved = (
            df["input_text"]
            .fillna("")
            .astype(str)
        )

        rebuilt = (
            df["input_text_diagnostic"]
            .fillna("")
            .astype(str)
        )

        mismatch = saved != rebuilt

        print(
            f"  Existing input_text mismatches: "
            f"{int(mismatch.sum()):,}"
        )

        if mismatch.any():
            print(
                "  WARNING: saved input_text differs from the "
                "current build_input_text() representation."
            )
            print(
                "  Diagnostic calculations will use the rebuilt "
                "representation from dataset.py."
            )

    return df


# -----------------------------------------------------------------------------
# EXPECTATION CHARACTER LOCATION
# -----------------------------------------------------------------------------

def expectation_character_span(
    input_text: str,
    expectation_text: str,
) -> tuple[int, int]:
    """
    Locate the explicitly appended expectation in the classifier input.

    We locate the final EXPECTATION section rather than searching for
    expectation_text globally, because the same text may also occur
    inside the original POST section.
    """

    marker = "EXPECTATION:\n"

    marker_position = input_text.rfind(marker)

    if marker_position == -1:
        raise ValueError(
            "Could not locate EXPECTATION marker in input_text."
        )

    expectation_start = (
        marker_position
        + len(marker)
    )

    expectation_end = (
        expectation_start
        + len(expectation_text)
    )

    actual_text = input_text[
        expectation_start:expectation_end
    ]

    if actual_text != expectation_text:
        raise ValueError(
            "Appended expectation span could not be aligned with "
            "the constructed classifier input."
        )

    return (
        expectation_start,
        expectation_end,
    )


def original_expectation_character_spans(
    input_text: str,
    post_text: str,
    expectation_text: str,
) -> list[tuple[int, int]]:
    """
    Find every exact occurrence of expectation_text inside the POST
    portion of the classifier input.

    Character spans are returned relative to the complete input_text.
    """

    post_marker = "POST:\n"
    expectation_marker = "\n\nEXPECTATION:\n"

    post_start = input_text.find(
        post_marker
    )

    if post_start == -1:
        raise ValueError(
            "Could not locate POST marker in input_text."
        )

    post_start += len(
        post_marker
    )

    post_end = input_text.find(
        expectation_marker,
        post_start,
    )

    if post_end == -1:
        raise ValueError(
            "Could not locate EXPECTATION marker in input_text."
        )

    actual_post = input_text[
        post_start:post_end
    ]

    if actual_post != post_text:
        raise ValueError(
            "POST section does not match post_text."
        )

    spans = []

    search_from = 0

    while True:

        position = actual_post.find(
            expectation_text,
            search_from,
        )

        if position == -1:
            break

        start = (
            post_start
            + position
        )

        end = (
            start
            + len(expectation_text)
        )

        spans.append(
            (
                start,
                end,
            )
        )

        # Continue searching in case the same exact span
        # occurs more than once in the post.
        search_from = (
            position
            + 1
        )

    return spans


# -----------------------------------------------------------------------------
# TOKEN UTILITIES
# -----------------------------------------------------------------------------

def get_overlapping_token_indices(
    offsets,
    char_start: int,
    char_end: int,
) -> list[int]:
    """
    Return token indices whose character offsets overlap a given
    character span.
    """

    token_indices = []

    for token_index, (
        token_start,
        token_end,
    ) in enumerate(offsets):

        # Special tokens normally have offset (0, 0).
        if token_start == token_end:
            continue

        overlaps = (
            token_start < char_end
            and token_end > char_start
        )

        if overlaps:
            token_indices.append(
                token_index
            )

    return token_indices


def classify_token_visibility(
    token_indices: list[int],
    retained_indices: set[int],
) -> tuple[str, int, int]:
    """
    Determine whether a span is intact, partially truncated, or
    completely truncated.

    Returns:
        status,
        n_tokens_total,
        n_tokens_retained
    """

    total = len(
        token_indices
    )

    if total == 0:
        return (
            "not_found",
            0,
            0,
        )

    retained = sum(
        token_index in retained_indices
        for token_index in token_indices
    )

    if retained == total:

        status = "intact"

    elif retained == 0:

        status = "completely_truncated"

    else:

        status = "partially_truncated"

    return (
        status,
        total,
        retained,
    )


# -----------------------------------------------------------------------------
# TOKEN-LEVEL DIAGNOSTICS
# -----------------------------------------------------------------------------

def analyze_instance(
    tokenizer,
    dataset_name: str,
    row_number: int,
    row: pd.Series,
) -> dict:
    """
    Analyze one classifier input without truncating it first.

    The analysis considers separately:

    1. The appended EXPECTATION segment.
    2. The original occurrence of expectation_text inside POST.

    This allows us to determine whether the model still saw the target
    expectation even when its separately appended copy was truncated.
    """

    input_text = str(
        row["input_text_diagnostic"]
    )

    post_text = str(
        row["post_text"]
    ).strip()

    expectation_text = str(
        row["expectation_text"]
    ).strip()

    # -----------------------------------------------------------------------------
    # APPENDED EXPECTATION CHARACTER SPAN
    # -----------------------------------------------------------------------------

    (
        expectation_start,
        expectation_end,
    ) = expectation_character_span(
        input_text,
        expectation_text,
    )

    # -----------------------------------------------------------------------------
    # ORIGINAL EXPECTATION OCCURRENCE(S) INSIDE POST
    # -----------------------------------------------------------------------------

    original_spans = (
        original_expectation_character_spans(
            input_text,
            post_text,
            expectation_text,
        )
    )

    # -----------------------------------------------------------------------------
    # TOKENIZE WITHOUT TRUNCATION
    # -----------------------------------------------------------------------------

    encoding = tokenizer(
        input_text,
        add_special_tokens=True,
        truncation=False,
        return_offsets_mapping=True,
    )

    input_ids = encoding[
        "input_ids"
    ]

    offsets = encoding[
        "offset_mapping"
    ]

    total_tokens = len(
        input_ids
    )

    exceeds_max_length = (
        total_tokens > MAX_LENGTH
    )

    tokens_removed = max(
        0,
        total_tokens - MAX_LENGTH,
    )

    # -----------------------------------------------------------------------------
    # DETERMINE WHICH TOKEN INDICES WOULD SURVIVE
    # -----------------------------------------------------------------------------

    truncation_side = (
        tokenizer.truncation_side
    )

    if not exceeds_max_length:

        retained_indices = set(
            range(total_tokens)
        )

    elif truncation_side == "right":

        retained_indices = set(
            range(MAX_LENGTH)
        )

    elif truncation_side == "left":

        retained_indices = set(
            range(
                total_tokens - MAX_LENGTH,
                total_tokens,
            )
        )

    else:
        raise ValueError(
            f"Unexpected tokenizer truncation side: "
            f"{truncation_side}"
        )

    # -----------------------------------------------------------------------------
    # APPENDED EXPECTATION VISIBILITY
    # -----------------------------------------------------------------------------

    expectation_token_indices = (
        get_overlapping_token_indices(
            offsets,
            expectation_start,
            expectation_end,
        )
    )

    (
        expectation_status,
        n_expectation_tokens,
        retained_expectation_tokens,
    ) = classify_token_visibility(
        expectation_token_indices,
        retained_indices,
    )

    if n_expectation_tokens == 0:
        raise ValueError(
            "Tokenizer produced no tokens aligned to the "
            "appended expectation span."
        )

    truncated_expectation_tokens = (
        n_expectation_tokens
        - retained_expectation_tokens
    )

    input_truncated_expectation_intact = (
        exceeds_max_length
        and expectation_status == "intact"
    )

    # -----------------------------------------------------------------------------
    # ORIGINAL EXPECTATION VISIBILITY INSIDE POST
    # -----------------------------------------------------------------------------

    original_expectation_occurrences = len(
        original_spans
    )

    original_expectation_status = (
        "not_found_in_post"
    )

    best_original_total = 0
    best_original_retained = 0

    # If the same expectation occurs multiple times inside the post,
    # use the occurrence with the greatest retained proportion.
    for (
        original_start,
        original_end,
    ) in original_spans:

        original_token_indices = (
            get_overlapping_token_indices(
                offsets,
                original_start,
                original_end,
            )
        )

        (
            current_status,
            current_total,
            current_retained,
        ) = classify_token_visibility(
            original_token_indices,
            retained_indices,
        )

        if current_total == 0:
            continue

        current_proportion = (
            current_retained
            / current_total
        )

        if best_original_total == 0:

            choose_current = True

        else:

            best_proportion = (
                best_original_retained
                / best_original_total
            )

            choose_current = (
                current_proportion
                > best_proportion
            )

        if choose_current:

            best_original_total = (
                current_total
            )

            best_original_retained = (
                current_retained
            )

            original_expectation_status = (
                current_status
            )

    original_expectation_tokens_truncated = (
        best_original_total
        - best_original_retained
    )

    # -----------------------------------------------------------------------------
    # EFFECTIVE EXPECTATION VISIBILITY
    # -----------------------------------------------------------------------------
    #
    # This combines the appended copy and the original copy inside POST.
    #
    # The key question is whether at least one COMPLETE copy of the
    # expectation remains visible after truncation.

    if expectation_status == "intact":

        effective_expectation_visibility = (
            "appended_expectation_intact"
        )

        full_expectation_visible = True

    elif original_expectation_status == "intact":

        effective_expectation_visibility = (
            "append_truncated_but_original_intact"
        )

        full_expectation_visible = True

    elif (
        original_expectation_status
        == "partially_truncated"
    ):

        effective_expectation_visibility = (
            "append_truncated_original_partial"
        )

        full_expectation_visible = False

    else:

        effective_expectation_visibility = (
            "expectation_not_fully_visible"
        )

        full_expectation_visible = False

    # -----------------------------------------------------------------------------
    # IDENTIFIERS
    # -----------------------------------------------------------------------------

    annotation_id = (
        row.get("id", "")
        if pd.notna(
            row.get("id", "")
        )
        else ""
    )

    post_id = (
        row.get("post_id", "")
        if pd.notna(
            row.get("post_id", "")
        )
        else ""
    )

    # -----------------------------------------------------------------------------
    # RESULT
    # -----------------------------------------------------------------------------

    return {
        "dataset":
            dataset_name,

        "row_number":
            row_number,

        "id":
            annotation_id,

        "post_id":
            post_id,

        # Sequence length
        "total_tokens":
            total_tokens,

        "max_length":
            MAX_LENGTH,

        "exceeds_max_length":
            exceeds_max_length,

        "tokens_removed":
            tokens_removed,

        # Appended expectation
        "expectation_tokens_total":
            n_expectation_tokens,

        "expectation_tokens_retained":
            retained_expectation_tokens,

        "expectation_tokens_truncated":
            truncated_expectation_tokens,

        "expectation_status":
            expectation_status,

        "input_truncated_expectation_intact":
            input_truncated_expectation_intact,

        # Original expectation inside post
        "original_expectation_occurrences":
            original_expectation_occurrences,

        "original_expectation_tokens_total":
            best_original_total,

        "original_expectation_tokens_retained":
            best_original_retained,

        "original_expectation_tokens_truncated":
            original_expectation_tokens_truncated,

        "original_expectation_status":
            original_expectation_status,

        # Effective visibility
        "effective_expectation_visibility":
            effective_expectation_visibility,

        "full_expectation_visible":
            full_expectation_visible,

        # Text statistics
        "post_word_count":
            len(
                post_text.split()
            ),

        "expectation_word_count":
            len(
                expectation_text.split()
            ),

        "expectation_text":
            expectation_text,

        "input_text":
            input_text,
    }


# -----------------------------------------------------------------------------
# DATASET ANALYSIS
# -----------------------------------------------------------------------------

def analyze_dataset(
    tokenizer,
    dataset_name: str,
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Analyze every instance in one dataset.
    """

    print()
    print("=" * 70)
    print(
        dataset_name.upper()
    )
    print("=" * 70)

    print(
        f"Instances: {len(df):,}"
    )

    rows = []

    for row_number, (
        _,
        row,
    ) in enumerate(
        df.iterrows(),
        start=1,
    ):

        result = analyze_instance(
            tokenizer=tokenizer,
            dataset_name=dataset_name,
            row_number=row_number,
            row=row,
        )

        rows.append(
            result
        )

    result_df = pd.DataFrame(
        rows
    )

    n = len(
        result_df
    )

    exceeds = int(
        result_df[
            "exceeds_max_length"
        ].sum()
    )

    partial = int(
        (
            result_df[
                "expectation_status"
            ]
            == "partially_truncated"
        ).sum()
    )

    complete = int(
        (
            result_df[
                "expectation_status"
            ]
            == "completely_truncated"
        ).sum()
    )

    affected = (
        partial
        + complete
    )

    intact_despite_input_truncation = int(
        result_df[
            "input_truncated_expectation_intact"
        ].sum()
    )

    full_visible = int(
        result_df[
            "full_expectation_visible"
        ].sum()
    )

    not_fully_visible = (
        n
        - full_visible
    )

    # -----------------------------------------------------------------------------
    # BASIC TRUNCATION RESULTS
    # -----------------------------------------------------------------------------

    print(
        f"Inputs > {MAX_LENGTH} tokens: "
        f"{exceeds:,} "
        f"({100 * exceeds / n:.2f}%)"
    )

    print(
        "Inputs truncated but appended "
        "expectation remains intact: "
        f"{intact_despite_input_truncation:,} "
        f"({100 * intact_despite_input_truncation / n:.2f}%)"
    )

    print(
        "Appended expectation partially truncated: "
        f"{partial:,} "
        f"({100 * partial / n:.2f}%)"
    )

    print(
        "Appended expectation completely truncated: "
        f"{complete:,} "
        f"({100 * complete / n:.2f}%)"
    )

    print(
        "Any appended expectation truncation: "
        f"{affected:,} "
        f"({100 * affected / n:.2f}%)"
    )

    # -----------------------------------------------------------------------------
    # ORIGINAL EXPECTATION VISIBILITY
    # -----------------------------------------------------------------------------

    print()
    print(
        "Original expectation inside POST:"
    )

    original_counts = (
        result_df[
            "original_expectation_status"
        ]
        .value_counts(
            dropna=False
        )
    )

    print(
        original_counts.to_string()
    )

    # -----------------------------------------------------------------------------
    # EFFECTIVE VISIBILITY
    # -----------------------------------------------------------------------------

    print()
    print(
        "Effective expectation visibility:"
    )

    effective_counts = (
        result_df[
            "effective_expectation_visibility"
        ]
        .value_counts(
            dropna=False
        )
    )

    print(
        effective_counts.to_string()
    )

    print()

    print(
        "At least one complete expectation copy visible: "
        f"{full_visible:,}/{n:,} "
        f"({100 * full_visible / n:.2f}%)"
    )

    print(
        "No complete expectation copy visible: "
        f"{not_fully_visible:,}/{n:,} "
        f"({100 * not_fully_visible / n:.2f}%)"
    )

    # -----------------------------------------------------------------------------
    # TOKEN LENGTHS
    # -----------------------------------------------------------------------------

    print()

    print(
        f"Median token length: "
        f"{result_df['total_tokens'].median():.1f}"
    )

    print(
        f"Mean token length: "
        f"{result_df['total_tokens'].mean():.1f}"
    )

    print(
        f"Maximum token length: "
        f"{result_df['total_tokens'].max():,}"
    )

    return result_df


# -----------------------------------------------------------------------------
# SUMMARY TABLES
# -----------------------------------------------------------------------------

def build_summary(
    diagnostics: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create one summary row per dataset.
    """

    rows = []

    for dataset_name, group in (
        diagnostics.groupby(
            "dataset",
            sort=False,
        )
    ):

        n = len(
            group
        )

        exceeds = int(
            group[
                "exceeds_max_length"
            ].sum()
        )

        appended_partial = int(
            (
                group[
                    "expectation_status"
                ]
                == "partially_truncated"
            ).sum()
        )

        appended_complete = int(
            (
                group[
                    "expectation_status"
                ]
                == "completely_truncated"
            ).sum()
        )

        appended_affected = (
            appended_partial
            + appended_complete
        )

        intact_truncated_input = int(
            group[
                "input_truncated_expectation_intact"
            ].sum()
        )

        original_intact = int(
            (
                group[
                    "original_expectation_status"
                ]
                == "intact"
            ).sum()
        )

        original_partial = int(
            (
                group[
                    "original_expectation_status"
                ]
                == "partially_truncated"
            ).sum()
        )

        original_complete = int(
            (
                group[
                    "original_expectation_status"
                ]
                == "completely_truncated"
            ).sum()
        )

        appended_lost_original_intact = int(
            (
                group[
                    "effective_expectation_visibility"
                ]
                == "append_truncated_but_original_intact"
            ).sum()
        )

        appended_lost_original_partial = int(
            (
                group[
                    "effective_expectation_visibility"
                ]
                == "append_truncated_original_partial"
            ).sum()
        )

        no_full_copy = int(
            (
                ~group[
                    "full_expectation_visible"
                ]
            ).sum()
        )

        full_copy_visible = (
            n
            - no_full_copy
        )

        rows.append(
            {
                "dataset":
                    dataset_name,

                "n_instances":
                    n,

                "inputs_over_max_length":
                    exceeds,

                "inputs_over_max_length_pct":
                    100 * exceeds / n,

                # Appended EXPECTATION section
                "appended_expectation_partially_truncated":
                    appended_partial,

                "appended_expectation_partially_truncated_pct":
                    100 * appended_partial / n,

                "appended_expectation_completely_truncated":
                    appended_complete,

                "appended_expectation_completely_truncated_pct":
                    100 * appended_complete / n,

                "any_appended_expectation_truncation":
                    appended_affected,

                "any_appended_expectation_truncation_pct":
                    100 * appended_affected / n,

                "truncated_input_appended_expectation_intact":
                    intact_truncated_input,

                # Original occurrence in POST
                "original_expectation_intact":
                    original_intact,

                "original_expectation_partially_truncated":
                    original_partial,

                "original_expectation_completely_truncated":
                    original_complete,

                # Combined visibility
                "append_truncated_but_original_intact":
                    appended_lost_original_intact,

                "append_truncated_original_partial":
                    appended_lost_original_partial,

                "full_expectation_copy_visible":
                    full_copy_visible,

                "full_expectation_copy_visible_pct":
                    100 * full_copy_visible / n,

                "no_full_expectation_copy_visible":
                    no_full_copy,

                "no_full_expectation_copy_visible_pct":
                    100 * no_full_copy / n,

                # Token statistics
                "mean_tokens":
                    group[
                        "total_tokens"
                    ].mean(),

                "std_tokens":
                    group[
                        "total_tokens"
                    ].std(),

                "median_tokens":
                    group[
                        "total_tokens"
                    ].median(),

                "q1_tokens":
                    group[
                        "total_tokens"
                    ].quantile(0.25),

                "q3_tokens":
                    group[
                        "total_tokens"
                    ].quantile(0.75),

                "min_tokens":
                    group[
                        "total_tokens"
                    ].min(),

                "max_tokens":
                    group[
                        "total_tokens"
                    ].max(),
            }
        )

    return pd.DataFrame(
        rows
    )


def build_length_statistics(
    diagnostics: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compact descriptive statistics table for token lengths.
    """

    rows = []

    for dataset_name, group in (
        diagnostics.groupby(
            "dataset",
            sort=False,
        )
    ):

        values = group[
            "total_tokens"
        ]

        rows.append(
            {
                "dataset":
                    dataset_name,

                "n":
                    len(values),

                "mean":
                    values.mean(),

                "std":
                    values.std(),

                "median":
                    values.median(),

                "q1":
                    values.quantile(0.25),

                "q3":
                    values.quantile(0.75),

                "minimum":
                    values.min(),

                "maximum":
                    values.max(),
            }
        )

    return pd.DataFrame(
        rows
    )


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

def main() -> int:

    log_path = (
        OUTPUT_DIR
        / "terminal_output.txt"
    )

    with open(
        log_path,
        "w",
        encoding="utf-8",
    ) as log_file:

        original_stdout = (
            sys.stdout
        )

        sys.stdout = Tee(
            original_stdout,
            log_file,
        )

        try:

            print("=" * 80)
            print(
                "ROBERTA TOKEN TRUNCATION DIAGNOSTIC"
            )
            print("=" * 80)

            print()

            print(
                f"Repository root: "
                f"{PROJECT_ROOT}"
            )

            print(
                f"Output directory: "
                f"{OUTPUT_DIR}"
            )

            print()

            print(
                f"Tokenizer/model: "
                f"{ROBERTA_MODEL_NAME}"
            )

            print(
                f"Maximum sequence length: "
                f"{MAX_LENGTH}"
            )

            print()

            print(
                "Loading tokenizer..."
            )

            tokenizer = (
                AutoTokenizer.from_pretrained(
                    ROBERTA_MODEL_NAME
                )
            )

            print(
                f"Tokenizer class: "
                f"{tokenizer.__class__.__name__}"
            )

            print(
                f"Truncation side: "
                f"{tokenizer.truncation_side}"
            )

            print(
                f"Padding side: "
                f"{tokenizer.padding_side}"
            )

            print()

            print(
                "Input datasets:"
            )

            for name, path in (
                DATASETS.items()
            ):

                print(
                    f"  {name}: "
                    f"{path}"
                )

            # -----------------------------------------------------------------------------
            # LOAD + ANALYZE
            # -----------------------------------------------------------------------------

            all_diagnostics = []

            for name, path in (
                DATASETS.items()
            ):

                print()

                print(
                    f"Loading {name}..."
                )

                df = load_dataset(
                    name,
                    path,
                )

                print(
                    f"  Loaded rows: "
                    f"{len(df):,}"
                )

                diagnostics = (
                    analyze_dataset(
                        tokenizer,
                        name,
                        df,
                    )
                )

                all_diagnostics.append(
                    diagnostics
                )

            diagnostics_df = pd.concat(
                all_diagnostics,
                ignore_index=True,
            )

            # -----------------------------------------------------------------------------
            # SUMMARIES
            # -----------------------------------------------------------------------------

            summary_df = (
                build_summary(
                    diagnostics_df
                )
            )

            length_df = (
                build_length_statistics(
                    diagnostics_df
                )
            )

            # Rows where appended expectation was truncated.
            affected_df = diagnostics_df[
                diagnostics_df[
                    "expectation_status"
                ].isin(
                    [
                        "partially_truncated",
                        "completely_truncated",
                    ]
                )
            ].copy()

            # Every input exceeding MAX_LENGTH.
            overlength_df = diagnostics_df[
                diagnostics_df[
                    "exceeds_max_length"
                ]
            ].copy()

            # Particularly important subset:
            # no complete expectation copy remains visible.
            no_full_expectation_df = diagnostics_df[
                ~diagnostics_df[
                    "full_expectation_visible"
                ]
            ].copy()

            # -----------------------------------------------------------------------------
            # SAVE PATHS
            # -----------------------------------------------------------------------------

            diagnostics_path = (
                OUTPUT_DIR
                / "all_instance_token_diagnostics.csv"
            )

            summary_path = (
                OUTPUT_DIR
                / "token_truncation_summary.csv"
            )

            summary_json_path = (
                OUTPUT_DIR
                / "token_truncation_summary.json"
            )

            lengths_path = (
                OUTPUT_DIR
                / "token_length_statistics.csv"
            )

            affected_path = (
                OUTPUT_DIR
                / "affected_instances.csv"
            )

            overlength_path = (
                OUTPUT_DIR
                / "overlength_inputs.csv"
            )

            no_full_expectation_path = (
                OUTPUT_DIR
                / "no_full_expectation_visible.csv"
            )

            # -----------------------------------------------------------------------------
            # SAVE FILES
            # -----------------------------------------------------------------------------

            diagnostics_df.to_csv(
                diagnostics_path,
                index=False,
                encoding="utf-8-sig",
            )

            summary_df.to_csv(
                summary_path,
                index=False,
                encoding="utf-8-sig",
            )

            length_df.to_csv(
                lengths_path,
                index=False,
                encoding="utf-8-sig",
            )

            affected_df.to_csv(
                affected_path,
                index=False,
                encoding="utf-8-sig",
            )

            overlength_df.to_csv(
                overlength_path,
                index=False,
                encoding="utf-8-sig",
            )

            no_full_expectation_df.to_csv(
                no_full_expectation_path,
                index=False,
                encoding="utf-8-sig",
            )

            with open(
                summary_json_path,
                "w",
                encoding="utf-8",
            ) as f:

                json.dump(
                    {
                        "model":
                            ROBERTA_MODEL_NAME,

                        "max_length":
                            MAX_LENGTH,

                        "truncation_side":
                            tokenizer.truncation_side,

                        "datasets":
                            summary_df.to_dict(
                                orient="records"
                            ),
                    },
                    f,
                    indent=2,
                )

            # -----------------------------------------------------------------------------
            # FINAL TERMINAL TABLE
            # -----------------------------------------------------------------------------

            print()
            print("=" * 80)
            print(
                "FINAL TRUNCATION SUMMARY"
            )
            print("=" * 80)

            display_columns = [
                "dataset",
                "n_instances",
                "inputs_over_max_length",
                "inputs_over_max_length_pct",
                "appended_expectation_completely_truncated",
                "append_truncated_but_original_intact",
                "no_full_expectation_copy_visible",
                "no_full_expectation_copy_visible_pct",
                "median_tokens",
                "max_tokens",
            ]

            print(
                summary_df[
                    display_columns
                ].to_string(
                    index=False,
                    float_format=lambda x: (
                        f"{x:.2f}"
                    ),
                )
            )

            print()
            print("=" * 80)
            print(
                "ANALYSIS COMPLETED SUCCESSFULLY"
            )
            print("=" * 80)

            print(
                f"Summary:       "
                f"{summary_path}"
            )

            print(
                f"JSON report:   "
                f"{summary_json_path}"
            )

            print(
                f"Token stats:   "
                f"{lengths_path}"
            )

            print(
                f"Append affected:"
                f" {affected_path}"
            )

            print(
                f"Overlength:    "
                f"{overlength_path}"
            )

            print(
                f"No full copy:  "
                f"{no_full_expectation_path}"
            )

            print(
                f"All rows:      "
                f"{diagnostics_path}"
            )

            print(
                f"Terminal log:  "
                f"{log_path}"
            )

        finally:

            sys.stdout = (
                original_stdout
            )

    return 0


if __name__ == "__main__":
    sys.exit(
        main()
    )