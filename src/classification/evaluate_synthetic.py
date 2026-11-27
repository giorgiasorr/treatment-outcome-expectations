"""
evaluate_synthetic.py

Runs the in-domain evaluation on the held-out synthetic test set.

This script:
- loads the trained models
- loads the synthetic test split
- computes evaluation metrics
- saves synthetic-only evaluation outputs

"""
import json
import pandas as pd
import sys

import src.classification as classification_package
# Register the old top-level package name first.
sys.modules.setdefault(
    "classification",
    classification_package,
)

import src.classification.config as classification_config  # noqa: E402
# Register config before importing features,
# because features.py imports classification.config.
sys.modules.setdefault(
    "classification.config",
    classification_config,
)

import src.classification.features as classification_features  # noqa: E402
sys.modules.setdefault(
    "classification.features",
    classification_features,
)


from src.classification.config import (  # noqa: E402
    SYNTHETIC_GOLD_PATH,
    RESULTS_DIR,
    TASKS,
    LABELS
)

from src.classification.dataset import prepare_dataframe  # noqa: E402

from src.classification.evaluate import (  # noqa: E402
    load_logreg_models,
    load_roberta_models,
    predict_logreg,
    predict_roberta,
    evaluate_predictions,
    build_per_class_table,
)

# -----------------------------------------------------------------------------
# SAVE OUTPUTS
# -----------------------------------------------------------------------------

def save_synthetic_outputs(
    results,
    per_class,
    confusion,
    model_type,
):
    """
    Saves outputs for synthetic evaluation only.
    """

    output_dir = (
        RESULTS_DIR /
        "evaluation" /
        model_type /
        "synthetic"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------------------------------------------
    # Overall metrics
    # -----------------------------------------------------------------------------

    with open(
        output_dir / "metrics.json",
        "w",
    ) as f:
        json.dump(
            results,
            f,
            indent=4,
        )

    # -----------------------------------------------------------------------------
    # Per-class metrics
    # -----------------------------------------------------------------------------

    build_per_class_table(
        per_class,
        "synthetic",
    ).to_csv(
        output_dir / "per_class_metrics.csv",
        index=False,
    )

    # -----------------------------------------------------------------------------
    # Confusion matrices
    # -----------------------------------------------------------------------------

    cm_dir = output_dir / "confusion_matrices"

    cm_dir.mkdir(
        exist_ok=True,
    )

    for task, matrix in confusion.items():

        pd.DataFrame(matrix).to_csv(
            cm_dir / f"{task}.csv",
            index=False,
        )

    print("\nSynthetic evaluation completed.")

    print("\n==============================")
    print("SYNTHETIC TEST RESULTS")
    print("==============================")

    for task in TASKS:

        print(f"\nTask: {task}")

        print(
            f"Macro F1:    {results[task]['macro_f1']:.4f}"
        )

        print(
            f"Weighted F1: {results[task]['weighted_f1']:.4f}"
        )

        print(
            f"Accuracy:    {results[task]['accuracy']:.4f}")
    
    print("\nPer-class F1 scores:")

    for task in TASKS:

        print(f"\n{task}")

        metrics = per_class[task]

        for label_id, f1 in zip(
            metrics["labels"],
            metrics["f1"],
        ):
            label_name = LABELS[task][int(label_id)]

            print(
                f"  {label_name:<20} {f1:.4f}"
            )

# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

def main(model_type="roberta"):

    print(f"Evaluating {model_type} on synthetic gold test set")

    synthetic_df = pd.read_csv(
        SYNTHETIC_GOLD_PATH,
        encoding="utf-8-sig",
    )

    synthetic_df = prepare_dataframe(
        synthetic_df
    )

    assert "input_text" in synthetic_df.columns
    assert synthetic_df["input_text"].notna().all()

    print("\nLoaded synthetic test set.")
    print(f"Number of expectations: {len(synthetic_df)}")

    print("\nTask label distributions:")

    for task in TASKS:
        print(f"{task}:")
        print(synthetic_df[task].value_counts())
        print()

    # -----------------------------------------------------------------------------
    # Load models
    # -----------------------------------------------------------------------------

    if model_type == "logreg":

        print("\nLoading Logistic Regression models...")
        models = load_logreg_models()

        print("Generating predictions...")
        predictions = predict_logreg(
            models,
            synthetic_df,
        )

    elif model_type == "roberta":

        print("\nLoading RoBERTa models...")
        models = load_roberta_models()

        print("Generating predictions...")
        predictions = predict_roberta(
            models,
            synthetic_df,
        )

    else:

        raise ValueError(
            "model_type must be 'logreg' or 'roberta'"
        )

    # -----------------------------------------------------------------------------
    # Evaluate
    # -----------------------------------------------------------------------------

    print("\nComputing evaluation metrics...")
    results, per_class, confusion = evaluate_predictions(
        predictions,
        synthetic_df,
    )

    # -----------------------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------------------

    save_synthetic_outputs(
        results,
        per_class,
        confusion,
        model_type,
    )


if __name__ == "__main__":

    main(
        model_type="logreg"   # "logreg" or "roberta"
    )