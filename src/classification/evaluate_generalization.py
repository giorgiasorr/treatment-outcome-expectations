"""
evaluate_generalization.py

Evaluates model generalisation.

Compares:
1. Synthetic test performance (in-domain)
2. Real-world performance (out-of-domain)

Produces:
- Synthetic macro F1
- Real macro F1
- Delta F1
- Per-class metrics
- Confusion matrices
- JSON report

Run this only when real-world data is available.
"""
import json
import sys
import joblib
import torch
import pandas as pd
import numpy as np


from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

from src.classification.config import (
    TASKS,
    LABELS,
    REAL_DATA_PATH,
    SYNTHETIC_GOLD_PATH,
    LOGREG_DIR,
    ROBERTA_DIR,
    RESULTS_DIR,
    MAX_LENGTH,
)


from src.classification.dataset import prepare_dataframe


from src.classification.metrics import (  # noqa: E402
    compute_all_metrics,
    per_class_f1,
    compute_confusion_matrix,
    delta_f1,
)


# LEGACY PICKLE / JOBLIB IMPORT COMPATIBILITY
# The Logistic Regression artifacts were originally serialized
# when the classification package was imported without the
# top-level "src." prefix.
#
# When joblib unpickles those objects, it therefore looks for
# modules such as:
#
#     classification
#     classification.config
#     classification.features
#
# The aliases below map those historical module names to the
# current src.classification package. This allows the existing
# trained artifacts to be loaded without retraining them.

import src.classification as classification_package

sys.modules.setdefault(
    "classification",
    classification_package,
)

import src.classification.config as classification_config

sys.modules.setdefault(
    "classification.config",
    classification_config,
)

import src.classification.features as classification_features

sys.modules.setdefault(
    "classification.features",
    classification_features,
)

# -----------------------------------------------------------------------------
# DATA LOADING
# -----------------------------------------------------------------------------


def load_dataset(path):
    """
    Loads a labeled dataset and creates unified input_text.
    """

    df = pd.read_csv(
        path,
        encoding="utf-8-sig",
    )

    df = prepare_dataframe(df)

    assert "input_text" in df.columns
    assert df["input_text"].notna().all()

    return df



def load_synthetic_test():
    """
    Loads the manually validated synthetic gold-standard dataset.
    """

    return load_dataset(SYNTHETIC_GOLD_PATH)



# -----------------------------------------------------------------------------
# MODEL LOADING
# -----------------------------------------------------------------------------


def load_logreg_models():

    models = {}


    for task in TASKS:

        task_dir = LOGREG_DIR / task


        models[task] = {

            "model":
                joblib.load(
                    task_dir / "model.joblib"
                ),

            "vectorizer":
                joblib.load(
                    task_dir / "vectorizer.joblib"
                )
        }


    return models




def load_roberta_models():

    models = {}


    for task in TASKS:


        model_path = ROBERTA_DIR / task


        tokenizer = AutoTokenizer.from_pretrained(
            model_path
        )


        model = AutoModelForSequenceClassification.from_pretrained(
            model_path
        )


        model.eval()


        models[task] = {

            "model": model,

            "tokenizer": tokenizer
        }


    return models



# -----------------------------------------------------------------------------
# PREDICTIONS
# -----------------------------------------------------------------------------


def predict_logreg(models, df):

    predictions = {}


    for task in TASKS:


        model = models[task]["model"]

        vectorizer = models[task]["vectorizer"]


        X = vectorizer.transform(
            df["input_text"]
        )


        predictions[task] = model.predict(X)


    return predictions




def predict_roberta(models, df):


    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


    predictions = {}


    texts = df["input_text"].tolist()


    for task in TASKS:


        model = models[task]["model"].to(device)

        tokenizer = models[task]["tokenizer"]


        task_predictions = []


        for text in texts:


            inputs = tokenizer(
                text,
                truncation=True,
                padding=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(device)



            with torch.no_grad():

                logits = model(**inputs).logits


                pred = torch.argmax(
                    logits,
                    dim=1
                ).item()


            task_predictions.append(pred)



        predictions[task] = np.array(
            task_predictions
        )


    return predictions



# -----------------------------------------------------------------------------
# METRICS
# -----------------------------------------------------------------------------


def encode_labels(y, task):

    mapping = {
        label:i
        for i, label in enumerate(
            LABELS[task]
        )
    }


    return [
        mapping[label]
        for label in y
    ]

def encode_predictions(predictions, task):
    """
    Standardize model predictions as integer class IDs.

    Logistic Regression returns string labels.
    RoBERTa returns integer class IDs.
    """

    mapping = {
        label: i
        for i, label in enumerate(LABELS[task])
    }

    predictions = np.asarray(predictions)

    if predictions.dtype.kind in {"U", "S", "O"}:
        return np.array(
            [mapping[label] for label in predictions],
            dtype=int,
        )

    return predictions.astype(int)


def evaluate_predictions(predictions, dataset):

    results = {}
    per_class = {}
    confusion = {}

    for task in TASKS:

        y_true = encode_labels(
            dataset[task].tolist(),
            task
        )
        y_pred = encode_predictions(
            predictions[task],
            task,
        )

        task_labels = list(
            range(len(LABELS[task]))
        )

        results[task] = compute_all_metrics(
            y_true,
            y_pred,
            labels=task_labels,
        )

        per_class[task] = per_class_f1(
            y_true,
            y_pred,
            labels=task_labels,
        )

        confusion[task] = compute_confusion_matrix(
            y_true,
            y_pred,
            labels=task_labels,
        )


    return results, per_class, confusion



# -----------------------------------------------------------------------------
# GENERALISATION TABLE
# -----------------------------------------------------------------------------


def build_generalisation_table(
    synthetic_results,
    real_results
):


    rows = []


    for task in TASKS:


        synth_f1 = (
            synthetic_results[task]["macro_f1"]
        )


        real_f1 = (
            real_results[task]["macro_f1"]
        )



        rows.append(
            {

                "task": task,

                "synthetic_macro_f1":
                    round(synth_f1,4),


                "real_macro_f1":
                    round(real_f1,4),


                "delta_f1":
                    round(
                        delta_f1(
                            synth_f1,
                            real_f1
                        ),
                        4
                    )
            }
        )


    return pd.DataFrame(rows)

# -----------------------------------------------------------------------------
# PER CLASS TABLE
# -----------------------------------------------------------------------------


def build_per_class_table(
    per_class_results,
    split_name
):

    rows = []


    for task in TASKS:

        metrics = per_class_results[task]


        for i, label in enumerate(
            metrics["labels"]
        ):

            rows.append(
                {
                    "task": task,
                    "split": split_name,
                    "class": LABELS[task][i],
                    "precision": metrics["precision"][i],
                    "recall": metrics["recall"][i],
                    "f1": metrics["f1"][i],
                    "support": metrics["support"][i],
                }
            )


    return pd.DataFrame(rows)

# -----------------------------------------------------------------------------
# SAVE RESULTS
# -----------------------------------------------------------------------------


def save_results(
    synthetic_results,
    real_results,
    synthetic_pc,
    real_pc,
    synthetic_cm,
    real_cm,
    model_type
):
    """
    Saves generalisation evaluation outputs.

    Produces:
    - synthetic vs real macro F1 table
    - per-class metrics for both splits
    - confusion matrices for both splits
    - JSON summary report
    """

    output_dir = (
        RESULTS_DIR /
        "evaluation" /
        model_type /
        "generalisation"
    )


    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Generalisation table
    table = build_generalisation_table(
        synthetic_results,
        real_results
    )


    table.to_csv(
        output_dir /
        "generalisation_table.csv",
        index=False
    )


    # Per-class metrics

    synthetic_per_class = build_per_class_table(
        synthetic_pc,
        "synthetic"
    )

    real_per_class = build_per_class_table(
        real_pc,
        "real"
    )


    synthetic_per_class.to_csv(
        output_dir /
        "per_class_synthetic.csv",
        index=False
    )


    real_per_class.to_csv(
        output_dir /
        "per_class_real.csv",
        index=False
    )


    # Confusion matrices
    cm_dir = (
        output_dir /
        "confusion_matrices"
    )

    synthetic_cm_dir = cm_dir / "synthetic"
    real_cm_dir = cm_dir / "real"


    synthetic_cm_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    real_cm_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    for task, matrix in synthetic_cm.items():

        pd.DataFrame(matrix).to_csv(
            synthetic_cm_dir /
            f"{task}.csv",
            index=False
        )


    for task, matrix in real_cm.items():

        pd.DataFrame(matrix).to_csv(
            real_cm_dir /
            f"{task}.csv",
            index=False
        )


    # JSON report
    report = {

        "synthetic": synthetic_results,

        "real": real_results,

        "generalisation":
            table.to_dict(
                orient="records"
            )
    }


    with open(
        output_dir /
        "generalisation_report.json",
        "w"
    ) as f:

        json.dump(
            report,
            f,
            indent=4
        )


    print(
        "\nGeneralisation outputs saved."
    )



# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------


def main(model_type="roberta"):


    print(
        f"Evaluating generalisation: {model_type}"
    )


    # Load datasets

    synthetic_df = load_synthetic_test()

    real_df = load_dataset(
        REAL_DATA_PATH
    )


    print("\nDatasets loaded")

    print(f"Synthetic gold test size: {len(synthetic_df)}")
    print(f"Real dataset size: {len(real_df)}")


    print("\nSynthetic label distributions:")

    for task in TASKS:
        print(f"\n{task}")
        print(
            synthetic_df[task].value_counts()
        )


    print("\nReal label distributions:")

    for task in TASKS:
        print(f"\n{task}")
        print(
            real_df[task].value_counts()
        )

    # Load models

    print("\nLoading models...")

    if model_type == "logreg":

        models = load_logreg_models()

        synthetic_pred = predict_logreg(
            models,
            synthetic_df
        )

        real_pred = predict_logreg(
            models,
            real_df
        )


    elif model_type == "roberta":

        models = load_roberta_models()

        synthetic_pred = predict_roberta(
            models,
            synthetic_df
        )

        real_pred = predict_roberta(
            models,
            real_df
        )


    else:

        raise ValueError(
            "model_type must be logreg or roberta"
        )



    synthetic_results, synthetic_pc, synthetic_cm = evaluate_predictions(
        synthetic_pred,
        synthetic_df
    )


    real_results, real_pc, real_cm = evaluate_predictions(
        real_pred,
        real_df
    )

    print("Predictions generated.")

    print("\n==============================")
    print("SYNTHETIC TEST RESULTS")
    print("==============================")


    for task in TASKS:

        print(f"\n{task}")

        print(
            f"Macro F1:    {synthetic_results[task]['macro_f1']:.4f}"
        )

        print(
            f"Weighted F1: {synthetic_results[task]['weighted_f1']:.4f}"
        )

        print(
            f"Accuracy:    {synthetic_results[task]['accuracy']:.4f}"
        )



    print("\n==============================")
    print("REAL WORLD RESULTS")
    print("==============================")


    for task in TASKS:

        print(f"\n{task}")

        print(
            f"Macro F1:    {real_results[task]['macro_f1']:.4f}"
        )

        print(
            f"Weighted F1: {real_results[task]['weighted_f1']:.4f}"
        )

        print(
            f"Accuracy:    {real_results[task]['accuracy']:.4f}"
        )
    
    print("\n==============================")
    print("PER CLASS F1 DROP")
    print("==============================")


    for task in TASKS:

        print(f"\nTask: {task}")

        print("\nSynthetic:")

        for label_id, f1 in zip(
            synthetic_pc[task]["labels"],
            synthetic_pc[task]["f1"],
        ):
            label_name = LABELS[task][int(label_id)]

            print(
                f"{label_name}: {f1:.4f}"
            )

        print("\nReal:")

        for label_id, f1 in zip(
            real_pc[task]["labels"],
            real_pc[task]["f1"],
        ):
            label_name = LABELS[task][int(label_id)]

            print(
                f"{label_name}: {f1:.4f}"
            )
            
    save_results(
        synthetic_results,
        real_results,
        synthetic_pc,
        real_pc,
        synthetic_cm,
        real_cm,
        model_type
    )

    print("\n==============================")
    print("GENERALISATION TABLE")
    print("==============================")


    table = build_generalisation_table(
        synthetic_results,
        real_results
    )


    print(table.to_string(index=False))



if __name__ == "__main__":


    main(
        model_type="logreg" #logreg or roberta 
    )