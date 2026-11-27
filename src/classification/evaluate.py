"""
evaluate.py

Central evaluation engine for classification experiments.

Supports:
- Logistic Regression + TF-IDF
- RoBERTa fine-tuned models

Evaluates:
1. Synthetic test set (in-domain)
2. Real-world dataset (out-of-domain)

Produces:
- Macro F1
- Weighted F1
- Accuracy
- Delta F1
- Per-class metrics
- Confusion matrices
- JSON report
"""

import json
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
    LOGREG_DIR,
    ROBERTA_DIR,
    RESULTS_DIR,
    MAX_LENGTH,
    PROCESSED_DIR
)

from src.classification.dataset import prepare_dataframe

from src.classification.metrics import (
    compute_all_metrics,
    per_class_f1,
    compute_confusion_matrix,
    delta_f1,
)


# -----------------------------------------------------------------------------
# DATA LOADING
# -----------------------------------------------------------------------------

def load_dataset(path):

    df = pd.read_csv(path)

    df = prepare_dataframe(df)

    return df



# -----------------------------------------------------------------------------
# MODEL LOADING
# -----------------------------------------------------------------------------

def load_logreg_models():

    models = {}

    for task in TASKS:

        task_dir = LOGREG_DIR / task

        model_path = task_dir / "model.joblib"
        vectorizer_path = task_dir / "vectorizer.joblib"

        models[task] = {
            "model": joblib.load(model_path),
            "vectorizer": joblib.load(vectorizer_path),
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
            "tokenizer": tokenizer,
        }

    return models



# -----------------------------------------------------------------------------
# PREDICTION FUNCTIONS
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
        "cuda" if torch.cuda.is_available()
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
# METRIC EVALUATION
# -----------------------------------------------------------------------------

def encode_labels(y, task):
    mapping = {
        label:i
        for i,label in enumerate(LABELS[task])
    }

    return [
        mapping[label]
        for label in y
    ]

def encode_predictions(predictions, task):
    """
    Convert string predictions to integer label IDs.

    Logistic Regression predicts the original string labels,
    while RoBERTa predicts integer class IDs.
    """

    mapping = {
        label: i
        for i, label in enumerate(LABELS[task])
    }

    predictions = np.asarray(predictions)

    # Logistic Regression: string labels
    if predictions.dtype.kind in {"U", "S", "O"}:
        return np.array(
            [mapping[label] for label in predictions],
            dtype=int,
        )

    # RoBERTa: already integer IDs
    return predictions.astype(int)

def evaluate_predictions(
    predictions,
    dataset
):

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


    return (
        results,
        per_class,
        confusion
    )



# -----------------------------------------------------------------------------
# GENERALISATION TABLE
# -----------------------------------------------------------------------------

def build_generalization_table(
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
                "synthetic_macro_f1": round(
                    synth_f1,4
                ),
                "real_macro_f1": round(
                    real_f1,4
                ),
                "delta_f1": round(
                    delta_f1(
                        synth_f1,
                        real_f1
                    ),
                    4
                ),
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
# SAVE OUTPUTS
# -----------------------------------------------------------------------------

def save_outputs(
    synthetic_results,
    real_results,
    synthetic_pc,
    real_pc,
    synthetic_cm,
    real_cm,
    model_type
):

    output_dir = (
        RESULTS_DIR /
        "evaluation" /
        model_type
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    # Generalisation table

    gen = build_generalization_table(
        synthetic_results,
        real_results
    )

    gen.to_csv(
        output_dir /
        "generalization_table.csv",
        index=False
    )


    # Per-class tables

    build_per_class_table(
        synthetic_pc,
        "synthetic"
    ).to_csv(
        output_dir /
        "per_class_synthetic.csv",
        index=False
    )


    build_per_class_table(
        real_pc,
        "real"
    ).to_csv(
        output_dir /
        "per_class_real.csv",
        index=False
    )


    # Confusion matrices

    cm_dir = (
        output_dir /
        "confusion_matrices"
    )

    cm_dir.mkdir(
        exist_ok=True
    )


    for task, matrix in synthetic_cm.items():

        pd.DataFrame(matrix).to_csv(
            cm_dir /
            f"{task}_synthetic.csv",
            index=False
        )


    for task, matrix in real_cm.items():

        pd.DataFrame(matrix).to_csv(
            cm_dir /
            f"{task}_real.csv",
            index=False
        )


    # JSON report

    report = {

        "synthetic": synthetic_results,

        "real": real_results,

        "generalization":
            gen.to_dict(
                orient="records"
            )
    }


    with open(
        output_dir /
        "full_report.json",
        "w"
    ) as f:

        json.dump(
            report,
            f,
            indent=4
        )


    print(
        "Evaluation completed."
    )



# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

def main(model_type="roberta"):

    print(
        f"Evaluating {model_type}"
    )


    synthetic_df = pd.read_csv(
    PROCESSED_DIR / "synthetic_test_gold.csv"
    )

    synthetic_df = prepare_dataframe(
        synthetic_df
    )

    real_df = load_dataset(
        REAL_DATA_PATH
    )


    if model_type == "logreg":

        models = load_logreg_models()

        synth_pred = predict_logreg(
            models,
            synthetic_df
        )

        real_pred = predict_logreg(
            models,
            real_df
        )


    elif model_type == "roberta":

        models = load_roberta_models()

        synth_pred = predict_roberta(
            models,
            synthetic_df
        )

        real_pred = predict_roberta(
            models,
            real_df
        )


    else:

        raise ValueError(
            "model_type must be 'logreg' or 'roberta'"
        )


    synth_results, synth_pc, synth_cm = evaluate_predictions(
        synth_pred,
        synthetic_df
    )


    real_results, real_pc, real_cm = evaluate_predictions(
        real_pred,
        real_df
    )


    save_outputs(
        synth_results,
        real_results,
        synth_pc,
        real_pc,
        synth_cm,
        real_cm,
        model_type
    )



if __name__ == "__main__":

    # change here when needed:
    main(
        model_type="roberta" #"logreg" or "roberta"
    )