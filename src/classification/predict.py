"""
predict.py

Unified inference module for:
- Logistic Regression (TF-IDF)
- RoBERTa-base fine-tuned models

Supports:
- Single example prediction
- Batch prediction
- Structured output per task

No training, no evaluation, no metrics.
"""

import os
import joblib
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.classification.config import (
    TASKS,
    ROBERTA_DIR,
    LOGREG_DIR,
    MAX_LENGTH,
    LABELS,
)

# -----------------------------------------------------------------------------
# TEXT FORMAT
# -----------------------------------------------------------------------------

def build_input_text(post_text, expectation_text):
    return f"POST:\n{post_text}\n\nEXPECTATION:\n{expectation_text}"


# -----------------------------------------------------------------------------
# LABEL DECODING
# -----------------------------------------------------------------------------

def build_inverse_label_maps():
    return {
        task: {i: label for i, label in enumerate(LABELS[task])}
        for task in TASKS
    }


INVERSE_LABELS = build_inverse_label_maps()


# -----------------------------------------------------------------------------
# LOGISTIC REGRESSION LOADER
# -----------------------------------------------------------------------------

def load_logreg_models():
    models = {}

    for task in TASKS:
        model_path = os.path.join(LOGREG_DIR, task, "model.joblib")
        vectorizer_path = os.path.join(LOGREG_DIR, task, "vectorizer.joblib")

        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)

        models[task] = {
            "model": model,
            "vectorizer": vectorizer,
        }

    return models


# -----------------------------------------------------------------------------
# ROBERTA LOADER
# -----------------------------------------------------------------------------

def load_roberta_models():
    models = {}

    for task in TASKS:
        model_path = os.path.join(ROBERTA_DIR, task)

        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(model_path)

        model.eval()

        models[task] = {
            "model": model,
            "tokenizer": tokenizer,
        }

    return models


# -----------------------------------------------------------------------------
# LOGREG PREDICTION
# -----------------------------------------------------------------------------

def predict_logreg(models, text):
    results = {}

    for task in TASKS:
        model = models[task]["model"]
        vectorizer = models[task]["vectorizer"]

        X = vectorizer.transform([text])
        pred = int(model.predict(X)[0])

        label = INVERSE_LABELS[task][pred]
        results[task] = label

    return results


# -----------------------------------------------------------------------------
# ROBERTA PREDICTION
# -----------------------------------------------------------------------------

def predict_roberta(models, text):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = {}

    for task in TASKS:
        model = models[task]["model"].to(device)
        tokenizer = models[task]["tokenizer"]

        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH,
        ).to(device)

        with torch.no_grad():
            logits = model(**inputs).logits
            pred = int(torch.argmax(logits, dim=1).item())

        label = INVERSE_LABELS[task][pred]
        results[task] = label

    return results

# -----------------------------------------------------------------------------
# SINGLE PREDICTION API
# -----------------------------------------------------------------------------

class Predictor:
    """
    Unified prediction interface for thesis usage.
    """

    def __init__(self, model_type="roberta"):
        assert model_type in ["logreg", "roberta"]

        self.model_type = model_type

        if model_type == "logreg":
            self.models = load_logreg_models()
        else:
            self.models = load_roberta_models()

    def predict(self, post_text, expectation_text):
        text = build_input_text(post_text, expectation_text)

        if self.model_type == "logreg":
            return predict_logreg(self.models, text)
        else:
            return predict_roberta(self.models, text)


# -----------------------------------------------------------------------------
# BATCH PREDICTION (for analysis)
# -----------------------------------------------------------------------------

def predict_batch(predictor, df):
    """
    df must contain:
    - post_text
    - expectation_text
    """

    outputs = []

    for _, row in df.iterrows():
        pred = predictor.predict(
            row["post_text"],
            row["expectation_text"]
        )
        outputs.append(pred)

    return outputs


# -----------------------------------------------------------------------------
# EXAMPLE USAGE
# -----------------------------------------------------------------------------

if __name__ == "__main__":

    # choose model
    predictor = Predictor(model_type="roberta")
    # predictor = Predictor(model_type="logreg")

    example = predictor.predict(
        post_text="I had surgery last year and recovery was slow.",
        expectation_text="I expect a full recovery within 6 months."
    )

    print("\nPrediction:")
    print(example)