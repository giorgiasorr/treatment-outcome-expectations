"""Train one RoBERTa classifier for each expectation-schema dimension.

The models are trained on the synthetic training split, selected using the
synthetic validation split, and saved for subsequent evaluation.
"""

import os
import random
import numpy as np
import torch
import json

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, accuracy_score

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)

from torch.nn import CrossEntropyLoss

from src.classification.dataset import build_dataset
from src.classification.config import ( 
    ROBERTA_MODEL_NAME,
    MAX_LENGTH,
    BATCH_SIZE,
    LEARNING_RATE,
    NUM_EPOCHS,
    EARLY_STOPPING_PATIENCE,
    SEED,
    TASKS,
    LABELS,
    ROBERTA_DIR
)

# -----------------------------------------------------------------------------
# SEEDING 
# -----------------------------------------------------------------------------

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(SEED)

# -----------------------------------------------------------------------------
# VALIDATION METRICS
# -----------------------------------------------------------------------------

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=-1)

    return {
        "macro_f1": f1_score(
            labels,
            predictions,
            average="macro"
        ),
        "accuracy": accuracy_score(
            labels,
            predictions
        ),
    }

# -----------------------------------------------------------------------------
# DATASET
# -----------------------------------------------------------------------------

class ExpectationDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# -----------------------------------------------------------------------------
# TRAINER WITH CLASS WEIGHTS
# -----------------------------------------------------------------------------

class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(
    self,
    model,
    inputs,
    return_outputs=False,
    num_items_in_batch=None,):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        weights = None
        if self.class_weights is not None:
            weights = self.class_weights.to(logits.device)

        loss_fct = CrossEntropyLoss(weight=weights)
        loss = loss_fct(logits, labels)

        return (loss, outputs) if return_outputs else loss


# -----------------------------------------------------------------------------
# LABEL ENCODING
# -----------------------------------------------------------------------------

def get_label_map(task):
    return {label: i for i, label in enumerate(LABELS[task])}


def encode_labels(df, task, label_map):
    return df[task].map(label_map).values


# -----------------------------------------------------------------------------
# TRAIN SINGLE TASK
# -----------------------------------------------------------------------------

def train_task(task, train_df, val_df):

    print(f"\n===== TRAINING {task} =====\n")

    tokenizer = AutoTokenizer.from_pretrained(ROBERTA_MODEL_NAME)

    label_map = get_label_map(task)
    num_labels = len(label_map)

    train_labels = encode_labels(train_df, task, label_map)
    val_labels = encode_labels(val_df, task, label_map)

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(num_labels),
        y=train_labels,
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float)

    train_ds = ExpectationDataset(train_df["input_text"].tolist(), train_labels, tokenizer)
    val_ds = ExpectationDataset(val_df["input_text"].tolist(), val_labels, tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        ROBERTA_MODEL_NAME,
        num_labels=num_labels,
    )

    output_dir = os.path.join(ROBERTA_DIR, task)

    args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=NUM_EPOCHS,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="eval_macro_f1",
        greater_is_better=True,
        fp16=True,
        logging_dir=os.path.join(output_dir, "logs"),
        save_total_limit=2,
        report_to="none",
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        class_weights=class_weights,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=EARLY_STOPPING_PATIENCE
            )
        ],
)

    trainer.train()

    # save model
    trainer.save_model(output_dir)

    tokenizer.save_pretrained(output_dir)

    with open(os.path.join(output_dir, "label_map.json"), "w") as f:
        json.dump(label_map, f, indent=2)

    
    print(f"Finished {task}")

# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

def main():

    print("Loading data...")


    train_df, val_df, _, _ = build_dataset()

    print(f"Train={len(train_df)} | Val={len(val_df)}")

    for task in TASKS:
        train_task(task, train_df, val_df)

    print("\nALL TASKS COMPLETED")


if __name__ == "__main__":
    main()
