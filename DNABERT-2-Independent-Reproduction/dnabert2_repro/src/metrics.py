# Evaluation metrics of the reproduction
"""Compute MCC, macro F1 and accuracy from classification logits."""

import numpy as np                                  # Numerical arrays and operations
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef  # Classification metrics


# Trainer metric callback
def compute_metrics(pred):
    """Return the metric dict the Hugging Face Trainer logs at every evaluation."""
    # The remote port can return logits inside a tuple; taking element zero keeps
    # the metric identical instead of failing on an unexpected container type.
    logits, labels = pred.predictions, pred.label_ids  # Class scores and ground-truth labels
    if isinstance(logits, tuple):                   # Use the first element, which holds the class scores
        logits = logits[0]
    predicted = np.argmax(logits, axis=1)           # Select the class with the highest score
    return {"matthews_correlation": float(matthews_corrcoef(labels, predicted)),
            "f1_macro": float(f1_score(labels, predicted, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(labels, predicted))}
