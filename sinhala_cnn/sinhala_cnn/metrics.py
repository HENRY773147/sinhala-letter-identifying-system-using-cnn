"""Metrics shared by training and the dashboard (scikit-learn only, no torch)."""
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def summarise(y_true, probs, classes):
    y_true = np.asarray(y_true)
    pred = probs.argmax(1)
    idx = list(range(len(classes)))
    top3 = np.argsort(-probs, axis=1)[:, :3]
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", labels=idx, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted", labels=idx, zero_division=0)),
        "top3_accuracy": float(np.mean([t in row for t, row in zip(y_true, top3)])),
        "report": classification_report(y_true, pred, labels=idx, target_names=classes,
                                        output_dict=True, zero_division=0),
        "cm": confusion_matrix(y_true, pred, labels=idx),
        "pred": pred,
    }
