import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

def calculate_metrics(y, scores, threshold):
    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "auc_roc": roc_auc_score(y, scores), "average_precision": average_precision_score(y, scores),
        "accuracy": accuracy_score(y, predictions), "balanced_accuracy": balanced_accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0), "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0), "fpr": fp / (fp + tn), "fnr": fn / (fn + tp),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }

