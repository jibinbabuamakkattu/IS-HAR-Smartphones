"""Shared metric code, used identically for every model (colloquium section 6).

Keeping this in one module is the point: every model's reported number goes
through the same formula, so comparisons are fair.
"""

from dataclasses import dataclass

import numpy as np

from src.data.load import ACTIVITY_NAMES

ACTIVITY_LABELS = sorted(ACTIVITY_NAMES.keys())  # [1..6]


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Rows = true label, columns = predicted label, ordered 1..6."""
    n = len(ACTIVITY_LABELS)
    cm = np.zeros((n, n), dtype=int)
    for i, true_label in enumerate(ACTIVITY_LABELS):
        for j, pred_label in enumerate(ACTIVITY_LABELS):
            cm[i, j] = int(np.sum((y_true == true_label) & (y_pred == pred_label)))
    return cm


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


def precision_recall_f1(y_true: np.ndarray, y_pred: np.ndarray, label: int) -> tuple[float, float, float]:
    tp = int(np.sum((y_true == label) & (y_pred == label)))
    fp = int(np.sum((y_true != label) & (y_pred == label)))
    fn = int(np.sum((y_true == label) & (y_pred != label)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1_scores = [precision_recall_f1(y_true, y_pred, label)[2] for label in ACTIVITY_LABELS]
    return float(np.mean(f1_scores))


def joint_sitting_standing_recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R_joint from colloquium section 4.2: correct Sitting+Standing windows over all
    actual Sitting+Standing windows. Mislabeling Sitting<->Standing counts as
    wrong (not pooled into one binary class)."""
    sitting, standing = 4, 5
    mask = np.isin(y_true, [sitting, standing])
    correct = np.sum((y_true[mask] == y_pred[mask]))
    total = int(np.sum(mask))
    return float(correct) / total if total > 0 else 0.0


def mean_and_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return mean, std


@dataclass
class EvalResult:
    accuracy: float
    macro_f1: float
    r_joint: float
    confusion: np.ndarray
    per_class: dict  # label -> (precision, recall, f1)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> EvalResult:
    per_class = {label: precision_recall_f1(y_true, y_pred, label) for label in ACTIVITY_LABELS}
    return EvalResult(
        accuracy=accuracy(y_true, y_pred),
        macro_f1=macro_f1(y_true, y_pred),
        r_joint=joint_sitting_standing_recall(y_true, y_pred),
        confusion=confusion_matrix(y_true, y_pred),
        per_class=per_class,
    )
