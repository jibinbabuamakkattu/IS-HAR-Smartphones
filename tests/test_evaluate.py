"""Cross-check our metric code against scikit-learn, and reproduce the
colloquium's worked example (Anguita et al. 2013, Table 4, Standing)."""

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from src.evaluate import (
    accuracy,
    joint_sitting_standing_recall,
    macro_f1,
    mean_and_std,
    precision_recall_f1,
)


def _synthetic_labels(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y_true = rng.integers(1, 7, size=n)
    y_pred = y_true.copy()
    flip_idx = rng.choice(n, size=n // 4, replace=False)
    y_pred[flip_idx] = rng.integers(1, 7, size=len(flip_idx))
    return y_true, y_pred


def test_accuracy_matches_sklearn():
    y_true, y_pred = _synthetic_labels()
    ours = accuracy(y_true, y_pred)
    expected = float(np.mean(y_true == y_pred))
    assert np.isclose(ours, expected)


def test_precision_recall_f1_match_sklearn_per_label():
    y_true, y_pred = _synthetic_labels()
    for label in range(1, 7):
        precision, recall, f1 = precision_recall_f1(y_true, y_pred, label)
        sk_precision = precision_score(y_true, y_pred, labels=[label], average="micro", zero_division=0)
        sk_recall = recall_score(y_true, y_pred, labels=[label], average="micro", zero_division=0)
        sk_f1 = f1_score(y_true, y_pred, labels=[label], average="micro", zero_division=0)
        assert np.isclose(precision, sk_precision)
        assert np.isclose(recall, sk_recall)
        assert np.isclose(f1, sk_f1)


def test_macro_f1_matches_sklearn():
    y_true, y_pred = _synthetic_labels()
    ours = macro_f1(y_true, y_pred)
    expected = f1_score(y_true, y_pred, labels=list(range(1, 7)), average="macro", zero_division=0)
    assert np.isclose(ours, expected)


def test_anguita_standing_worked_example():
    """Colloquium section 6.2: TP=518, FP=57, FN=14 for Standing -> precision ~0.901,
    recall ~0.974. Reconstruct a label array with exactly these counts."""
    standing, sitting = 5, 4
    other = 1  # any non-Sitting/Standing label used as a stand-in "other activity"

    y_true = []
    y_pred = []
    # 518 true positives: true Standing, predicted Standing
    y_true += [standing] * 518
    y_pred += [standing] * 518
    # 57 false positives: true Sitting, predicted Standing
    y_true += [sitting] * 57
    y_pred += [standing] * 57
    # 14 false negatives: true Standing, predicted Sitting
    y_true += [standing] * 14
    y_pred += [sitting] * 14
    # padding true negatives so the arrays aren't degenerate
    y_true += [other] * 10
    y_pred += [other] * 10

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    precision, recall, _ = precision_recall_f1(y_true, y_pred, standing)
    assert np.isclose(precision, 518 / 575, atol=1e-9)
    assert np.isclose(recall, 518 / 532, atol=1e-9)
    assert round(precision, 3) == 0.901
    assert round(recall, 3) == 0.974


def test_joint_sitting_standing_recall_penalizes_cross_confusion():
    sitting, standing, other = 4, 5, 1
    y_true = np.array([sitting, sitting, standing, standing, other])
    # one Sitting correct, one Sitting predicted as Standing (wrong, not pooled away)
    y_pred = np.array([sitting, standing, standing, sitting, other])
    r_joint = joint_sitting_standing_recall(y_true, y_pred)
    # 2 correct out of 4 actual Sitting/Standing windows
    assert np.isclose(r_joint, 0.5)


def test_mean_and_std_worked_example():
    mean, std = mean_and_std([0.91, 0.93, 0.89])
    assert np.isclose(mean, 0.91)
    assert np.isclose(std, 0.02, atol=0.001)
