"""Focused test of Challenge A (dependence between observations / subject
leakage), per colloquium §2.3 and the Final Exam's "focused test of the
dataset challenge" requirement.

Runs the SVM's cross-validation twice, within the 21 training subjects only
(no test-set access needed):
  1. Random window-level K-fold (ignores subject identity - what a naive
     split would do).
  2. Subject-grouped K-fold (this project's actual protocol).

The accuracy gap between the two is direct, executed evidence of how much a
naive split would have inflated the score, caused by the dataset's 50%
window overlap and repeated-subject movement patterns (colloquium §2.3,
Challenge A).

Usage:
    python -m src.experiments.leakage_test
"""

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data.load import load_har
from src.evaluate import accuracy

REPO_ROOT = Path(__file__).resolve().parents[2]
N_FOLDS = 5
SEED = 42
# Fixed C/gamma for this test: the point is to isolate the effect of the
# split strategy, not to re-run a grid search per fold type.
FIXED_C = 10.0
FIXED_GAMMA = "scale"


def _make_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(C=FIXED_C, gamma=FIXED_GAMMA, kernel="rbf")),
    ])


def _run_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray | None, grouped: bool) -> list[float]:
    if grouped:
        splitter = GroupKFold(n_splits=N_FOLDS)
        splits = splitter.split(X, y, groups=groups)
    else:
        splitter = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        splits = splitter.split(X, y)

    scores = []
    for train_idx, val_idx in splits:
        pipe = _make_pipeline()
        pipe.fit(X[train_idx], y[train_idx])
        pred = pipe.predict(X[val_idx])
        scores.append(accuracy(y[val_idx], pred))
    return scores


def main():
    data_root = REPO_ROOT / "data" / "UCI HAR Dataset"
    train, _test = load_har(data_root)

    random_scores = _run_cv(train.features, train.labels, groups=None, grouped=False)
    grouped_scores = _run_cv(train.features, train.labels, groups=train.subjects, grouped=True)

    result = {
        "random_window_level_kfold": {
            "fold_accuracies": random_scores,
            "mean_accuracy": float(np.mean(random_scores)),
        },
        "subject_grouped_kfold": {
            "fold_accuracies": grouped_scores,
            "mean_accuracy": float(np.mean(grouped_scores)),
        },
        "leakage_gap": float(np.mean(random_scores) - np.mean(grouped_scores)),
        "n_folds": N_FOLDS,
        "fixed_C": FIXED_C,
        "fixed_gamma": FIXED_GAMMA,
    }

    out_path = REPO_ROOT / "reports" / "leakage_test_result.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))

    print(json.dumps(result, indent=2))
    print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()
