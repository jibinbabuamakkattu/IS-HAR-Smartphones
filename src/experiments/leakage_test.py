"""Focused test of Challenge A (dependence between observations / subject
leakage), per colloquium section 2.3 and the Final Exam's "focused test of the
dataset challenge" requirement.

Runs cross-validation twice, within the 21 training subjects only (no
test-set access needed), for BOTH the SVM and the TCN-GRU baseline:
  1. Random window-level K-fold (ignores subject identity - what a naive
     split would do).
  2. Subject-grouped K-fold (this project's actual protocol).

The accuracy gap between the two is direct, executed evidence of how much a
naive split would have inflated the score, caused by the dataset's 50%
window overlap and repeated-subject movement patterns (colloquium section 2.3,
Challenge A). Run on both model types (reviewed and requested: confirm the
effect isn't an SVM-specific artifact) to show it affects the neural model
too, not only the classical one.

Each condition uses the SAME fixed hyperparameters/architecture - the point
is to isolate the split-strategy variable alone, not to also vary tuning
between conditions (reviewed and confirmed before running).

Usage:
    python -m src.experiments.leakage_test
"""

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data.load import load_har
from src.data.normalize import apply_channel_stats, fit_channel_stats
from src.evaluate import accuracy
from src.models.tcn_gru_baseline import TCNGRUBaseline
from src.training import train_baseline

REPO_ROOT = Path(__file__).resolve().parents[2]
N_FOLDS = 5
SEED = 42
# Fixed C/gamma for the SVM test: the point is to isolate the effect of the
# split strategy, not to re-run a grid search per fold type.
FIXED_C = 10.0
FIXED_GAMMA = "scale"
# Fixed, modest epoch count for the TCN-GRU leakage test: this is a
# supplementary confirmation, not the main CV stage, so it uses far fewer
# epochs than the 100-epoch CV ceiling to keep its cost small (10 runs here
# vs. the CV stage's 20) while still letting this small model converge
# enough to show the gap. Documented here rather than silently reused from
# the CV stage's ceiling.
TCN_GRU_LEAKAGE_EPOCHS = 20


def _make_svm_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(C=FIXED_C, gamma=FIXED_GAMMA, kernel="rbf")),
    ])


def _fold_splits(n_samples: int, groups: np.ndarray | None, grouped: bool):
    if grouped:
        splitter = GroupKFold(n_splits=N_FOLDS)
        return list(splitter.split(np.zeros((n_samples, 1)), groups=groups))
    splitter = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    return list(splitter.split(np.zeros((n_samples, 1))))


def _run_svm_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray | None, grouped: bool) -> list[float]:
    scores = []
    for train_idx, val_idx in _fold_splits(len(y), groups, grouped):
        pipe = _make_svm_pipeline()
        pipe.fit(X[train_idx], y[train_idx])
        pred = pipe.predict(X[val_idx])
        scores.append(accuracy(y[val_idx], pred))
    return scores


def _run_tcn_gru_cv(raw: np.ndarray, labels: np.ndarray, groups: np.ndarray | None, grouped: bool) -> list[float]:
    scores = []
    for train_idx, val_idx in _fold_splits(len(labels), groups, grouped):
        torch.manual_seed(SEED)
        mean, std = fit_channel_stats(raw[train_idx])
        train_raw = apply_channel_stats(raw[train_idx], mean, std)
        val_raw = apply_channel_stats(raw[val_idx], mean, std)
        model = TCNGRUBaseline()
        history = train_baseline(
            model, train_raw, labels[train_idx], val_raw, labels[val_idx],
            max_epochs=TCN_GRU_LEAKAGE_EPOCHS, seed=SEED,
        )
        model.eval()
        with torch.no_grad():
            x_val = torch.tensor(val_raw, dtype=torch.float32)
            pred = (model(x_val).argmax(dim=1) + 1).numpy()
        scores.append(accuracy(labels[val_idx], pred))
    return scores


def main():
    data_root = REPO_ROOT / "data" / "UCI HAR Dataset"
    train, _test = load_har(data_root)

    svm_random = _run_svm_cv(train.features, train.labels, groups=None, grouped=False)
    svm_grouped = _run_svm_cv(train.features, train.labels, groups=train.subjects, grouped=True)

    tcn_random = _run_tcn_gru_cv(train.raw, train.labels, groups=None, grouped=False)
    tcn_grouped = _run_tcn_gru_cv(train.raw, train.labels, groups=train.subjects, grouped=True)

    result = {
        "svm": {
            "random_window_level_kfold": {
                "fold_accuracies": svm_random,
                "mean_accuracy": float(np.mean(svm_random)),
            },
            "subject_grouped_kfold": {
                "fold_accuracies": svm_grouped,
                "mean_accuracy": float(np.mean(svm_grouped)),
            },
            "leakage_gap": float(np.mean(svm_random) - np.mean(svm_grouped)),
            "fixed_C": FIXED_C,
            "fixed_gamma": FIXED_GAMMA,
        },
        "tcn_gru": {
            "random_window_level_kfold": {
                "fold_accuracies": tcn_random,
                "mean_accuracy": float(np.mean(tcn_random)),
            },
            "subject_grouped_kfold": {
                "fold_accuracies": tcn_grouped,
                "mean_accuracy": float(np.mean(tcn_grouped)),
            },
            "leakage_gap": float(np.mean(tcn_random) - np.mean(tcn_grouped)),
            "fixed_epochs": TCN_GRU_LEAKAGE_EPOCHS,
        },
        "n_folds": N_FOLDS,
    }

    out_path = REPO_ROOT / "reports" / "leakage_test_result.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))

    print(json.dumps(result, indent=2))
    print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()
