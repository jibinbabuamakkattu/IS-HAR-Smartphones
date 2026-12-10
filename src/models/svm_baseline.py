"""SVM reference solution (colloquium section 4.1.2): Anguita-style one-vs-all RBF
SVM on the 561 precomputed features. StandardScaler + SVC in one Pipeline so
scaling is always fit on training data only.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Pre-declared grid (fixed in advance, per colloquium's "fair chance" requirement
# for every model, not only the neural ones). Widened from an initial 3x3 to
# 5x6=30 combinations after review, for stronger documented tuning-opportunity
# evidence (reports/plan-changes.md).
C_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0)
GAMMA_GRID = ("scale", "auto", 0.1, 0.01, 0.001, 0.0001)
N_FOLDS = 5


def make_pipeline(C: float = 10.0, gamma="scale") -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(C=C, gamma=gamma, kernel="rbf", decision_function_shape="ovr")),
    ])


@dataclass
class GridSearchResult:
    best_C: float
    best_gamma: object
    best_mean_macro_f1: float
    all_results: list  # list of (C, gamma, mean_macro_f1)


def grouped_grid_search(X: np.ndarray, y: np.ndarray, subjects: np.ndarray,
                          macro_f1_fn, n_folds: int = N_FOLDS) -> GridSearchResult:
    """GroupKFold CV grid search, grouped by subject so no person's windows
    cross between a fold's train and validation side (same protocol as the
    neural models, colloquium section 5)."""
    gkf = GroupKFold(n_splits=n_folds)
    all_results = []
    best = None

    for C in C_GRID:
        for gamma in GAMMA_GRID:
            fold_scores = []
            for train_idx, val_idx in gkf.split(X, y, groups=subjects):
                pipe = make_pipeline(C=C, gamma=gamma)
                pipe.fit(X[train_idx], y[train_idx])
                pred = pipe.predict(X[val_idx])
                fold_scores.append(macro_f1_fn(y[val_idx], pred))
            mean_score = float(np.mean(fold_scores))
            all_results.append((C, gamma, mean_score))
            if best is None or mean_score > best[2]:
                best = (C, gamma, mean_score)

    return GridSearchResult(best_C=best[0], best_gamma=best[1],
                             best_mean_macro_f1=best[2], all_results=all_results)
