"""Per-channel standardization for the raw 9-channel TCN-GRU input.

Added after the first final test-set run, which reproduced the TCN-GRU far
below the published ~97.25% (reports/final_test_result.json: 88.9% mean
baseline accuracy) and showed unstable cross-validation training (several
folds' best epoch by validation loss landed at epoch 2-4, far earlier than
two other folds' epoch 12-13 with much higher scores). Standard practice in
other published work training raw-signal deep models on this exact dataset
is to z-score each channel using training-set statistics only (see
reports/plan-changes.md, 2026-12-10 entry, for the literature and reasoning)
- this was missing here; the SVM already gets the equivalent treatment via
StandardScaler on its 561 features, but the raw 9-channel input never did.

Statistics are always fit on a training split only, never on validation or
test data, to avoid leakage - matching the StandardScaler step the SVM
pipeline already uses.
"""

import numpy as np


def fit_channel_stats(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """raw: (n_windows, 128, 9). Returns per-channel (mean, std), shape (9,)."""
    mean = raw.mean(axis=(0, 1))
    std = raw.std(axis=(0, 1))
    std = np.where(std == 0, 1.0, std)  # guards a constant channel, not expected here
    return mean, std


def apply_channel_stats(raw: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (raw - mean) / std
