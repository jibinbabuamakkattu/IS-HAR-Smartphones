"""Smoke tests for the shared training loop, on tiny synthetic data (not the
real dataset - these just confirm the loop runs correctly and tracks what it
claims to track, fast enough for every-commit testing)."""

import numpy as np

from src.models.tcn_gru_baseline import TCNGRUBaseline
from src.models.tcn_gru_improved import TCNGRUImproved
from src.training import TrainingHistory, EpochRecord, train_baseline, train_improved


def _synthetic_split(n, seed=0):
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n, 128, 9)).astype(np.float32)
    labels = rng.integers(1, 7, size=n)
    return raw, labels


def test_best_epoch_by_val_loss():
    history = TrainingHistory(epochs=[
        EpochRecord(epoch=1, train_loss=1.0, val_loss=0.9, val_macro_f1=0.1),
        EpochRecord(epoch=2, train_loss=0.8, val_loss=0.5, val_macro_f1=0.2),
        EpochRecord(epoch=3, train_loss=0.7, val_loss=0.6, val_macro_f1=0.3),
    ])
    assert history.best_epoch_by_val_loss() == 2


def test_train_baseline_runs_and_records_every_epoch():
    train_raw, train_labels = _synthetic_split(32, seed=1)
    val_raw, val_labels = _synthetic_split(16, seed=2)
    model = TCNGRUBaseline()

    history = train_baseline(model, train_raw, train_labels, val_raw, val_labels,
                              max_epochs=3, seed=0)

    assert len(history.epochs) == 3
    assert [rec.epoch for rec in history.epochs] == [1, 2, 3]
    assert all(0.0 <= rec.val_macro_f1 <= 1.0 for rec in history.epochs)


def test_train_improved_runs_and_records_every_epoch():
    train_raw, train_labels = _synthetic_split(32, seed=1)
    val_raw, val_labels = _synthetic_split(16, seed=2)
    model = TCNGRUImproved()

    history = train_improved(model, train_raw, train_labels, val_raw, val_labels,
                              max_epochs=3, seed=0, lam=0.5)

    assert len(history.epochs) == 3
    assert all(0.0 <= rec.val_macro_f1 <= 1.0 for rec in history.epochs)
