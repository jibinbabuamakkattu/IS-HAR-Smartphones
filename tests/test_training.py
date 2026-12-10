"""Smoke tests for the shared training loop, on tiny synthetic data (not the
real dataset - these just confirm the loop runs correctly and tracks what it
claims to track, fast enough for every-commit testing)."""

import numpy as np
import torch

from src.models.tcn_gru_baseline import TCNGRUBaseline
from src.models.tcn_gru_improved import TCNGRUImproved
from src.training import (
    TrainingHistory, EpochRecord, train_baseline, train_improved,
    train_baseline_final, train_improved_final,
)


def test_model_construction_is_reproducible_only_if_seeded_before_init():
    """Documents a real, found-and-root-caused issue (reports/plan-changes.md,
    2026-12-10): nn.Module weight init reads the global RNG at construction
    time, so torch.manual_seed(seed) only controls a model's initial weights
    if called before construction, not if called only inside
    train_baseline_final/train_improved_final (after construction, as
    final_evaluate.py and cross_validate.py still do - deliberately left
    unchanged there, since seeding before construction would change every
    seed's initial weights, not just the one known-affected seed, and would
    silently break reproducibility of the already-committed, already-reported
    final_test_result.json). This test only demonstrates the underlying
    PyTorch behavior in isolation, as a guard against the ordering mistake
    being reintroduced anywhere construction order is seed-sensitive."""
    torch.manual_seed(0)
    model_a = TCNGRUBaseline()
    torch.manual_seed(0)
    model_b = TCNGRUBaseline()
    for pa, pb in zip(model_a.parameters(), model_b.parameters()):
        assert torch.equal(pa, pb)

    torch.manual_seed(0)
    model_c = TCNGRUBaseline()
    torch.manual_seed(1)
    model_d = TCNGRUBaseline()
    mismatches = sum(
        0 if torch.equal(pc, pd) else 1
        for pc, pd in zip(model_c.parameters(), model_d.parameters())
    )
    assert mismatches > 0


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


def test_best_epoch_by_smoothed_val_loss_ignores_a_single_noisy_dip():
    # Epoch 3 has a one-off noisy low reading, but loss is clearly still
    # trending down afterward (epochs 7-9 are the genuinely stable low
    # point) - the raw argmin would wrongly pick epoch 3.
    losses = [0.9, 0.8, 0.05, 0.7, 0.6, 0.5, 0.12, 0.11, 0.10, 0.4]
    history = TrainingHistory(epochs=[
        EpochRecord(epoch=i + 1, train_loss=0.0, val_loss=v, val_macro_f1=0.0)
        for i, v in enumerate(losses)
    ])
    assert history.best_epoch_by_val_loss() == 3  # raw argmin: fooled by the dip
    assert history.best_epoch_by_smoothed_val_loss() == 8  # smoothed: picks the stable region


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


def test_train_baseline_final_runs_without_a_validation_set():
    train_raw, train_labels = _synthetic_split(32, seed=1)
    model = TCNGRUBaseline()

    # No val_raw/val_labels arguments exist for this function - the final
    # retrain stage never computes a validation loss, since the epoch
    # count was already fixed by the CV stage (plan-changes.md, 2026-12-09).
    train_baseline_final(model, train_raw, train_labels, n_epochs=2, seed=0)

    model.eval()
    import torch
    with torch.no_grad():
        logits = model(torch.tensor(train_raw, dtype=torch.float32))
    assert logits.shape == (32, 6)


def test_train_improved_final_runs_without_a_validation_set():
    train_raw, train_labels = _synthetic_split(32, seed=1)
    model = TCNGRUImproved()

    train_improved_final(model, train_raw, train_labels, n_epochs=2, seed=0, lam=0.1)

    model.eval()
    import torch
    with torch.no_grad():
        six_logits, posture_logits = model(torch.tensor(train_raw, dtype=torch.float32))
    assert six_logits.shape == (32, 6)
