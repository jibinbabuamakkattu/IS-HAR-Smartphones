"""Shared training loop for both TCN-GRU models (colloquium section 4.1.1, section 5):
Adam, initial lr 0.001, ReduceLROnPlateau on validation loss (patience 3,
min lr 0.0001), batch size 32, cross-entropy loss. Used by both the
cross-validation stage and the final seed-repeated retrain stage, so every
model is trained the exact same way.
"""

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from src.evaluate import macro_f1
from src.models.tcn_gru_improved import combined_loss

BATCH_SIZE = 32
INITIAL_LR = 0.001
MIN_LR = 0.0001
PLATEAU_PATIENCE = 3


@dataclass
class EpochRecord:
    epoch: int
    train_loss: float
    val_loss: float
    val_macro_f1: float


@dataclass
class TrainingHistory:
    epochs: list = field(default_factory=list)  # list[EpochRecord]

    def best_epoch_by_val_loss(self) -> int:
        """1-indexed epoch with the lowest validation loss - the
        ModelCheckpoint rule from colloquium section 5."""
        losses = [rec.val_loss for rec in self.epochs]
        return int(np.argmin(losses)) + 1

    def best_epoch_by_smoothed_val_loss(self, window: int = 3) -> int:
        """1-indexed epoch with the lowest validation loss after averaging
        over a small centered window of nearby epochs (clamped at the
        curve's ends). Used by the CV stage instead of the raw, single-epoch
        argmin above, because the first final-evaluation run's CV folds
        showed some folds' literal minimum landing as early as epoch 2-4 -
        a single noisy low reading - while other folds needed epoch 12-13
        and scored far better (reports/plan-changes.md, 2026-12-10 entry).
        Applied identically to both the baseline and improved model, so it
        does not favor either one."""
        losses = np.array([rec.val_loss for rec in self.epochs])
        n = len(losses)
        half = window // 2
        smoothed = np.array([
            losses[max(0, i - half):min(n, i + half + 1)].mean()
            for i in range(n)
        ])
        return int(np.argmin(smoothed)) + 1


def _batches(n: int, batch_size: int, generator: torch.Generator):
    perm = torch.randperm(n, generator=generator)
    for start in range(0, n, batch_size):
        yield perm[start:start + batch_size]


def _to_tensors(raw: np.ndarray, labels: np.ndarray):
    x = torch.tensor(raw, dtype=torch.float32)
    y = torch.tensor(labels - 1, dtype=torch.long)  # 0-indexed for CrossEntropyLoss
    return x, y


def train_baseline(model: nn.Module, train_raw, train_labels, val_raw, val_labels,
                    max_epochs: int, seed: int) -> TrainingHistory:
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    x_train, y_train = _to_tensors(train_raw, train_labels)
    x_val, y_val = _to_tensors(val_raw, val_labels)

    optimizer = torch.optim.Adam(model.parameters(), lr=INITIAL_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=PLATEAU_PATIENCE, min_lr=MIN_LR)
    loss_fn = nn.CrossEntropyLoss()

    history = TrainingHistory()
    n = x_train.shape[0]

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses = []
        for idx in _batches(n, BATCH_SIZE, generator):
            optimizer.zero_grad()
            logits = model(x_train[idx])
            loss = loss_fn(logits, y_train[idx])
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val)
            val_loss = loss_fn(val_logits, y_val).item()
            val_pred = (val_logits.argmax(dim=1) + 1).numpy()  # back to 1-indexed labels
        val_f1 = macro_f1(val_labels, val_pred)
        scheduler.step(val_loss)

        history.epochs.append(EpochRecord(
            epoch=epoch, train_loss=float(np.mean(train_losses)),
            val_loss=val_loss, val_macro_f1=val_f1))

    return history


def train_baseline_final(model: nn.Module, train_raw, train_labels,
                          n_epochs: int, seed: int) -> None:
    """Final-stage retrain (colloquium section 5 step 4): all 21 training subjects,
    no held-out validation slice, so no ReduceLROnPlateau (the epoch count
    was already chosen by the CV stage - there is nothing left for a
    validation-based scheduler to decide). This function uses only the
    training subjects; see reports/plan-changes.md and the Final Exam
    report's Sections 2 and 3.5 for the test-set evaluation history and its
    documented limitations."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    x_train, y_train = _to_tensors(train_raw, train_labels)
    optimizer = torch.optim.Adam(model.parameters(), lr=INITIAL_LR)
    loss_fn = nn.CrossEntropyLoss()
    n = x_train.shape[0]

    for _epoch in range(n_epochs):
        model.train()
        for idx in _batches(n, BATCH_SIZE, generator):
            optimizer.zero_grad()
            logits = model(x_train[idx])
            loss = loss_fn(logits, y_train[idx])
            loss.backward()
            optimizer.step()


def train_improved_final(model: nn.Module, train_raw, train_labels,
                          n_epochs: int, seed: int, lam: float) -> None:
    """Final-stage retrain for the improved model - same reasoning as
    train_baseline_final."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    x_train, y_train = _to_tensors(train_raw, train_labels)
    optimizer = torch.optim.Adam(model.parameters(), lr=INITIAL_LR)
    n = x_train.shape[0]

    for _epoch in range(n_epochs):
        model.train()
        for idx in _batches(n, BATCH_SIZE, generator):
            optimizer.zero_grad()
            six_logits, posture_logits = model(x_train[idx])
            loss = combined_loss(six_logits, posture_logits, y_train[idx], lam=lam)
            loss.backward()
            optimizer.step()


def train_improved(model: nn.Module, train_raw, train_labels, val_raw, val_labels,
                    max_epochs: int, seed: int, lam: float) -> TrainingHistory:
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    x_train, y_train = _to_tensors(train_raw, train_labels)
    x_val, y_val = _to_tensors(val_raw, val_labels)

    optimizer = torch.optim.Adam(model.parameters(), lr=INITIAL_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=PLATEAU_PATIENCE, min_lr=MIN_LR)

    history = TrainingHistory()
    n = x_train.shape[0]

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses = []
        for idx in _batches(n, BATCH_SIZE, generator):
            optimizer.zero_grad()
            six_logits, posture_logits = model(x_train[idx])
            loss = combined_loss(six_logits, posture_logits, y_train[idx], lam=lam)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            six_logits, posture_logits = model(x_val)
            val_loss = combined_loss(six_logits, posture_logits, y_val, lam=lam).item()
            val_pred = (six_logits.argmax(dim=1) + 1).numpy()
        val_f1 = macro_f1(val_labels, val_pred)
        scheduler.step(val_loss)

        history.epochs.append(EpochRecord(
            epoch=epoch, train_loss=float(np.mean(train_losses)),
            val_loss=val_loss, val_macro_f1=val_f1))

    return history
