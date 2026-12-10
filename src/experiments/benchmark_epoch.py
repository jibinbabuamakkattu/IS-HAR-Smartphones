"""Time one real training epoch of the TCN-GRU baseline on the full 7352-
window training set, on this laptop's CPU. Used to turn the colloquium's
qualitative "CPU-only should be feasible" claim into an actual compute
budget (plan section Phase 0 item 5).

Usage:
    python -m src.experiments.benchmark_epoch
"""

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.data.load import load_har
from src.models.tcn_gru_baseline import TCNGRUBaseline, count_parameters

REPO_ROOT = Path(__file__).resolve().parents[2]
BATCH_SIZE = 32


def main():
    torch.manual_seed(0)
    data_root = REPO_ROOT / "data" / "UCI HAR Dataset"
    train, _test = load_har(data_root)

    x = torch.tensor(train.raw, dtype=torch.float32)
    y = torch.tensor(train.labels - 1, dtype=torch.long)  # 0-indexed for CrossEntropyLoss

    model = TCNGRUBaseline()
    n_params = count_parameters(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()

    n = x.shape[0]
    n_batches = int(np.ceil(n / BATCH_SIZE))

    model.train()
    start = time.perf_counter()
    perm = torch.randperm(n)
    for b in range(n_batches):
        idx = perm[b * BATCH_SIZE: (b + 1) * BATCH_SIZE]
        optimizer.zero_grad()
        logits = model(x[idx])
        loss = loss_fn(logits, y[idx])
        loss.backward()
        optimizer.step()
    elapsed = time.perf_counter() - start

    # compute budget: 5 baseline CV folds + 15 improved-model CV runs (3
    # lambda values x 5 folds) = 20 runs, up to 100 epochs each (a ceiling,
    # not a target - colloquium section 5 selects the median best epoch, usually
    # well under 100); plus the final retrain stage (2 models x N seeds).
    cv_runs = 20
    max_epochs = 100
    cv_ceiling_hours = (elapsed * cv_runs * max_epochs) / 3600

    print(f"Parameters: {n_params}")
    print(f"Batches per epoch: {n_batches} (batch size {BATCH_SIZE})")
    print(f"One epoch: {elapsed:.2f} s")
    print(f"CV stage worst case (20 runs x 100 epochs, no early stopping): {cv_ceiling_hours:.1f} h")
    print("(Real time will be much lower: training uses a validation-loss plateau "
          "LR schedule and the median best epoch is picked per colloquium section 5, "
          "not a flat 100 every run. This is a ceiling, not an estimate.)")


if __name__ == "__main__":
    main()
