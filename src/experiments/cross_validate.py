"""Cross-validation stage (colloquium §5): subject-grouped 5-fold GroupKFold
over the 21 training subjects, used only to select the improved model's
lambda and a reasonable epoch count for each model - never to produce the
reported test-set number (that happens once, in Phase 4, after this stage
freezes a config).

Runs:
  - Baseline TCN-GRU: 5 folds, max_epochs ceiling (100).
  - Improved TCN-GRU: 3 lambda values x 5 folds = 15 runs, same ceiling.
Total: 20 runs, matching the compute budget measured in
src/experiments/benchmark_epoch.py.

Usage:
    python -m src.experiments.cross_validate --max-epochs 100
    python -m src.experiments.cross_validate --max-epochs 100 --only baseline
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from src.data.load import load_har
from src.data.normalize import apply_channel_stats, fit_channel_stats
from src.models.tcn_gru_baseline import TCNGRUBaseline
from src.models.tcn_gru_improved import TCNGRUImproved
from src.training import train_baseline, train_improved

REPO_ROOT = Path(__file__).resolve().parents[2]
N_FOLDS = 5
LAMBDA_GRID = (0.1, 0.5, 1.0)
CV_SEED = 0  # fixed seed for the CV stage itself (model-training seed, not the fold split)


def _fold_indices(subjects: np.ndarray, n_folds: int = N_FOLDS):
    gkf = GroupKFold(n_splits=n_folds)
    dummy_X = np.zeros((len(subjects), 1))
    return list(gkf.split(dummy_X, groups=subjects))


def run_baseline_cv(train, max_epochs: int) -> dict:
    folds = _fold_indices(train.subjects)
    fold_results = []

    for fold_idx, (tr_idx, val_idx) in enumerate(folds):
        start = time.perf_counter()
        mean, std = fit_channel_stats(train.raw[tr_idx])
        train_raw = apply_channel_stats(train.raw[tr_idx], mean, std)
        val_raw = apply_channel_stats(train.raw[val_idx], mean, std)
        torch.manual_seed(CV_SEED)
        model = TCNGRUBaseline()
        history = train_baseline(
            model, train_raw, train.labels[tr_idx],
            val_raw, train.labels[val_idx],
            max_epochs=max_epochs, seed=CV_SEED,
        )
        best_epoch = history.best_epoch_by_smoothed_val_loss()
        elapsed = time.perf_counter() - start
        fold_results.append({
            "fold": fold_idx,
            "n_train": len(tr_idx),
            "n_val": len(val_idx),
            "best_epoch": best_epoch,
            "val_loss_at_best": history.epochs[best_epoch - 1].val_loss,
            "val_macro_f1_at_best": history.epochs[best_epoch - 1].val_macro_f1,
            "elapsed_seconds": elapsed,
        })
        print(f"[baseline] fold {fold_idx}: best_epoch={best_epoch} "
              f"val_macro_f1={fold_results[-1]['val_macro_f1_at_best']:.4f} "
              f"({elapsed:.1f}s)")

    median_epoch = int(np.median([r["best_epoch"] for r in fold_results]))
    return {"fold_results": fold_results, "median_best_epoch": median_epoch}


def run_improved_cv(train, max_epochs: int) -> dict:
    folds = _fold_indices(train.subjects)
    lambda_results = {}

    for lam in LAMBDA_GRID:
        fold_results = []
        for fold_idx, (tr_idx, val_idx) in enumerate(folds):
            start = time.perf_counter()
            mean, std = fit_channel_stats(train.raw[tr_idx])
            train_raw = apply_channel_stats(train.raw[tr_idx], mean, std)
            val_raw = apply_channel_stats(train.raw[val_idx], mean, std)
            torch.manual_seed(CV_SEED)
            model = TCNGRUImproved()
            history = train_improved(
                model, train_raw, train.labels[tr_idx],
                val_raw, train.labels[val_idx],
                max_epochs=max_epochs, seed=CV_SEED, lam=lam,
            )
            best_epoch = history.best_epoch_by_smoothed_val_loss()
            elapsed = time.perf_counter() - start
            fold_results.append({
                "fold": fold_idx,
                "n_train": len(tr_idx),
                "n_val": len(val_idx),
                "best_epoch": best_epoch,
                "val_loss_at_best": history.epochs[best_epoch - 1].val_loss,
                "val_macro_f1_at_best": history.epochs[best_epoch - 1].val_macro_f1,
                "elapsed_seconds": elapsed,
            })
            print(f"[improved lam={lam}] fold {fold_idx}: best_epoch={best_epoch} "
                  f"val_macro_f1={fold_results[-1]['val_macro_f1_at_best']:.4f} "
                  f"({elapsed:.1f}s)")

        mean_val_macro_f1 = float(np.mean([r["val_macro_f1_at_best"] for r in fold_results]))
        median_epoch = int(np.median([r["best_epoch"] for r in fold_results]))
        lambda_results[str(lam)] = {
            "fold_results": fold_results,
            "mean_val_macro_f1": mean_val_macro_f1,
            "median_best_epoch": median_epoch,
        }

    best_lambda = max(LAMBDA_GRID, key=lambda lam: lambda_results[str(lam)]["mean_val_macro_f1"])
    return {
        "lambda_results": lambda_results,
        "selected_lambda": best_lambda,
        "selected_median_best_epoch": lambda_results[str(best_lambda)]["median_best_epoch"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--only", choices=["baseline", "improved"], default=None)
    args = parser.parse_args()

    data_root = REPO_ROOT / "data" / "UCI HAR Dataset"
    train, _test = load_har(data_root)

    out_dir = REPO_ROOT / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    overall_start = time.perf_counter()

    if args.only in (None, "baseline"):
        baseline_result = run_baseline_cv(train, args.max_epochs)
        (out_dir / "cv_baseline_result.json").write_text(json.dumps(baseline_result, indent=2))
        print(f"Baseline CV done. Median best epoch: {baseline_result['median_best_epoch']}")

    if args.only in (None, "improved"):
        improved_result = run_improved_cv(train, args.max_epochs)
        (out_dir / "cv_improved_result.json").write_text(json.dumps(improved_result, indent=2))
        print(f"Improved CV done. Selected lambda: {improved_result['selected_lambda']}, "
              f"median best epoch: {improved_result['selected_median_best_epoch']}")

    print(f"Total CV time: {(time.perf_counter() - overall_start) / 3600:.2f} h")


if __name__ == "__main__":
    main()
