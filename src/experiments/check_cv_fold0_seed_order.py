"""Checks whether cross_validate.py's baseline fold 0 - the one CV run
confirmed (reports/plan-changes.md) to be the very first model built in the
process that produced reports/cv_baseline_result.json, and therefore the one
run subject to the unseeded-construction bug documented there - would have
selected a different best epoch had torch.manual_seed(CV_SEED) been called
before model construction instead of after.

Does not modify cross_validate.py or src/training.py: this is a read-only
check run against the same, unmodified data loading, model, and training
code, with one line (the seed call) moved for this isolated comparison only.
Writes its result to reports/cv_fold0_seed_order_check.json; never touches
reports/cv_baseline_result.json, which remains exactly as originally
committed.

Usage:
    python -m src.experiments.check_cv_fold0_seed_order
"""

import json
import time
from pathlib import Path

import torch

from src.data.load import load_har
from src.data.normalize import apply_channel_stats, fit_channel_stats
from src.models.tcn_gru_baseline import TCNGRUBaseline
from src.training import train_baseline
from src.experiments.cross_validate import _fold_indices, CV_SEED, N_FOLDS

REPO_ROOT = Path(__file__).resolve().parents[2]

# The committed fold 0 entry in reports/cv_baseline_result.json, built as the
# first model in that run's process (unseeded at construction time).
COMMITTED_FOLD0 = {"best_epoch": 1, "val_macro_f1_at_best": 0.837197636638649}


def _run_fold0(train_raw, train_labels, val_raw, val_labels, seed_before_construction: bool):
    start = time.perf_counter()
    if seed_before_construction:
        torch.manual_seed(CV_SEED)
    model = TCNGRUBaseline()
    history = train_baseline(
        model, train_raw, train_labels, val_raw, val_labels,
        max_epochs=100, seed=CV_SEED,
    )
    elapsed = time.perf_counter() - start
    best_epoch = history.best_epoch_by_smoothed_val_loss()
    return {
        "best_epoch": best_epoch,
        "val_macro_f1_at_best": history.epochs[best_epoch - 1].val_macro_f1,
        "val_loss_at_best": history.epochs[best_epoch - 1].val_loss,
        "elapsed_seconds": elapsed,
    }


def main():
    data_root = REPO_ROOT / "data" / "UCI HAR Dataset"
    train, _test = load_har(data_root)

    tr_idx, val_idx = _fold_indices(train.subjects, N_FOLDS)[0]
    mean, std = fit_channel_stats(train.raw[tr_idx])
    train_raw = apply_channel_stats(train.raw[tr_idx], mean, std)
    val_raw = apply_channel_stats(train.raw[val_idx], mean, std)

    # Run 1: same unseeded-before-construction order as the committed run, to
    # confirm this reruns as "first model in its own process" and is
    # therefore itself a fresh, uncontrolled draw - not expected to match the
    # committed fold 0 value, and not treated as more authoritative than it.
    uncontrolled_rerun = _run_fold0(
        train_raw, train.labels[tr_idx], val_raw, train.labels[val_idx],
        seed_before_construction=False,
    )

    # Run 2: the corrected order (seed before construction) - the one
    # genuinely seed-controlled result for this fold.
    seed_controlled_rerun = _run_fold0(
        train_raw, train.labels[tr_idx], val_raw, train.labels[val_idx],
        seed_before_construction=True,
    )

    median_unchanged = sorted([
        seed_controlled_rerun["best_epoch"], 4, 7, 6, 4
    ])[2] == 4

    result = {
        "committed_fold0": COMMITTED_FOLD0,
        "uncontrolled_rerun": uncontrolled_rerun,
        "seed_controlled_rerun": seed_controlled_rerun,
        "median_best_epoch_unchanged_under_seed_controlled_value": median_unchanged,
        "note": (
            "uncontrolled_rerun is a second uncontrolled draw (first model "
            "built in this script's own process), not an alternative ground "
            "truth; it is reported only to show the committed fold 0 value "
            "is not robust to re-running unseeded. seed_controlled_rerun is "
            "the one run here with its initial weights actually set under "
            "CV_SEED, and is the basis for the median-unchanged claim."
        ),
    }

    out_path = REPO_ROOT / "reports" / "cv_fold0_seed_order_check.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"Written to {out_path}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
