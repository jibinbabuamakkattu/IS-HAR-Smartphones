"""Runs the SVM's subject-grouped grid search for real (colloquium's "fair
chance" requirement applied to every model, not only the neural ones).
Records the full grid and time spent, not just the winner, so the report
can show the tuning strategy and search space actually used.

Usage:
    python -m src.experiments.svm_grid_search
"""

import json
import time
from pathlib import Path

from src.data.load import load_har
from src.evaluate import macro_f1
from src.models.svm_baseline import grouped_grid_search

REPO_ROOT = Path(__file__).resolve().parents[2]


def main():
    data_root = REPO_ROOT / "data" / "UCI HAR Dataset"
    train, _test = load_har(data_root)

    start = time.perf_counter()
    result = grouped_grid_search(train.features, train.labels, train.subjects, macro_f1)
    elapsed = time.perf_counter() - start

    output = {
        "best_C": result.best_C,
        "best_gamma": result.best_gamma,
        "best_mean_val_macro_f1": result.best_mean_macro_f1,
        "all_results": [
            {"C": c, "gamma": g, "mean_val_macro_f1": score}
            for c, g, score in result.all_results
        ],
        "n_combinations": len(result.all_results),
        "n_folds": 5,
        "elapsed_seconds": elapsed,
    }

    out_path = REPO_ROOT / "reports" / "svm_grid_search_result.json"
    out_path.write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))
    print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()
