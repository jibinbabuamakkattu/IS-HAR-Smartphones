"""Phase 4 (colloquium section 5 step 4-5): the one-time final evaluation on the
2947-window test set. Every value used here (SVM's C/gamma, each neural
model's epoch count, lambda, and the seed list) comes from
reports/frozen_config.json, which was committed before this script ever ran -
nothing here is free to pick a new setting by looking at test-set performance.

Refuses to run if the frozen config is missing or has local, uncommitted
changes, so there is inspectable evidence (a clean `git diff`) that the
design was not adjusted after seeing test results.

Usage:
    python -m src.experiments.final_evaluate
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from src.data.load import load_har
from src.data.normalize import apply_channel_stats, fit_channel_stats
from src.evaluate import evaluate
from src.models.svm_baseline import make_pipeline
from src.models.tcn_gru_baseline import TCNGRUBaseline
from src.models.tcn_gru_improved import TCNGRUImproved
from src.training import train_baseline_final, train_improved_final

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "reports" / "frozen_config.json"


def _check_frozen_config() -> str:
    """Refuses to run unless the committed (HEAD) version of the frozen
    config is exactly what's on disk - comparing against the git index
    (the old `git diff --quiet --` with no revision) would miss a staged
    but uncommitted edit. Returns the commit hash this run is verified
    against, so the output JSON can record exactly what was checked."""
    if not CONFIG_PATH.exists():
        sys.exit(f"Refusing to run: {CONFIG_PATH} does not exist. "
                  "Freeze the final-evaluation config and commit it first.")
    rel_path = str(CONFIG_PATH.relative_to(REPO_ROOT))
    result = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", rel_path],
        cwd=REPO_ROOT,
    )
    if result.returncode != 0:
        sys.exit(f"Refusing to run: {CONFIG_PATH} differs from HEAD (staged or "
                  "unstaged changes). Commit (or revert) it before running the "
                  "final evaluation.")
    commit_hash = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", rel_path],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    ).stdout.strip()
    return commit_hash


def _eval_result_to_dict(result) -> dict:
    return {
        "accuracy": result.accuracy,
        "macro_f1": result.macro_f1,
        "r_joint": result.r_joint,
    }


def main():
    verified_commit = _check_frozen_config()
    config = json.loads(CONFIG_PATH.read_text())

    data_root = REPO_ROOT / "data" / "UCI HAR Dataset"
    train, test = load_har(data_root)

    # Per-channel standardization for the raw 9-channel input, fit on the
    # training set only (reports/plan-changes.md, 2026-12-10): the SVM's
    # 561 features already get the equivalent treatment via StandardScaler.
    channel_mean, channel_std = fit_channel_stats(train.raw)
    train_raw_norm = apply_channel_stats(train.raw, channel_mean, channel_std)
    test_raw_norm = apply_channel_stats(test.raw, channel_mean, channel_std)

    out = {"frozen_config_commit_verified": verified_commit}
    saved_preds = {"test_labels": test.labels, "test_subjects": test.subjects}

    # --- SVM: deterministic, single run ---
    svm_cfg = config["svm"]
    pipe = make_pipeline(C=svm_cfg["C"], gamma=svm_cfg["gamma"])
    pipe.fit(train.features, train.labels)
    svm_pred = pipe.predict(test.features)
    out["svm"] = _eval_result_to_dict(evaluate(test.labels, svm_pred))
    saved_preds["svm_pred"] = svm_pred
    print(f"[svm] accuracy={out['svm']['accuracy']:.4f} "
          f"macro_f1={out['svm']['macro_f1']:.4f} r_joint={out['svm']['r_joint']:.4f}")

    # --- Baseline TCN-GRU: one retrain per seed ---
    base_cfg = config["tcn_gru_baseline"]
    baseline_runs = []
    baseline_preds = []
    for seed in base_cfg["seeds"]:
        # NOTE (reports/plan-changes.md, 2026-12-10): model construction here
        # happens before train_baseline_final's internal torch.manual_seed(seed)
        # call, so NO model's initial weights are controlled by its own `seed`
        # argument. Every model after the first one in a given process run
        # still gets *reproducible* (but seed-independent) initial weights,
        # inherited deterministically from whatever random state the previous
        # model's own manual_seed(seed')-driven training consumed. Only the
        # very first model built in the whole process has truly
        # non-reproducible initial weights (confirmed, root-caused bug). This
        # ordering is deliberately left unchanged so that this exact commit
        # continues to reproduce the already-committed, already-reported
        # final_test_result.json numbers for 9 of 10 baseline seeds and all 10
        # improved seeds - reordering (seeding before construction) changes
        # every seed's initial weights, not just the affected one, which would
        # silently invalidate the cited commit's reproducibility instead of
        # fixing it.
        model = TCNGRUBaseline()
        train_baseline_final(model, train_raw_norm, train.labels,
                              n_epochs=base_cfg["epochs"], seed=seed)
        model.eval()
        with torch.no_grad():
            pred = (model(torch.tensor(test_raw_norm, dtype=torch.float32))
                    .argmax(dim=1) + 1).numpy()
        baseline_preds.append(pred)
        result = _eval_result_to_dict(evaluate(test.labels, pred))
        result["seed"] = seed
        baseline_runs.append(result)
        print(f"[baseline seed={seed}] accuracy={result['accuracy']:.4f} "
              f"macro_f1={result['macro_f1']:.4f} r_joint={result['r_joint']:.4f}")
    saved_preds["baseline_preds"] = np.stack(baseline_preds)  # (n_seeds, n_test_windows)
    saved_preds["baseline_seeds"] = np.array(base_cfg["seeds"])

    # --- Improved TCN-GRU: one retrain per seed, same seed list ---
    imp_cfg = config["tcn_gru_improved"]
    improved_runs = []
    improved_preds = []
    for seed in imp_cfg["seeds"]:
        model = TCNGRUImproved()
        train_improved_final(model, train_raw_norm, train.labels,
                              n_epochs=imp_cfg["epochs"], seed=seed, lam=imp_cfg["lambda"])
        model.eval()
        with torch.no_grad():
            six_logits, _ = model(torch.tensor(test_raw_norm, dtype=torch.float32))
            pred = (six_logits.argmax(dim=1) + 1).numpy()
        improved_preds.append(pred)
        result = _eval_result_to_dict(evaluate(test.labels, pred))
        result["seed"] = seed
        improved_runs.append(result)
        print(f"[improved seed={seed}] accuracy={result['accuracy']:.4f} "
              f"macro_f1={result['macro_f1']:.4f} r_joint={result['r_joint']:.4f}")
    saved_preds["improved_preds"] = np.stack(improved_preds)
    saved_preds["improved_seeds"] = np.array(imp_cfg["seeds"])

    def _mean_sd(runs, key):
        vals = np.array([r[key] for r in runs], dtype=float)
        return float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0

    paired_r_joint_diff = [imp["r_joint"] - base["r_joint"]
                            for base, imp in zip(baseline_runs, improved_runs)]
    paired_macro_f1_diff = [imp["macro_f1"] - base["macro_f1"]
                             for base, imp in zip(baseline_runs, improved_runs)]

    out["tcn_gru_baseline"] = {
        "runs": baseline_runs,
        "accuracy_mean_sd": _mean_sd(baseline_runs, "accuracy"),
        "macro_f1_mean_sd": _mean_sd(baseline_runs, "macro_f1"),
        "r_joint_mean_sd": _mean_sd(baseline_runs, "r_joint"),
    }
    out["tcn_gru_improved"] = {
        "runs": improved_runs,
        "accuracy_mean_sd": _mean_sd(improved_runs, "accuracy"),
        "macro_f1_mean_sd": _mean_sd(improved_runs, "macro_f1"),
        "r_joint_mean_sd": _mean_sd(improved_runs, "r_joint"),
    }
    out["paired_comparison"] = {
        "r_joint_diff_per_seed": paired_r_joint_diff,
        "r_joint_diff_mean_sd": [float(np.mean(paired_r_joint_diff)),
                                  float(np.std(paired_r_joint_diff, ddof=1))],
        "macro_f1_diff_per_seed": paired_macro_f1_diff,
        "macro_f1_diff_mean_sd": [float(np.mean(paired_macro_f1_diff)),
                                   float(np.std(paired_macro_f1_diff, ddof=1))],
    }

    # Colloquium section 4.2 pre-registered success rule, applied exactly as written:
    # R_joint gain must exceed run-to-run (seed) variation, and Macro F1 must
    # not drop by more than 0.5 percentage points.
    r_joint_gain_mean, r_joint_gain_sd = out["paired_comparison"]["r_joint_diff_mean_sd"]
    macro_f1_gain_mean, _ = out["paired_comparison"]["macro_f1_diff_mean_sd"]
    out["success_rule_result"] = {
        "r_joint_gain_exceeds_seed_variation": bool(r_joint_gain_mean > r_joint_gain_sd),
        "macro_f1_drop_within_half_point": bool(macro_f1_gain_mean >= -0.005),
    }

    out_path = REPO_ROOT / "reports" / "final_test_result.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nWritten to {out_path}")

    preds_path = REPO_ROOT / "reports" / "final_test_predictions.npz"
    np.savez(preds_path, **saved_preds)
    print(f"Written to {preds_path}")


if __name__ == "__main__":
    main()
