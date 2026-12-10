"""Generates LaTeX table fragments directly from the saved result JSON
files, so the Final Exam report's numbers are never hand-transcribed (a
hand-transcription error - a wrong Macro F1 SD - is exactly the mistake
recorded in reports/ai-use-log.md that this script exists to prevent).

Usage:
    python -m src.experiments.make_tables
"""

import json
from pathlib import Path

import numpy as np

from src.evaluate import confusion_matrix

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS = REPO_ROOT / "reports"
TABLE_DIR = REPORTS / "tables"

# Seeds verified (src/experiments/final_evaluate.py rerun, reports/plan-changes.md,
# 2026-12-10) to exactly reproduce the committed final_test_result.json for BOTH
# models. Baseline seed 0 is excluded: it is the one seed affected by the
# model-construction-seeding bug documented there, so it does not reproduce the
# committed result and is not used for any descriptive/illustrative analysis.
VERIFIED_SEEDS = list(range(1, 10))


def pct(x: float) -> str:
    return f"{x * 100:.2f}\\%"


def model_comparison_table():
    d = json.loads((REPORTS / "final_test_result.json").read_text())
    svm, base, imp = d["svm"], d["tcn_gru_baseline"], d["tcn_gru_improved"]

    lines = [
        r"SVM (single run, deterministic) & "
        f"{pct(svm['accuracy'])} & {svm['macro_f1']:.4f} & {svm['r_joint']:.4f} \\\\",
        r"TCN-GRU baseline (mean $\pm$ SD, 10 seeds) & "
        f"{pct(base['accuracy_mean_sd'][0])} $\\pm$ {pct(base['accuracy_mean_sd'][1])} & "
        f"{base['macro_f1_mean_sd'][0]:.4f} $\\pm$ {pct(base['macro_f1_mean_sd'][1])} & "
        f"{base['r_joint_mean_sd'][0]:.4f} $\\pm$ {pct(base['r_joint_mean_sd'][1])} \\\\",
        r"TCN-GRU improved (mean $\pm$ SD, 10 seeds) & "
        f"{pct(imp['accuracy_mean_sd'][0])} $\\pm$ {pct(imp['accuracy_mean_sd'][1])} & "
        f"{imp['macro_f1_mean_sd'][0]:.4f} $\\pm$ {pct(imp['macro_f1_mean_sd'][1])} & "
        f"{imp['r_joint_mean_sd'][0]:.4f} $\\pm$ {pct(imp['r_joint_mean_sd'][1])} \\\\",
    ]
    (TABLE_DIR / "model_comparison.tex").write_text("\n".join(lines) + "\n")


def paired_comparison_table():
    d = json.loads((REPORTS / "final_test_result.json").read_text())
    p = d["paired_comparison"]
    lines = [
        r"Mean across 10 paired seeds & "
        f"$+{p['r_joint_diff_mean_sd'][0]:.4f}$ & "
        f"${p['macro_f1_diff_mean_sd'][0]:.5f}$ (no real change) \\\\",
        r"Seed-to-seed SD of the difference & "
        f"${p['r_joint_diff_mean_sd'][1]:.4f}$ & ${p['macro_f1_diff_mean_sd'][1]:.4f}$ \\\\",
    ]
    (TABLE_DIR / "paired_comparison.tex").write_text("\n".join(lines) + "\n")


def leakage_table():
    d = json.loads((REPORTS / "leakage_test_result.json").read_text())
    rows = []
    for key, label in [("svm", "SVM ($C=10$, $\\gamma=$scale)"), ("tcn_gru", "TCN-GRU (20 epochs)")]:
        rand_acc = d[key]["random_window_level_kfold"]["mean_accuracy"]
        grp_acc = d[key]["subject_grouped_kfold"]["mean_accuracy"]
        gap_pp = (rand_acc - grp_acc) * 100
        rows.append(f"{label} & {pct(rand_acc)} & {pct(grp_acc)} & {gap_pp:.2f} pp \\\\")
    (TABLE_DIR / "leakage_gap.tex").write_text("\n".join(rows) + "\n")


def sitting_standing_cells_table():
    """Averaged over the 9 verified-matching seeds (not a single seed), per
    the independent-verification standard used everywhere else in this
    project: a claim needs more than one favorable run."""
    preds_path = REPORTS / "final_test_predictions.npz"
    if not preds_path.exists():
        return
    d = np.load(preds_path)
    y_true = d["test_labels"]
    base_seeds = d["baseline_seeds"].tolist()
    imp_seeds = d["improved_seeds"].tolist()

    sit_stand_base, stand_sit_base, sit_stand_imp, stand_sit_imp = [], [], [], []
    for seed in VERIFIED_SEEDS:
        pb = d["baseline_preds"][base_seeds.index(seed)]
        pi = d["improved_preds"][imp_seeds.index(seed)]
        cmb = confusion_matrix(y_true, pb)
        cmi = confusion_matrix(y_true, pi)
        sit_stand_base.append(cmb[3, 4]); stand_sit_base.append(cmb[4, 3])
        sit_stand_imp.append(cmi[3, 4]); stand_sit_imp.append(cmi[4, 3])

    def mean_sd(vals):
        arr = np.array(vals, dtype=float)
        return arr.mean(), arr.std(ddof=1)

    rows = []
    for label, base_vals, imp_vals in [
        ("Sitting$\\to$Standing", sit_stand_base, sit_stand_imp),
        ("Standing$\\to$Sitting", stand_sit_base, stand_sit_imp),
    ]:
        bm, bs = mean_sd(base_vals)
        im, is_ = mean_sd(imp_vals)
        rows.append(
            f"{label} & {bm:.1f} $\\pm$ {bs:.1f} & {im:.1f} $\\pm$ {is_:.1f} & "
            f"{im - bm:+.1f} \\\\"
        )
    (TABLE_DIR / "sitting_standing_cells.tex").write_text("\n".join(rows) + "\n")


def per_subject_accuracy_table():
    preds_path = REPORTS / "final_test_predictions.npz"
    if not preds_path.exists():
        return
    d = np.load(preds_path)
    y_true = d["test_labels"]
    subjects = d["test_subjects"]
    base_seeds = d["baseline_seeds"].tolist()
    imp_seeds = d["improved_seeds"].tolist()
    svm_pred = d["svm_pred"]

    rows = []
    for s in sorted(set(subjects.tolist())):
        mask = subjects == s
        svm_acc = (svm_pred[mask] == y_true[mask]).mean()
        base_accs = [
            (d["baseline_preds"][base_seeds.index(seed)][mask] == y_true[mask]).mean()
            for seed in VERIFIED_SEEDS
        ]
        imp_accs = [
            (d["improved_preds"][imp_seeds.index(seed)][mask] == y_true[mask]).mean()
            for seed in VERIFIED_SEEDS
        ]
        rows.append(
            f"{s} & {pct(svm_acc)} & {pct(np.mean(base_accs))} & "
            f"{pct(np.mean(imp_accs))} & {pct(np.mean(imp_accs) - np.mean(base_accs))} \\\\"
        )
    (TABLE_DIR / "per_subject_accuracy.tex").write_text("\n".join(rows) + "\n")


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    model_comparison_table()
    paired_comparison_table()
    leakage_table()
    sitting_standing_cells_table()
    per_subject_accuracy_table()
    print(f"Table fragments written to {TABLE_DIR}")


if __name__ == "__main__":
    main()
