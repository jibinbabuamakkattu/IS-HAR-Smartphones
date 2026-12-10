"""Generates LaTeX table fragments directly from the saved result JSON
files, so the Final Exam report's numbers are never hand-transcribed (a
hand-transcription error - a wrong Macro F1 SD - is exactly the mistake
recorded in reports/ai-use-log.md that this script exists to prevent).

Usage:
    python -m src.experiments.make_tables
"""

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS = REPO_ROOT / "reports"
TABLE_DIR = REPORTS / "tables"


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


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    model_comparison_table()
    paired_comparison_table()
    leakage_table()
    print(f"Table fragments written to {TABLE_DIR}")


if __name__ == "__main__":
    main()
