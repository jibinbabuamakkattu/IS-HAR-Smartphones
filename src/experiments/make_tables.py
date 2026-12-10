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


def _write_table(path: Path, macro: str, lines: list[str]) -> None:
    r"""Writes the table's rows as a macro definition, not a bare row
    fragment: `\input`-ing table rows directly into an open `tabular`
    reliably breaks (`Misplaced \noalign`, `Extra }, or forgotten $`), even
    for a single trivial row with no special characters - confirmed with a
    minimal pdflatex reproduction (2026-12-10). The reliable fix is to read
    the file with `\input` OUTSIDE any alignment (the report does this once,
    near the top) and reference the resulting macro inside the tabular."""
    body = "\n".join(lines)
    path.write_text(
        f"\\providecommand{{\\{macro}}}{{}}\n"
        f"\\renewcommand{{\\{macro}}}{{%\n{body}%\n}}"
    )


def model_comparison_table():
    d = json.loads((REPORTS / "final_test_result.json").read_text())
    svm, base, imp = d["svm"], d["tcn_gru_baseline"], d["tcn_gru_improved"]

    lines = [
        r"SVM (single run, deterministic) & "
        f"{pct(svm['accuracy'])} & {svm['macro_f1']:.4f} & {svm['r_joint']:.4f} \\\\",
        r"TCN-GRU baseline (mean $\pm$ SD, 10 seeds) & "
        f"{pct(base['accuracy_mean_sd'][0])} $\\pm$ {pct(base['accuracy_mean_sd'][1])} & "
        f"{base['macro_f1_mean_sd'][0]:.4f} $\\pm$ {base['macro_f1_mean_sd'][1]:.4f} & "
        f"{base['r_joint_mean_sd'][0]:.4f} $\\pm$ {base['r_joint_mean_sd'][1]:.4f} \\\\",
        r"TCN-GRU improved (mean $\pm$ SD, 10 seeds) & "
        f"{pct(imp['accuracy_mean_sd'][0])} $\\pm$ {pct(imp['accuracy_mean_sd'][1])} & "
        f"{imp['macro_f1_mean_sd'][0]:.4f} $\\pm$ {imp['macro_f1_mean_sd'][1]:.4f} & "
        f"{imp['r_joint_mean_sd'][0]:.4f} $\\pm$ {imp['r_joint_mean_sd'][1]:.4f} \\\\",
    ]
    _write_table(TABLE_DIR / "model_comparison.tex", "modelcomparisonrows", lines)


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
    _write_table(TABLE_DIR / "paired_comparison.tex", "pairedcomparisonrows", lines)


def leakage_table():
    d = json.loads((REPORTS / "leakage_test_result.json").read_text())
    rows = []
    for key, label in [("svm", "SVM ($C=10$, $\\gamma=$scale)"), ("tcn_gru", "TCN-GRU (20 epochs)")]:
        rand_acc = d[key]["random_window_level_kfold"]["mean_accuracy"]
        grp_acc = d[key]["subject_grouped_kfold"]["mean_accuracy"]
        gap_pp = (rand_acc - grp_acc) * 100
        rows.append(f"{label} & {pct(rand_acc)} & {pct(grp_acc)} & {gap_pp:.2f} pp \\\\")
    _write_table(TABLE_DIR / "leakage_gap.tex", "leakagegaprows", rows)


def repeat_check_table():
    """The repeat run (reports/final_test_result_repeat_check.json) that
    surfaced the model-seeding finding. NOT an independent replication: 19 of
    20 neural runs plus the SVM are bit-identical to the committed result by
    construction. Reports the pre-registered success rule recomputed with
    only baseline seed 0's differing value substituted in - a sensitivity
    check on that one seed, not a second independent run of the experiment."""
    path = REPORTS / "final_test_result_repeat_check.json"
    if not path.exists():
        return
    d = json.loads(path.read_text())
    p = d["paired_comparison"]
    pos = sum(1 for x in p["r_joint_diff_per_seed"] if x > 0)
    n = len(p["r_joint_diff_per_seed"])
    lines = [
        f"$R_{{\\text{{joint}}}}$ gain (mean $\\pm$ SD) & ${p['r_joint_diff_mean_sd'][0]:+.4f} \\pm {p['r_joint_diff_mean_sd'][1]:.4f}$ \\\\",
        f"Macro F1 change (mean) & ${p['macro_f1_diff_mean_sd'][0]:+.4f}$ (${p['macro_f1_diff_mean_sd'][0]*100:+.2f}$ pp) \\\\",
        f"Seeds with a positive $R_{{\\text{{joint}}}}$ gain & {pos} of {n} \\\\",
    ]
    _write_table(TABLE_DIR / "repeat_check.tex", "repeatcheckrows", lines)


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

    def paired_consistency(base_vals, imp_vals):
        diffs = [i - b for b, i in zip(base_vals, imp_vals)]
        arr = np.array(diffs, dtype=float)
        n_lower = sum(1 for x in diffs if x < 0)
        return arr.mean(), arr.std(ddof=1), n_lower, len(diffs)

    rows = []
    for label, base_vals, imp_vals in [
        ("Sitting$\\to$Standing", sit_stand_base, sit_stand_imp),
        ("Standing$\\to$Sitting", stand_sit_base, stand_sit_imp),
    ]:
        bm, bs = mean_sd(base_vals)
        im, is_ = mean_sd(imp_vals)
        dmean, dsd, n_lower, n = paired_consistency(base_vals, imp_vals)
        rows.append(
            f"{label} & {bm:.1f} $\\pm$ {bs:.1f} & {im:.1f} $\\pm$ {is_:.1f} & "
            f"${dmean:+.1f} \\pm {dsd:.1f}$ & {n_lower}/{n} \\\\"
        )
    total_base = [b + s for b, s in zip(sit_stand_base, stand_sit_base)]
    total_imp = [b + s for b, s in zip(sit_stand_imp, stand_sit_imp)]
    bm, bs = mean_sd(total_base)
    im, is_ = mean_sd(total_imp)
    dmean, dsd, n_lower, n = paired_consistency(total_base, total_imp)
    rows.append(
        f"Total Sitting/Standing errors & {bm:.1f} $\\pm$ {bs:.1f} & {im:.1f} $\\pm$ {is_:.1f} & "
        f"${dmean:+.1f} \\pm {dsd:.1f}$ & {n_lower}/{n} \\\\"
    )
    _write_table(TABLE_DIR / "sitting_standing_cells.tex", "sittingstandingcellsrows", rows)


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
        diffs = [i - b for b, i in zip(base_accs, imp_accs)]
        n_worse = sum(1 for x in diffs if x < 0)
        n = len(diffs)
        diff_mean = np.mean(diffs)
        diff_sd = np.std(diffs, ddof=1)
        rows.append(
            f"{s} & {pct(svm_acc)} & {pct(np.mean(base_accs))} & "
            f"{pct(np.mean(imp_accs))} & ${diff_mean*100:+.2f}\\% \\pm {diff_sd*100:.2f}\\%$ & "
            f"{n_worse}/{n} \\\\"
        )
    _write_table(TABLE_DIR / "per_subject_accuracy.tex", "persubjectaccuracyrows", rows)


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    model_comparison_table()
    paired_comparison_table()
    leakage_table()
    repeat_check_table()
    sitting_standing_cells_table()
    per_subject_accuracy_table()
    print(f"Table fragments written to {TABLE_DIR}")


if __name__ == "__main__":
    main()
