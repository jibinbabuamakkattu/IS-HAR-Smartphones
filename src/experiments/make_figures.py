"""Generates every figure referenced in the Final Exam report, as PNG (never
PDF, per the project's hard rule), from already-saved real results - no
model is trained or evaluated here. Colors from the dataviz skill's
validated default palette (categorical slots 1-3: blue/orange/aqua).

Usage:
    python -m src.experiments.make_figures
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.load import ACTIVITY_NAMES, load_har
from src.evaluate import confusion_matrix

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS = REPO_ROOT / "reports"
FIG_DIR = REPORTS / "figures"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, SECONDARY_INK, GRID = "#191919", "#666666", "#e7e7e7"

plt.rcParams.update({
    "font.family": "sans-serif",
    "text.color": INK,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "xtick.color": SECONDARY_INK,
    "ytick.color": SECONDARY_INK,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def class_distribution():
    data_root = REPO_ROOT / "data" / "UCI HAR Dataset"
    train, test = load_har(data_root)
    labels = sorted(ACTIVITY_NAMES)
    names = [ACTIVITY_NAMES[l].replace("_", " ").title() for l in labels]
    train_counts = [int((train.labels == l).sum()) for l in labels]
    test_counts = [int((test.labels == l).sum()) for l in labels]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(x - width / 2, train_counts, width, label="Train (21 subjects)", color=BLUE)
    ax.bar(x + width / 2, test_counts, width, label="Test (9 subjects)", color=ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Windows")
    ax.set_title("Class distribution, train vs. test split")
    ax.legend(frameon=False)
    ax.grid(axis="x")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "class_distribution.png", dpi=160)
    plt.close(fig)


def model_comparison():
    final = json.loads((REPORTS / "final_test_result.json").read_text())
    models = ["SVM", "TCN-GRU\nbaseline", "TCN-GRU\nimproved"]
    metrics = ["accuracy", "macro_f1", "r_joint"]
    metric_titles = ["Accuracy", "Macro F1", r"$R_{joint}$"]

    means = {
        "accuracy": [final["svm"]["accuracy"], final["tcn_gru_baseline"]["accuracy_mean_sd"][0],
                      final["tcn_gru_improved"]["accuracy_mean_sd"][0]],
        "macro_f1": [final["svm"]["macro_f1"], final["tcn_gru_baseline"]["macro_f1_mean_sd"][0],
                      final["tcn_gru_improved"]["macro_f1_mean_sd"][0]],
        "r_joint": [final["svm"]["r_joint"], final["tcn_gru_baseline"]["r_joint_mean_sd"][0],
                     final["tcn_gru_improved"]["r_joint_mean_sd"][0]],
    }
    sds = {
        "accuracy": [0, final["tcn_gru_baseline"]["accuracy_mean_sd"][1], final["tcn_gru_improved"]["accuracy_mean_sd"][1]],
        "macro_f1": [0, final["tcn_gru_baseline"]["macro_f1_mean_sd"][1], final["tcn_gru_improved"]["macro_f1_mean_sd"][1]],
        "r_joint": [0, final["tcn_gru_baseline"]["r_joint_mean_sd"][1], final["tcn_gru_improved"]["r_joint_mean_sd"][1]],
    }
    colors = [BLUE, ORANGE, AQUA]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2), sharey=False)
    for ax, metric, title in zip(axes, metrics, metric_titles):
        vals = [v * 100 for v in means[metric]]
        errs = [v * 100 for v in sds[metric]]
        ax.bar(models, vals, yerr=errs, capsize=4, color=colors)
        ax.set_title(title)
        ax.set_ylim(70, 100)
        ax.grid(axis="x")
        for i, v in enumerate(vals):
            ax.text(i, v + 1.2, f"{v:.1f}", ha="center", fontsize=9, color=INK)
    axes[0].set_ylabel("Percent")
    fig.suptitle("Final test-set comparison (SVM: single run; TCN-GRU: mean +/- SD, 10 seeds)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_comparison.png", dpi=160)
    plt.close(fig)


def leakage_gap():
    leak = json.loads((REPORTS / "leakage_test_result.json").read_text())
    models = ["SVM", "TCN-GRU"]
    random_acc = [leak["svm"]["random_window_level_kfold"]["mean_accuracy"] * 100,
                  leak["tcn_gru"]["random_window_level_kfold"]["mean_accuracy"] * 100]
    grouped_acc = [leak["svm"]["subject_grouped_kfold"]["mean_accuracy"] * 100,
                   leak["tcn_gru"]["subject_grouped_kfold"]["mean_accuracy"] * 100]

    x = np.arange(len(models))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.bar(x - width / 2, random_acc, width, label="Random window-level K-fold (leakage-prone)", color=ORANGE)
    ax.bar(x + width / 2, grouped_acc, width, label="Subject-grouped K-fold (used everywhere else)", color=BLUE)
    for i in range(len(models)):
        gap = random_acc[i] - grouped_acc[i]
        ax.annotate(f"gap {gap:.2f} pp", xy=(x[i], max(random_acc[i], grouped_acc[i]) + 1.5),
                    ha="center", fontsize=9, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Mean accuracy, 5 folds (%)")
    ax.set_ylim(80, 102)
    ax.set_title("Subject-dependence leakage test (Challenge A)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.38), fontsize=8)
    ax.grid(axis="x")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "leakage_gap.png", dpi=160)
    plt.close(fig)


def confusion_matrices():
    preds_path = REPORTS / "final_test_predictions.npz"
    if not preds_path.exists():
        print("Skipping confusion matrices: final_test_predictions.npz not found yet.")
        return
    d = np.load(preds_path)
    y_true = d["test_labels"]
    labels = sorted(ACTIVITY_NAMES)
    short_names = {
        "WALKING": "Walk", "WALKING_UPSTAIRS": "Walk-Up", "WALKING_DOWNSTAIRS": "Walk-Dn",
        "SITTING": "Sit", "STANDING": "Stand", "LAYING": "Lay",
    }
    names = [short_names[ACTIVITY_NAMES[l]] for l in labels]

    # Use seed 1's predictions as the representative run for each neural
    # model. This predictions file came from a third, repeat run of
    # final_evaluate.py; its scalar metrics were checked seed-by-seed
    # against the committed final_test_result.json, and baseline seed 0 was
    # the one seed that did not reproduce exactly (a real bug, documented in
    # reports/plan-changes.md: model construction happened before seeding,
    # so the very first model built in a process got non-reproducible
    # initial weights - since fixed). Seed 1 (and every other seed) matched
    # exactly for both models, so it is used here as a verified, genuinely
    # representative single run - purely descriptive, does not affect any
    # reported mean/SD number.
    specs = [
        ("svm", d["svm_pred"], "SVM"),
        ("baseline", d["baseline_preds"][1], "TCN-GRU baseline (seed 1)"),
        ("improved", d["improved_preds"][1], "TCN-GRU improved (seed 1)"),
    ]

    for key, y_pred, title in specs:
        cm = confusion_matrix(y_true, y_pred)
        cm_norm = cm / cm.sum(axis=1, keepdims=True)

        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(6)); ax.set_xticklabels(names, rotation=35, ha="right")
        ax.set_yticks(range(6)); ax.set_yticklabels(names)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(title)
        for i in range(6):
            for j in range(6):
                color = "white" if cm_norm[i, j] > 0.5 else INK
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8, color=color)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized fraction")
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"confusion_{key}.png", dpi=160)
        plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    class_distribution()
    model_comparison()
    leakage_gap()
    confusion_matrices()
    print(f"Figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
