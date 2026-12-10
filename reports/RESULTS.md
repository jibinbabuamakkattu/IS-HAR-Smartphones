# Results

All numbers below are generated directly from the saved result files
(`reports/*.json`, `reports/final_test_predictions.npz`) by
`src/experiments/make_readme_tables.py`, not hand-transcribed, matching the
tables in the separately submitted Final Examination PDF report. Full metric
definitions, error analysis, and interpretation of every table and figure
are in that report; this page gives direct access to the same results from
within the repository.

## Model comparison (executed, final test set)

| Model | Accuracy | Macro F1 | R_joint |
|---|---|---|---|
| SVM (single run, deterministic) | 95.62% | 0.9561 | 0.9169 |
| TCN-GRU baseline (mean +/- SD, 10 seeds) | 91.19% +/- 0.66% | 0.9124 +/- 0.0068 | 0.8101 +/- 0.0082 |
| TCN-GRU improved (mean +/- SD, 10 seeds) | 91.17% +/- 0.57% | 0.9124 +/- 0.0053 | 0.8190 +/- 0.0086 |

![Final test-set comparison, SVM vs. both TCN-GRU variants](figures/model_comparison.png)

*Final test-set comparison, SVM vs. both TCN-GRU variants*

## Paired per-seed comparison (improved vs. baseline, same 10 seeds)

| Quantity | R_joint gain (improved - baseline) | Macro F1 change |
|---|---|---|
| Mean across 10 paired seeds | +0.0089 | -0.00001 (no real change) |
| Seed-to-seed SD of the difference | 0.0065 | 0.0079 |

## Sensitivity check: one seed's initialization replaced

Not an independent replication (19 of 20 neural runs are identical by construction -
see the report's reproducibility section). Shows what happens to the pre-registered
rule when baseline seed 0's differing rerun value is substituted in.

| Quantity | Value with seed 0 replaced |
|---|---|
| R_joint gain (mean +/- SD) | +0.0080 +/- 0.0064 |
| Macro F1 change (mean) | -0.0008 (-0.08 pp) |
| Seeds with a positive R_joint gain | 10 of 10 |

## Leakage gap: naive random split vs. subject-grouped split

| Model | Random window-level K-fold | Subject-grouped K-fold | Gap |
|---|---|---|---|
| SVM (C=10, gamma=scale) | 98.71% | 92.41% | 6.30 pp |
| TCN-GRU (20 epochs) | 97.40% | 91.57% | 5.83 pp |

![Accuracy under a naive random split vs. the subject-grouped split actually used](figures/leakage_gap.png)

*Accuracy under a naive random split vs. the subject-grouped split actually used*

## Sitting/Standing confusion cells (mean +/- SD over 9 verified seeds)

| Error direction | Baseline | Improved | Change (mean +/- SD) | Lower in |
|---|---|---|---|---|
| Sitting -> Standing | 107.4 +/- 22.2 | 102.3 +/- 24.2 | -5.1 +/- 12.5 | 6/9 |
| Standing -> Sitting | 76.0 +/- 20.8 | 73.1 +/- 17.9 | -2.9 +/- 11.4 | 5/9 |
| Total Sitting/Standing errors | 183.4 +/- 14.2 | 175.4 +/- 9.2 | -8.0 +/- 9.2 | 8/9 |

## Per-subject accuracy (mean over 9 verified seeds)

| Subject | SVM | Baseline | Improved | Change (mean +/- SD) | Worse in |
|---|---|---|---|---|---|
| 2 | 98.01% | 89.62% | 89.88% | +0.26% +/- 0.46% | 0/9 |
| 4 | 95.90% | 91.80% | 92.81% | +1.02% +/- 1.97% | 1/9 |
| 9 | 89.58% | 81.37% | 81.17% | -0.19% +/- 2.21% | 3/9 |
| 10 | 89.46% | 66.82% | 64.81% | -2.00% +/- 5.34% | 5/9 |
| 12 | 96.56% | 97.78% | 98.16% | +0.38% +/- 1.53% | 4/9 |
| 13 | 98.78% | 96.19% | 96.13% | -0.07% +/- 2.90% | 3/9 |
| 18 | 96.98% | 95.97% | 95.88% | -0.09% +/- 1.24% | 4/9 |
| 20 | 94.92% | 95.89% | 96.01% | +0.13% +/- 0.75% | 3/9 |
| 24 | 98.69% | 99.97% | 99.94% | -0.03% +/- 0.09% | 1/9 |

## Confusion matrices (one illustrative verified seed, seed 1)

![SVM confusion matrix](figures/confusion_svm.png)

*SVM confusion matrix*

![TCN-GRU baseline confusion matrix](figures/confusion_baseline.png)

*TCN-GRU baseline confusion matrix*

![TCN-GRU improved confusion matrix](figures/confusion_improved.png)

*TCN-GRU improved confusion matrix*

## Class distribution

![Training and test windows per activity](figures/class_distribution.png)

*Training and test windows per activity*
