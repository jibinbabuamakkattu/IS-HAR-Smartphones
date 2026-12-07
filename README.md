# Human Activity Recognition from Smartphone Sensors

Individual assignment, Intelligent Systems, VILNIUS TECH, 2026-2027 academic year.
Student: Jibin Babu Amakkattu (group IINIfmu25).

## Status

**Planning stage.** This repository currently contains only the project scaffold.
Per the assignment, the Colloquium deliverable (due 2026-12-04) is a plan PDF only
and does not require working code. Implementation begins after the Colloquium is
submitted, targeting the Final Examination deadline (2026-12-18).

## Assignment aim

Develop and evaluate an AI/ML solution for recognizing human activities from
smartphone inertial-sensor measurements in the UCI HAR dataset, with an experimental
design that supports a trustworthy conclusion rather than only reporting the best score.

## Dataset

[UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
(DOI: 10.24432/C54S4K, CC BY 4.0). Not included in this repository (see `data/README.md`
for acquisition instructions). 30 subjects, 6 activities, 50 Hz tri-axial accelerometer
+ gyroscope, 2.56 s windows with 50% overlap, official subject-independent split:
21 training subjects (7352 windows) / 9 test subjects (2947 windows), 561 pre-computed
features and raw 128x9 inertial signal windows both available.

## Identified AI challenge

Two challenges, both supported by direct inspection of this dataset and of published
results on it (see Colloquium PDF for full evidence):

1. **Subject-dependent leakage risk** - 50% window overlap means naive random
   window-level splitting leaks near-duplicate signal across train/test. Mitigated by
   using the official subject-independent split and GroupKFold (grouped by subject)
   for internal validation.
2. **Sitting vs. Standing confusion** - consistently reported across the literature
   (Anguita et al. 2013; Raja Sekaran et al. 2024), attributed to the waist-mounted
   sensor's difficulty distinguishing static postures.

## Planned solutions (Final Examination)

| # | Model | Basis | Status |
|---|---|---|---|
| 1 | SVM (RBF, OVA) on 561 features | Anguita et al. 2013 (simple reference baseline) | Not started |
| 2 | TCN-GRU on raw 9-channel windows | Raja Sekaran et al. 2024, PLOS ONE, DOI 10.1371/journal.pone.0304655 (documented reproducible approximation - no public code) | Not started |
| 3 | TCN-GRU + auxiliary Sitting/Standing head | Our proposed improvement, traced to the weakness above | Not started |

Comparison literature (not reimplemented, used as evidence): LightHARNet (Yin et al.,
PLOS ONE 2026) and the original Anguita et al. (2013) SVM baseline.

All three models will be evaluated on the identical official 2947-window test set.

## Reproducibility plan

- Fixed random seeds, documented per run.
- GroupKFold (group = subject) for validation within the 21 training subjects.
- Final test set touched only after all models/hyperparameters are frozen.
- Dependencies pinned in `requirements.txt` once implementation starts.
- AI-assisted work record maintained in `reports/ai-use-log.md` (to be created).

## Repository structure

```
src/        model implementations
notebooks/  exploratory analysis, experiment notebooks
reports/    generated figures, comparison tables, AI-use log
data/       NOT checked in - see data/README.md for acquisition instructions
```

## License

MIT - see `LICENSE`.
