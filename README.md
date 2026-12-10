# Human Activity Recognition from Smartphone Sensors

Individual assignment, Intelligent Systems, VILNIUS TECH, 2026-2027 academic year.
Student: Jibin Babu Amakkattu (group IINIfmu25).

## Status

**Final Examination implementation complete.** All three solutions are implemented,
tested, and evaluated on the official held-out test set. See
`reports/plan-changes.md` for the full, dated record of every real decision and
deviation from the Colloquium plan, and the Final Exam report
(`Coursework/Final_Exam_Report_Jibin_Babu_Amakkattu.tex`, outside this repository)
for the full write-up.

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
results on it, and both given a real, executed focused test in this implementation
(see the Final Exam report for full evidence):

1. **Subject-dependent leakage risk** - 50% window overlap means naive random
   window-level splitting leaks near-duplicate signal across train/test. Measured
   directly (`src/experiments/leakage_test.py`): a careless random split inflates
   accuracy by about 6.3 percentage points for the SVM and 5.8 points for the TCN-GRU,
   compared to the subject-grouped split used everywhere else in this project.
2. **Sitting vs. Standing confusion** - consistently reported across the literature
   (Anguita et al. 2013; Raja Sekaran et al. 2024), attributed to the waist-mounted
   sensor's difficulty distinguishing static postures. Addressed by the improved
   model below.

## Implemented solutions (Final Examination)

| # | Model | Basis | Status |
|---|---|---|---|
| 1 | SVM (RBF, OVA) on 561 features | Anguita et al. 2013 (simple reference baseline) | Done - test accuracy 95.62% |
| 2 | TCN-GRU on raw 9-channel windows | Raja Sekaran et al. 2024, PLOS ONE, DOI 10.1371/journal.pone.0304655 (documented reproducible approximation - no public code) | Done - test accuracy 91.19% +/- 0.66% (10 seeds) |
| 3 | TCN-GRU + auxiliary Sitting/Standing head | Our proposed improvement, traced to the weakness above | Done - meets the pre-registered success rule (Joint Sitting/Standing Recall +0.9pp, no Macro F1 cost) |

All three models are evaluated on the identical official 2947-window test set, once
each model/setting was frozen (`reports/frozen_config.json`).

## Reproduce the main comparison

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows; use `source .venv/bin/activate` on Linux/macOS
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
# place the dataset under data/UCI HAR Dataset/ - see data/README.md

pytest -q                                           # 29 tests
python -m src.experiments.svm_grid_search           # ~12 min
python -m src.experiments.leakage_test              # ~35-40 min
python -m src.experiments.cross_validate --max-epochs 100   # ~7 hours, run unattended
python -m src.experiments.final_evaluate            # ~20 min; refuses to run unless
                                                     # reports/frozen_config.json matches
                                                     # its committed (HEAD) version
```

## Reproducibility

- Fixed random seeds throughout; final stage repeats each neural model across 10
  fixed seeds (0-9), documented in `reports/frozen_config.json`.
- **Known caveat (reports/plan-changes.md, 2026-12-10):** a model's initial weights
  come from PyTorch's global random state at construction time, not directly from its
  own seed argument. Every model after the first one built in a process still gets
  fully reproducible (if seed-independent) initial weights from the previous model's
  own seeded training; only the very first model built in a process does not. At
  commit `81247ef`, this affects exactly one of the 20 reported final-stage neural
  runs (TCN-GRU baseline, seed 0) - confirmed by a repeat run whose other 19 results
  and the SVM result matched the committed numbers exactly, bit for bit.
- GroupKFold (group = subject) for every validation step within the 21 training
  subjects; never a random window-level split for model selection.
- Final test set evaluated three times, all after all models/hyperparameters were
  frozen and committed - the first run failed the pre-registered success rule, the
  second (after two disclosed, training-data-justified fixes) passed it and is the
  official, committed result. A third, predictions-only rerun happened later purely to
  get per-window predictions for error-analysis tables; it changed no decision and is
  the run that surfaced the model-seeding finding below. All three results are kept
  and disclosed; see `reports/plan-changes.md`.
- Dependencies pinned to exact installed versions in `requirements.txt`.
- AI-assisted work record maintained in `reports/ai-use-log.md` and
  `reports/plan-changes.md` (updated as implementation happened, not reconstructed).

## Repository structure

```
src/data/          dataset loader, per-channel normalization
src/models/        SVM, TCN-GRU baseline, TCN-GRU improved
src/training.py    shared training loops (CV-stage and final-stage variants)
src/evaluate.py    shared metrics, used identically by all three models
src/experiments/   grid search, leakage test, cross-validation, final evaluation
tests/             29 pytest tests: shapes, leakage, metric correctness, causality,
                   auxiliary-loss masking, normalization, training loop behavior
reports/           real results, decision log, AI-use log, frozen config
data/              NOT checked in - see data/README.md for acquisition instructions
```

## License

MIT - see `LICENSE`.
