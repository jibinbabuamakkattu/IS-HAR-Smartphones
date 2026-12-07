# Plan changes and decisions during implementation

Traceable record of anything that deviates from, or adds detail not yet
decided in, the colloquium plan. Entries are added as they happen.

## 2026-12-07

- **Environment:** Python 3.12, CPU-only PyTorch 2.15.0+cpu, scikit-learn,
  pandas, numpy, matplotlib, pytest, installed in a project-local `.venv`.
  No GPU available (confirmed: `torch.cuda.is_available()` is `False`),
  consistent with colloquium §9.1's stated hardware.

- **Compute budget measured, not assumed:** one TCN-GRU training epoch on
  the full 7352-window training set takes 13.10 s on this laptop's CPU
  (`src/experiments/benchmark_epoch.py`). Worst case for the full
  cross-validation stage (5 baseline folds + 15 lambda-search runs = 20
  runs, 100 epochs each, no early stopping) is about 7.3 hours. This fits
  comfortably within the remaining time (run overnight), so no fallback
  (reduced seed count, epoch cap) is needed. Real time will be lower, since
  the colloquium protocol selects the median best epoch across folds rather
  than always training the full 100.

- **Parameter count check passed:** the TCN-GRU reproduction
  (`src/models/tcn_gru_baseline.py`) has 177,542 trainable parameters,
  matching Raja Sekaran et al. (2024)'s "about 180,000" within the
  uncertainty of an architecture reproduced from a text description, not
  their (unpublished) code.

- **Checked Raja Sekaran et al. (2024) Section 3.2/4.2.1 directly** (not
  assumed) for what they use as the ModelCheckpoint validation set, per
  colloquium §7 item 5 (known-behavior check): their validation set is 10%
  of the training data, held out from the 21 training subjects - not the
  official test set. Their paper does not state whether this 10% is drawn
  with subject-grouping or at the window level, and does not report batch
  size, number of seeds, or whether 97.25% is a single run. This means a
  somewhat lower reproduction here would not automatically be explained by
  test-set leakage into their checkpoint selection (since they appear not to
  use the test set for that); a gap, if found, should instead be
  interpreted considering their unstated validation-split method, their
  possible seed variation, and the lack of published code.
  (Source: PLOS ONE article page, sections 3.2 and 4.2.1, fetched 2026-12-07.)

  One further observation from the same read, noted here for the Final Exam
  report's interpretation of any gap, not acted on since it is about their
  methodology, not ours: their Section 4.1 ablation experiments select
  architecture choices (kernel size, pooling, block counts) using the same
  97.25%-type figures reported as the headline result, and the paper does
  not clarify whether those ablation numbers are validation or test
  accuracy. If they are test accuracy, their own reported number could be
  slightly optimistic from architecture selection on the test set - a
  possible, but unconfirmed, explanation if our reproduction (which fixes
  the architecture in advance, per colloquium §4.1.1, instead of re-selecting
  it) scores lower.

- **Order of implementation vs. plan's phase numbering:** `src/evaluate.py`
  (planned as Phase 3) was written before the TCN-GRU models (Phase 2),
  since the SVM baseline's own tests need it. No change to what gets built,
  only to the order.
