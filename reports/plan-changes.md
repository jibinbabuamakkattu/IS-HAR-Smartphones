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

## 2026-12-07 (reviewed with the student - AI proposal, accepted/rejected with reasons)

Several implementation choices below were made by the AI assistant without
asking first, then surfaced afterward for review. The student's decisions
and stated reasons are recorded here as real AI-use-record material (not
staged for the assignment - this is what actually happened).

- **SVM tuning grid width.** AI proposal: a small 3x3 grid (C in {1,10,100},
  gamma in {scale,0.01,0.001}), reasoning it was "fast and good enough."
  Student's decision: **rejected as too narrow**, widened to a 5x6=30
  combination grid (C in {0.1,1,10,100,1000}, gamma in
  {scale,auto,0.1,0.01,0.001,0.0001}). Reason given: the assignment
  explicitly wants the search space reported as evidence of a "reasonable,
  documented opportunity to perform well" for every model, not only the
  neural ones, so a thin grid would give weak evidence even though it would
  have worked technically.

- **Leakage-test hyperparameter handling.** AI proposal: use the same fixed
  C/gamma for both the random-K-fold and subject-grouped-K-fold conditions.
  Student's decision: **accepted**. Reason given: re-tuning separately per
  condition would mix two effects (leakage and tuning quality) into one
  number, making the comparison harder to argue cleanly; a single fixed
  setting isolates the split strategy as the only variable.

- **Scope of the leakage focused-test.** AI had only run the leakage test on
  the SVM (cheaper, already showed a 6.3pp gap). Student's decision:
  **not accepted as sufficient** - asked for the same test to also be run
  on the TCN-GRU. Reason given: proving the leakage effect only on the
  classical model leaves it open to the objection that it's an SVM-specific
  artifact rather than a property of the dataset; stronger evidence needed
  on the model actually being improved.

- **Seed strategy during cross-validation.** AI proposal: one fixed seed
  during the CV stage (lambda/epoch-count selection), multiple seeds
  reserved for the final stage only. Student's decision: **accepted**.
  Reason given: matches the colloquium's own design (seed variation is a
  final-stage measurement), and multiplying CV's already-largest time cost
  by extra seeds was not worth it against the Dec 18 deadline.

- **TCN-GRU leakage-test epoch count (20, vs. the CV stage's 100-epoch
  ceiling):** an implementation detail decided by the AI assistant and
  logged here rather than asked about separately, since the student had
  already settled the methodology question above (extend the test to the
  TCN-GRU) - only the exact epoch count remained, chosen to keep this
  supplementary check's cost well below the main CV stage's.

## 2026-12-09 (real cross-validation results, and a seed-count decision)

- **Cross-validation stage completed for real.** Baseline TCN-GRU: 5
  subject-grouped folds, median best epoch (by lowest validation loss) is
  4. Improved TCN-GRU lambda search (0.1, 0.5, 1.0 across the same 5
  folds): lambda=0.1 selected (mean validation Macro F1 ~0.922, the
  highest of the three), median best epoch also 4. Full results in
  `reports/cv_baseline_result.json` and `reports/cv_improved_result.json`.
  The run was interrupted once by the operating system killing the
  background process for low system memory (confirmed as a resource issue,
  not a code or design problem); the baseline stage had already finished
  and saved by then, so only the improved-model stage needed a clean
  rerun with `--only improved`.

- **Final-stage seed count.** The colloquium plan deliberately left this
  open, stating it would be "confirmed once per-run training time is
  measured" (Colloquium §5). That measurement is now available: because
  the selected epoch count is small (4, not the 100-epoch CV ceiling), one
  final retrain costs about 4 x 13.1s ≈ 52 seconds, not 1200+ seconds, so
  the final evaluation stage is cheap regardless of how many seeds are
  used. AI proposal: options of 3 seeds (matches the colloquium's own
  illustrative worked example), 5 seeds (a common reliability minimum), or
  10 seeds (most robust spread estimate, still a few minutes of real
  time). Student's decision: **10 seeds**. Reason given: since the cost
  difference between 5 and 10 seeds is now negligible (minutes either
  way), the more statistically robust option was chosen with no real
  downside.
